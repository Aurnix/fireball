"""Train L4 v2 (`d=256, d_ff=512, L=6`, ~5.0M params / ~4.9 MB INT8) on AurnixNAS 681 MB balanced corpus.

Strictly obeys the shared desktop GTX 1080 Ti constraint:
  - `--gpu-mem-frac 0.55` (caps VRAM at 55%)
  - `--gpu-duty 0.60` (paces every optimizer step to ~60% GPU duty cycle)

Stages:
  1. Syncs the 681 MB clean corpus from AurnixNAS (`/volume1/ai-archive/datasets/hf-ai-modem/clean/`)
     over 2.5 GbE LAN (~3 s) into `data/balanced_v2/` (gitignored).
  2. Trains a fresh balanced 4,096-vocab Byte-BPE tokenizer (`models/tokenizer_bpe4k_v2.json`)
     and 32 KB `zstd` HF dictionary (`models/zstd_hf_dict_v2.bin`) across all 6 buckets.
  3. Tokenizes all 681 MB into `train_v2.npy` (~230M tokens) and held-out `val_v2.npy`.
  4. Trains `HFRWKVTorch(d_model=256, d_ff=512, n_layers=6)` in pure FP32 -> QAT final 18%,
     exports `models/hf_rwkv_l4_v2_d256.hfrwkv`, and runs a strict head-to-head A/B benchmark
     against v1 (`models/hf_rwkv_l4_lite.hfrwkv`) both static and +Online Fast Weights!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import zstandard

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from hf_ai_modem.l4_codec.model_torch import HFRWKVTorch, export_torch_to_int8
from hf_ai_modem.l4_codec.rwkv_int8 import HFRWKVWeightsInt8, lut_tables_sha256
from hf_ai_modem.l4_codec.session import EmbeddedL4Codec, QSOContextSession
from hf_ai_modem.l4_codec.tokenizer import ByteBPETokenizer, EOS_TOKEN_ID
from train_l4 import tokenize_corpus_fast

SEP_B = b"\n\n<|doc|>\n\n"
BUCKETS = ("prose.txt", "email.txt", "chat.txt", "code_json.txt", "ham_tech_qa.txt", "noaa_hf.txt")
NAS_CLEAN_DIR = "/volume1/ai-archive/datasets/hf-ai-modem/clean"


def sync_corpus_from_nas(local_dir: Path) -> None:
    """Pull clean 681 MB corpus files from AurnixNAS over 2.5 GbE LAN via SSH stream."""
    local_dir.mkdir(parents=True, exist_ok=True)
    for fname in (*BUCKETS, "CORPUS_MANIFEST.json"):
        dst = local_dir / fname
        if dst.exists() and dst.stat().st_size > 1000:
            continue
        t0 = time.time()
        print(f"[nas] Streaming {fname} from AurnixNAS...", flush=True)
        with dst.open("wb") as out_f:
            proc = subprocess.run(
                ["ssh", "-o", "BatchMode=yes", "nas", f"cat {NAS_CLEAN_DIR}/{fname}"],
                stdout=out_f,
                check=True,
            )
        print(f"[nas] Got {fname} ({dst.stat().st_size/1e6:.1f} MB in {time.time()-t0:.1f}s)", flush=True)


def prepare_tokenizer_and_tokens(
    corpus_dir: Path,
    models_dir: Path,
    data_dir: Path,
    vocab_size: int = 4096,
) -> tuple[ByteBPETokenizer, Path, Path, Path]:
    tok_path = models_dir / "tokenizer_bpe4k_v2.json"
    dict_path = models_dir / "zstd_hf_dict_v2.bin"
    tr_path = data_dir / f"train_balanced_v2_{vocab_size}.npy"
    va_path = data_dir / f"val_balanced_v2_{vocab_size}.npy"

    if tok_path.exists() and dict_path.exists() and tr_path.exists() and va_path.exists():
        tok = ByteBPETokenizer.load(tok_path)
        print(f"[cache] Loaded balanced v2 tokenizer (V={tok.vocab_size}) & cached token arrays.", flush=True)
        return tok, tok_path, tr_path, va_path

    # Load documents across all 6 buckets (balanced sample for tokenizer + zstd dict!)
    bucket_docs: dict[str, list[bytes]] = {}
    for fname in BUCKETS:
        raw = (corpus_dir / fname).read_bytes()
        docs = [d for d in raw.split(SEP_B) if len(d) >= 32]
        random.Random(2026 + hash(fname) % 997).shuffle(docs)
        bucket_docs[fname] = docs
        print(f"[load] {fname:<16}: {len(raw)/1e6:6.1f} MB ({len(docs):,} docs)", flush=True)

    # 1. Train fresh balanced 4,096-vocab Byte-BPE tokenizer (proportional mix across all 6 buckets!)
    if tok_path.exists():
        tok = ByteBPETokenizer.load(tok_path)
    else:
        print("[bpe] Training balanced 4,096-vocab Byte-BPE across all 6 domains...", flush=True)
        t0 = time.time()
        bpe_sample: list[bytes] = []
        # Take ~2.5-4 MB per bucket (~18 MB total) so every domain (prose/email/chat/code/ham/noaa)
        # gets fair BPE merge representation!
        quotas = {
            "prose.txt": 5_000_000,
            "email.txt": 4_000_000,
            "chat.txt": 2_000_000,
            "code_json.txt": 4_000_000,
            "ham_tech_qa.txt": 2_500_000,
            "noaa_hf.txt": 2_000_000,
        }
        for fname, qbytes in quotas.items():
            acc = 0
            for d in bucket_docs[fname]:
                bpe_sample.append(d)
                acc += len(d)
                if acc >= qbytes:
                    break
        tok = ByteBPETokenizer.train_from_corpus(bpe_sample, vocab_size=vocab_size, min_pair_freq=10)
        sha = tok.save(tok_path)
        print(f"[bpe] Saved {tok_path.name} (V={tok.vocab_size}, sha256={sha[:12]}...) in {time.time()-t0:.1f}s", flush=True)

    # 2. Train balanced 32 KB zstd HF dictionary
    if not dict_path.exists():
        samples = []
        for fname in ("email.txt", "noaa_hf.txt", "code_json.txt", "ham_tech_qa.txt", "chat.txt"):
            samples.extend([d[:1024] for d in bucket_docs[fname][:600]])
        zdict = zstandard.train_dictionary(32768, samples)
        dict_path.write_bytes(zdict.as_bytes())
        print(f"[zstd] Saved {dict_path.name} ({dict_path.stat().st_size} B)", flush=True)

    # 3. Tokenize all 681 MB with 97% train / 3% val stratified across every bucket!
    tr_docs: list[bytes] = []
    va_docs: list[bytes] = []
    for fname, docs in bucket_docs.items():
        # Repeat smaller high-signal chat/noaa buckets mildly (2x) so their share stays ~8-10%
        mult = 2 if fname in ("chat.txt", "noaa_hf.txt") else 1
        cut = max(1, int(len(docs) * 0.97))
        tr_docs.extend((d + b"\n") for _ in range(mult) for d in docs[:cut])
        va_docs.extend((d + b"\n") for d in docs[cut : cut + 1200])

    random.Random(42).shuffle(tr_docs)
    random.Random(43).shuffle(va_docs)
    print(f"[tok] Tokenizing {len(tr_docs):,} train docs and {len(va_docs):,} val docs...", flush=True)
    train_ids = tokenize_corpus_fast(tr_docs, tok)
    val_ids = tokenize_corpus_fast(va_docs, tok)
    np.save(tr_path, train_ids)
    np.save(va_path, val_ids)
    print(f"[tok] Saved train={len(train_ids)/1e6:.2f}M toks, val={len(val_ids)/1e6:.2f}M toks!", flush=True)
    return tok, tok_path, tr_path, va_path


def run_ab_benchmark(
    v1_w_path: Path,
    v1_tok_path: Path,
    v2_weights: HFRWKVWeightsInt8,
    v2_tok: ByteBPETokenizer,
) -> None:
    z19 = zstandard.ZstdCompressor(level=19)
    v1_w = HFRWKVWeightsInt8.load(v1_w_path)
    v1_tok = ByteBPETokenizer.load(v1_tok_path)

    c1_st = EmbeddedL4Codec(v1_w, v1_tok, use_copy_cache=True, use_fast_weights=False)
    c1_fw = EmbeddedL4Codec(v1_w, v1_tok, use_copy_cache=True, use_fast_weights=True)
    c2_st = EmbeddedL4Codec(v2_weights, v2_tok, use_copy_cache=True, use_fast_weights=False)
    c2_fw = EmbeddedL4Codec(v2_weights, v2_tok, use_copy_cache=True, use_fast_weights=True)

    real_py = (ROOT / "src" / "hf_ai_modem" / "l3_link" / "interleaver.py").read_bytes()
    real_spec = (ROOT / "SPEC.md").read_bytes()[:3200]
    json_stream = b"\n".join(
        f'{{"ts":{1735420800+i*30},"call":"K6PGV","grid":"CM96","snr_db":{-2.5+0.4*i:.1f},"mcs":2,"vbat":{12.4-0.02*i:.2f},"temp_c":{38.2+0.3*i:.1f},"crc_ok":true}}'.encode()
        for i in range(18)
    )
    cases = [
        ("1-Sent HF Chat", b"CQ CQ DE K6PGV/P CM96 X6100 5W portable Monterey Bay, how copy?"),
        (
            "Winlink Email",
            b"From: K6PGV@winlink.org\nTo: N6DIV@winlink.org\nSubject: Monterey Weather & Dive Report\n\n"
            b"Conditions at Breakwater Cove are calm this morning. Visibility 25 ft, water temp 54F, "
            b"light NW breeze 8 knots. Operating portable on 40m USB with Xiegu X6100 at 5 watts "
            b"internal battery and EFHW wire in the cypress trees. Signal reports S7 to S9 across CA.\n"
            b"Will check back on 7074 kHz at 1800 UTC. 73 de K6PGV\n",
        ),
        (
            "English Prose",
            b"The propagation of high-frequency radio waves across the ionosphere depends strongly on "
            b"solar flux, geomagnetic activity, and the time of day. During quiet mid-latitude evenings, "
            b"signals on forty meters bounce cleanly off the F2 layer with modest multipath delay spread "
            b"of half a millisecond to one millisecond. However, distant thunderstorm activity injects "
            b"impulsive non-Gaussian lightning static across the entire passband, while adjacent voice "
            b"and Morse stations create sharp narrowband interference peaks. Combining a low-PAPR "
            b"single-carrier waveform with an integer neural arithmetic coder allows portable five-watt "
            b"transceivers to pass long emails and source files in a single five-second transmission "
            b"without overheating the final amplifier or relying on proprietary hardware modems.",
        ),
        ("Real Python", real_py),
        ("Real SPEC.md", real_spec),
        ("JSON Telemetry", json_stream),
    ]
    qso_turns = [
        b"K6PGV: CQ CQ DE K6PGV/P CM96 X6100 5W Monterey Bay, over.",
        b"N6DIV: K6PGV DE N6DIV/M 579 in Santa Cruz, copying you solid on 40m, over.",
        b"K6PGV: N6DIV DE K6PGV QSL 589 here at Pacific Grove, running EFHW wire in the cypress trees, over.",
        b"N6DIV: K6PGV DE N6DIV roger on the EFHW! How is the Monterey Bay swell looking for Saturday diving? Over.",
        b"K6PGV: N6DIV DE K6PGV NOAA buoy 46042 showing 5 ft NW at 11s, Breakwater Cove vis 25 ft, water 54F, over.",
        b"N6DIV: K6PGV DE N6DIV sounds great! Bringing two AL80 nitrox 32% tanks and camera housing, meet 0800 local? Over.",
        b"K6PGV: N6DIV DE K6PGV QSL 0800 local at the Breakwater wall, will send updated METAR via Winlink tonight, over.",
        b"N6DIV: K6PGV DE N6DIV roger wilco, thanks for the QSO on 40m, 73 de N6DIV SK.",
    ]

    print(f"\n{'='*112}")
    print("HEAD-TO-HEAD A/B: L4 v1 (3.0M enwik8) vs L4 v2 (5.0M d=256 Balanced 681 MB AurnixNAS Corpus)")
    print(f"{'='*112}")
    print(
        f"{'Payload':<16} | {'Raw':>5} | {'zstd19':>6} | {'v1(Stat)':>8} | {'v2(Stat)':>12} | "
        f"{'v1(+FW)':>8} | {'v2(+FW)':>12} | {'v2 Ratio (b/B)':>14}"
    )
    print("-" * 112)
    for name, data in cases:
        z_l = len(z19.compress(data))
        l1s = len(c1_st.encode_compact(data))
        l2s = len(c2_st.encode_compact(data))
        l1f = len(c1_fw.encode_compact(data))
        p2f = c2_fw.encode_compact(data)
        assert c2_fw.decode_compact(p2f) == data
        l2f = len(p2f)
        best = min(l2s, l2f)
        print(
            f"{name:<16} | {len(data):>4}B | {z_l:>5}B | {l1s:>7}B | {l2s:>5}B({l2s-l1s:+4d}) | "
            f"{l1f:>7}B | {l2f:>5}B({l2f-l1f:+4d}) | {len(data)/best:>5.2f}x ({best*8/len(data):.2f})"
        )

    def _qso(ww, tt, fw):
        tx = QSOContextSession(ww, tt, use_fast_weights=fw)
        rx = QSOContextSession(ww, tt, use_fast_weights=fw)
        tot = 0
        for t in qso_turns:
            wire = tx.encode_turn(t)
            assert rx.decode_turn(wire) == t
            tot += len(wire)
        return tot

    q_raw = sum(len(t) for t in qso_turns)
    q1s, q2s = _qso(v1_w, v1_tok, False), _qso(v2_weights, v2_tok, False)
    q1f, q2f = _qso(v1_w, v1_tok, True), _qso(v2_weights, v2_tok, True)
    best_q = min(q2s, q2f)
    print(
        f"{'8-Turn QSO':<16} | {q_raw:>4}B | {len(z19.compress(b'\\n'.join(qso_turns))):>5}B | {q1s:>7}B | {q2s:>5}B({q2s-q1s:+4d}) | "
        f"{q1f:>7}B | {q2f:>5}B({q2f-q1f:+4d}) | {q_raw/best_q:>5.2f}x ({best_q*8/q_raw:.2f})"
    )
    print("=" * 112)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train L4 v2 d=256 on AurnixNAS 681 MB balanced corpus")
    parser.add_argument("--prep-only", action="store_true", help="Only sync, train BPE, and tokenize")
    parser.add_argument("--steps", type=int, default=14000)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--d-ff", type=int, default=512)
    parser.add_argument("--n-layers", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--gpu-mem-frac", type=float, default=0.55)
    parser.add_argument("--gpu-duty", type=float, default=0.60)
    args = parser.parse_args()

    data_dir = ROOT / "data"
    corpus_dir = data_dir / "balanced_v2"
    models_dir = ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    sync_corpus_from_nas(corpus_dir)
    tok, tok_path, tr_path, va_path = prepare_tokenizer_and_tokens(corpus_dir, models_dir, data_dir)
    if args.prep_only:
        print("[prep-only] Tokenizer & token arrays ready.", flush=True)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(max(0.1, min(0.85, args.gpu_mem_frac)), 0)
    print(
        f"[train-v2] Device: {device}"
        + (f" ({torch.cuda.get_device_name(0)}, mem_cap={args.gpu_mem_frac:.0%}, duty={args.gpu_duty:.0%})" if device.type == "cuda" else ""),
        flush=True,
    )

    train_ids = np.load(tr_path, mmap_mode="r")
    val_ids = np.load(va_path)
    sample_ids = [int(t) for t in val_ids[:15000] if int(t) != EOS_TOKEN_ID]
    val_bpt = len(tok.decode(sample_ids)) / max(1, len(sample_ids))
    print(f"[tok] Balanced v2 val bytes/token = {val_bpt:.3f} (train={len(train_ids)/1e6:.2f}M toks)", flush=True)

    torch.manual_seed(2027)
    model = HFRWKVTorch(
        vocab_size=tok.vocab_size,
        d_model=args.d_model,
        d_ff=args.d_ff,
        n_layers=args.n_layers,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[model] HFRWKVTorch v2: {n_params/1e6:.2f}M params "
        f"(V={tok.vocab_size}, D={args.d_model}, F={args.d_ff}, L={args.n_layers})",
        flush=True,
    )

    ckpt_path = data_dir / "hf_rwkv_v2_d256_ckpt.pt"
    if args.resume and ckpt_path.exists():
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        print(f"[resume] Loaded {ckpt_path}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.02)
    B, T = args.batch_size, args.seq_len
    n_tr, n_va = len(train_ids), len(val_ids)
    rng = np.random.default_rng(2027)

    def _eval_bpb() -> float:
        model.eval()
        losses = []
        with torch.no_grad():
            for _ in range(30):
                st = rng.integers(0, n_va - T - 2, size=B)
                b = np.stack([val_ids[s : s + T + 1] for s in st]).astype(np.int64)
                xb = torch.from_numpy(b[:, :-1]).to(device)
                yb = torch.from_numpy(b[:, 1:]).to(device)
                losses.append(float(F.cross_entropy(model(xb).reshape(-1, tok.vocab_size), yb.reshape(-1)).item()))
        model.train()
        return (float(np.mean(losses)) / math.log(2.0)) / val_bpt

    t0 = time.time()
    warmup = min(400, args.steps // 15)
    qat_start = int(args.steps * 0.82)
    best_bpb = 99.0
    best_sd = None

    model.train()
    for step in range(1, args.steps + 1):
        use_qat = step >= qat_start
        if step <= warmup:
            cur_lr = args.lr * step / max(1, warmup)
        else:
            prog = (step - warmup) / max(1, args.steps - warmup)
            cur_lr = args.lr * (0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        st = rng.integers(0, n_tr - T - 2, size=B)
        b = np.stack([np.asarray(train_ids[s : s + T + 1], dtype=np.int64) for s in st])
        xb = torch.from_numpy(b[:, :-1]).to(device)
        yb = torch.from_numpy(b[:, 1:]).to(device)

        ts = time.perf_counter()
        logits = model(xb, qat=use_qat)
        loss = F.cross_entropy(logits.reshape(-1, tok.vocab_size), yb.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        # Shared-desktop GPU duty-cycle pacing (strictly <= args.gpu_duty!)
        if device.type == "cuda" and 0.05 < args.gpu_duty < 0.99:
            torch.cuda.synchronize()
            dt = time.perf_counter() - ts
            time.sleep(dt * (1.0 - args.gpu_duty) / args.gpu_duty)

        if step % 500 == 0 or step == args.steps:
            vb = _eval_bpb()
            el = time.time() - t0
            tps = (step * B * T) / max(el, 1e-3)
            tag = " [QAT]" if use_qat else ""
            print(
                f"[v2 step {step:5d}/{args.steps}]{tag} lr={cur_lr:.2e} loss={loss.item():.3f} "
                f"val_bpb={vb:.3f} ({8.0/vb:.2f}x) | {tps/1e3:.1f}k tok/s | {el/60:.1f}m",
                flush=True,
            )
            if vb < best_bpb:
                best_bpb = vb
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                torch.save(best_sd, ckpt_path)

    if best_sd is not None:
        model.load_state_dict(best_sd)
    model.eval()

    v2_w = export_torch_to_int8(model)
    v2_path = models_dir / "hf_rwkv_l4_v2_d256.hfrwkv"
    v2_sha = v2_w.save(v2_path)
    print(
        f"\n[export] Saved pure-INT8 {v2_path.name} ({v2_path.stat().st_size/(1024*1024):.2f} MiB, "
        f"{v2_w.param_count()/1e6:.2f}M params, sha256={v2_sha})",
        flush=True,
    )

    # Pin v2 candidate in MANIFEST.json without overwriting v1 yet
    mp = models_dir / "MANIFEST.json"
    man = json.loads(mp.read_text(encoding="utf-8"))
    man["models"]["l4_embedded_v2_d256"] = {
        "status": "trained_verified",
        "file": f"models/{v2_path.name}",
        "size_bytes": v2_path.stat().st_size,
        "params": v2_w.param_count(),
        "d_model": args.d_model,
        "d_ff": args.d_ff,
        "n_layers": args.n_layers,
        "sha256": v2_sha,
        "tokenizer_file": f"models/{tok_path.name}",
        "tokenizer_sha256": hashlib.sha256(tok_path.read_bytes()).hexdigest(),
        "lut_sha256": lut_tables_sha256(),
        "val_bpb": round(best_bpb, 4),
    }
    mp.write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")

    # Head-to-head A/B against v1!
    run_ab_benchmark(
        models_dir / "hf_rwkv_l4_lite.hfrwkv",
        models_dir / "tokenizer_bpe4k.json",
        v2_w,
        tok,
    )


if __name__ == "__main__":
    main()
