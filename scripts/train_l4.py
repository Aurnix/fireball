"""End-to-end Phase 1 training, INT8 export, SHA-256 pinning & benchmark script (GTX 1080 Ti).

Pipeline:
  1. Assemble clean multi-domain corpus:
       - enwik8 (100 MB English Wikipedia benchmark, auto-downloaded & cached)
       - Python stdlib / pure-Python source code (~15-25 MB from local Python install)
       - Synthetic HF amateur radio / Winlink / QSO / JSON / maritime / weather (~8 MB)
  2. Train pinned 4,096-vocab deterministic byte-BPE tokenizer (`models/tokenizer_bpe4k.json`).
  3. Train pinned 32 KB `zstd` HF dictionary (`models/zstd_hf_dict.bin`, CodecID `0x03`).
  4. Train ~2.8M param `HFRWKVTorch` (d=192, d_ff=384, L=6, V=4096) in pure FP32 on CUDA
     (optimal for GTX 1080 Ti Pascal) with cosine LR & held-out validation bpb tracking.
  5. Export to pure-integer `.hfrwkv` (`models/hf_rwkv_l4_lite.hfrwkv`), update
     `models/MANIFEST.json` with exact SHA-256 hashes, and benchmark against `zstd`
     on held-out unseen prose, Winlink emails, 1-sentence chats, code, JSON & random binary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sys
import time
import urllib.request
import zipfile

import numpy as np
import torch
import torch.nn.functional as F
import zstandard as zstd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hf_ai_modem.l4_codec.model_torch import HFRWKVTorch, export_torch_to_int8
from hf_ai_modem.l4_codec.rwkv_int8 import HFRWKVWeightsInt8, lut_tables_sha256
from hf_ai_modem.l4_codec.session import EmbeddedL4Codec, QSOContextSession
from hf_ai_modem.l4_codec.tokenizer import ByteBPETokenizer, EOS_TOKEN_ID


ENWIK8_URL = "https://mattmahoney.net/dc/enwik8.zip"


def download_enwik8(data_dir: Path) -> Path:
    enwik_path = data_dir / "enwik8"
    if enwik_path.exists() and enwik_path.stat().st_size == 100_000_000:
        return enwik_path
    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir / "enwik8.zip"
    if not zip_path.exists():
        print(f"[corpus] Downloading enwik8 from {ENWIK8_URL} ...")
        urllib.request.urlretrieve(ENWIK8_URL, zip_path)
    print("[corpus] Extracting enwik8 ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extract("enwik8", data_dir)
    return enwik_path


def harvest_python_code(max_bytes: int = 16_000_000) -> bytes:
    """Collect clean Python stdlib source code from the local Python installation."""
    stdlib_dir = Path(sys.base_prefix) / "Lib"
    chunks: list[bytes] = []
    total = 0
    for p in sorted(stdlib_dir.rglob("*.py")):
        if "site-packages" in p.parts or "test" in p.parts:
            continue
        try:
            raw = p.read_bytes()
        except OSError:
            continue
        if len(raw) < 200 or len(raw) > 250_000:
            continue
        chunks.append(raw + b"\n")
        total += len(raw) + 1
        if total >= max_bytes:
            break
    print(f"[corpus] Harvested {len(chunks)} stdlib .py files ({total / 1e6:.2f} MB)")
    return b"".join(chunks)


def generate_hf_radio_corpus(target_bytes: int = 6_000_000, seed: int = 2026) -> bytes:
    """Synthesize diverse HF Winlink emails, QSOs, weather reports, JSON telemetry & C snippets."""
    rng = random.Random(seed)
    calls = [
        "K1ABC", "W6XYZ", "N7QTH", "KB3FKJ", "VE3OPR", "G4RAD", "JA1HFQ",
        "W1AW", "K6PGV", "N0QRP", "KD9NAV", "VA7SEA", "VK2DX", "DL1QSO",
    ]
    qths = [
        "Monterey CA", "Pacific Grove CA", "State College PA", "Seattle WA",
        "San Francisco CA", "Big Sur CA", "Bodega Bay CA", "Santa Cruz CA",
        "Astoria OR", "Juneau AK", "Honolulu HI", "Portland ME",
    ]
    rigs = ["Xiegu X6100 5W", "X6100 10W", "IC-705 5W", "KX2 10W", "IC-7300 50W", "FT-891 25W"]
    ants = ["EFHW 40/20m", "linked dipole", "vertical whip", "magnetic loop", "Buddistick"]
    wx_cond = ["clear skies", "marine layer fog", "light rain", "gusty NW breeze", "calm swell"]
    bands = [("40m", "7074"), ("20m", "14074"), ("30m", "10136"), ("80m", "3573"), ("15m", "21074")]

    chunks: list[bytes] = []
    total = 0
    i = 0
    while total < target_bytes:
        c1, c2 = rng.sample(calls, 2)
        qth = rng.choice(qths)
        rig = rng.choice(rigs)
        ant = rng.choice(ants)
        band, freq = rng.choice(bands)
        snr = rng.uniform(-22.0, 18.0)
        vbat = rng.uniform(11.4, 13.8)
        wind_kt = rng.randint(2, 28)
        temp_c = rng.randint(4, 29)
        kind = i % 4
        if kind == 0:
            s = (
                f"From: {c1}@winlink.org\nTo: {c2}@winlink.org\n"
                f"Subject: Position & Weather Check-in #{i}\n\n"
                f"Operating portable from {qth} on {band} ({freq} kHz) using {rig} into {ant}. "
                f"Weather: {rng.choice(wx_cond)}, {temp_c}C, wind NW {wind_kt} kt. "
                f"Battery voltage {vbat:.1f}V, solar charging steady. Copy was solid at {snr:+.1f} dB. "
                f"Standing by for next schedule. 73 de {c1}\n\n"
            )
        elif kind == 1:
            s = (
                f"{c1}: CQ DE {c1} portable {qth} running {rig}, anyone copying on {band}?\n"
                f"{c2}: {c1} DE {c2} solid copy {snr:+.1f} dB, QSB light, how copy?\n"
                f"{c1}: Roger {c2}, QSL your report, battery at {vbat:.1f}V, 73 and good DX!\n\n"
            )
        elif kind == 2:
            s = (
                json.dumps(
                    {
                        "seq": i,
                        "src": c1,
                        "dst": c2,
                        "freq_khz": int(freq),
                        "snr_2500_db": round(snr, 1),
                        "mcs": rng.choice([-2, -1, 0, 1, 2, 3, 4]),
                        "vbat_v": round(vbat, 2),
                        "qth": qth,
                        "wx": {"temp_c": temp_c, "wind_kt": wind_kt},
                    },
                    separators=(",", ":"),
                )
                + "\n"
            )
        else:
            s = (
                f"/* Frame {i} DSP note ({band}) */\n"
                f"static inline int32_t clamp_q15(int32_t v) {{ "
                f"return v > 32767 ? 32767 : (v < -32767 ? -32767 : v); }}\n"
                f"if (snr_db < -10) switch_mode(MCS_DEEP_16FSK, {freq});\n\n"
            )
        b = s.encode("utf-8")
        chunks.append(b)
        total += len(b)
        i += 1

    print(f"[corpus] Generated synthetic HF/Winlink/JSON/C corpus ({total / 1e6:.2f} MB)")
    return b"".join(chunks)


def train_zstd_hf_dict(samples: list[bytes], dict_path: Path, dict_size: int = 32768) -> str:
    d = zstd.train_dictionary(dict_size, samples)
    raw = d.as_bytes()
    dict_path.parent.mkdir(parents=True, exist_ok=True)
    dict_path.write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()
    print(f"[zstd] Trained {len(raw)} B HF dictionary -> {dict_path} (sha256={sha[:12]}...)")
    return sha


_TAG_RE = re.compile(rb"<[^>]+>")
_LINK_PIPE_RE = re.compile(rb"\[\[[^|\]]+\|([^\]]+)\]\]")
_LINK_PLAIN_RE = re.compile(rb"\[\[([^\]]+)\]\]")
_CURLY_RE = re.compile(rb"\{\{[^}]{0,200}\}\}")


def clean_enwik_prose(raw: bytes) -> bytes:
    """Extract clean natural English prose paragraphs from enwik8 MediaWiki XML."""
    parts = re.findall(rb"<text[^>]*>(.*?)</text>", raw, flags=re.DOTALL)
    cleaned: list[bytes] = []
    for p in parts:
        p = _CURLY_RE.sub(b"", p)
        p = _LINK_PIPE_RE.sub(rb"\1", p)
        p = _LINK_PLAIN_RE.sub(rb"\1", p)
        p = _TAG_RE.sub(b"", p)
        p = p.replace(b"&amp;", b"&").replace(b"&lt;", b"<").replace(b"&gt;", b">").replace(b"&quot;", b'"')
        p = p.replace(b"'''", b"").replace(b"''", b"")
        if len(p) > 200:
            cleaned.append(p.strip() + b"\n\n")
    out = b"".join(cleaned)
    print(f"[corpus] Cleaned enwik8 prose: {len(raw)/1e6:.1f} MB XML -> {len(out)/1e6:.1f} MB clean English")
    return out


def tokenize_corpus_fast(docs: list[bytes], tok: ByteBPETokenizer) -> np.ndarray:
    """Exact piece-cached BPE tokenization with <EOS> boundaries (100% identical to inference)."""
    t0 = time.time()
    out_chunks: list[np.ndarray] = []
    total_raw = 0
    for doc in docs:
        if not doc:
            continue
        total_raw += len(doc)
        ids = tok.encode(doc, add_eos=True)
        out_chunks.append(np.array(ids, dtype=np.uint16))

    arr = np.concatenate(out_chunks)
    print(
        f"[tok] Tokenized {len(docs)} docs ({total_raw/1e6:.2f} MB) -> {len(arr)/1e6:.2f}M tokens "
        f"({total_raw/max(1, len(arr)):.2f} bytes/tok) in {time.time() - t0:.1f}s"
    )
    return arr


def held_out_benchmark(
    weights: HFRWKVWeightsInt8,
    tok: ByteBPETokenizer,
    hf_dict: bytes,
) -> None:
    """Benchmark on NEVER-SEEN-IN-TRAINING payloads across all required HF corpora."""
    rng = np.random.default_rng(999)
    cases: list[tuple[str, bytes]] = [
        (
            "1-Sent HF Chat (78 B)",
            b"Arrived at Moss Landing harbor 1510Z, wind NW 14kt, battery 12.7V, QRV 7074.",
        ),
        (
            "Winlink Email (442 B)",
            b"From: N6DIV@winlink.org\nTo: K6SEA@winlink.org\nSubject: Monterey Dive & Weather Log\n\n"
            b"Completed two dives at Breakwater Cove this morning. Visibility 25 feet, water temp 54F, "
            b"light northwest swell at 3 feet. Running the X6100 on 5 watts internal battery into a "
            b"linked dipole strung from the bluff. Evening band conditions look noisy with static "
            b"crashes on 40m, so will try 20m at 0100Z. Let me know if you need the tide chart. 73!\n",
        ),
        (
            "English Prose (1.0 kB)",
            b"The propagation of high-frequency radio waves across the ionosphere depends strongly on "
            b"solar flux, geomagnetic activity, and the time of day. During quiet mid-latitude evenings, "
            b"signals on forty meters bounce cleanly off the F2 layer with modest multipath delay spread "
            b"of half a millisecond to one millisecond. However, distant thunderstorm activity injects "
            b"impulsive non-Gaussian lightning static across the entire passband, while adjacent voice "
            b"and Morse stations create sharp narrowband interference peaks. Combining a low-PAPR "
            b"single-carrier waveform with an integer neural arithmetic coder allows portable five-watt "
            b"transceivers to pass long emails and source files in a single five-second transmission "
            b"without overheating the final amplifier or relying on proprietary hardware modems.\n",
        ),
        (
            "Python Code (726 B)",
            b"def selective_harq_step(buf, subframe_idx, rx_llrs, ldpc_decoder):\n"
            b"    \"\"\"Combine incoming soft LLRs and attempt CRC-verified LDPC decode.\"\"\"\n"
            b"    combined = buf.combine(subframe_idx, rx_llrs)\n"
            b"    bits, ok = ldpc_decoder.decode(combined, max_iter=30, damping=0.75)\n"
            b"    if not ok:\n"
            b"        bits, ok = ldpc_decoder.decode(combined, max_iter=30, osd_order=2)\n"
            b"    if ok:\n"
            b"        buf.mark_acked(subframe_idx)\n"
            b"        return bits, True\n"
            b"    return None, False\n\n"
            b"def format_csi_report(snr_db, doppler_hz, mcs):\n"
            b"    return {'snr_2500': round(snr_db, 1), 'doppler': round(doppler_hz, 2), 'mcs': mcs}\n",
        ),
        (
            "JSON Telemetry (416 B)",
            b'{"station":"K6PGV","grid":"CM96ao","rig":"Xiegu X6100 Turbo","fw":"0.3.17",'
            b'"freq_hz":7074000,"mode":"UW-SC-FDE","bw_hz":2400,"snr_2500_db":-1.5,'
            b'"doppler_hz":0.4,"mcs":2,"vbat_v":12.48,"temp_c":38.2,"subframes_ok":[1,1,1,0,1],'
            b'"notes":"Heavy QRN from inland storm cell, Cauchy blanker active, retrying subframe 3"}\n',
        ),
        ("Random Binary (512 B)", rng.bytes(512)),
    ]

    codec_nocache = EmbeddedL4Codec(weights, tok, use_copy_cache=False, hf_dict=hf_dict)
    codec_cache = EmbeddedL4Codec(weights, tok, use_copy_cache=True, hf_dict=hf_dict)
    z_plain = zstd.ZstdCompressor(level=19)
    z_dict = zstd.ZstdCompressor(level=19, dict_data=zstd.ZstdCompressionDict(hf_dict))

    print("\n" + "=" * 108)
    print("HELD-OUT COMPRESSION BENCHMARK (Pure-Integer HF-RWKV-INT8 vs zstd-19 vs zstd+HF-dict)")
    print("=" * 108)
    print(
        f"{'Corpus':<24} | {'Raw':>5} | {'zstd19':>11} | {'zstd+dict':>11} | "
        f"{'RWKV-INT8':>13} | {'RWKV+Copy':>13} | {'Best b/B':>8}"
    )
    print("-" * 108)

    for label, data in cases:
        n = len(data)
        zp = len(z_plain.compress(data))
        zd = len(z_dict.compress(data))
        r0 = codec_nocache.encode_compact(data)
        assert codec_nocache.decode_compact(r0) == data
        r1 = codec_cache.encode_compact(data)
        assert codec_cache.decode_compact(r1) == data

        best_bpb = (min(len(r1), zp, zd, n) * 8.0) / n
        print(
            f"{label:<24} | {n:4d}B | {zp:4d}B ({n/zp:4.2f}x) | {zd:4d}B ({n/zd:4.2f}x) | "
            f"{len(r0):4d}B ({n/len(r0):4.2f}x)   | {len(r1):4d}B ({n/len(r1):4.2f}x)   | {best_bpb:6.2f}"
        )

    # Multi-turn stateful QSO benchmark
    turns = [
        b"K6PGV: Calling N6DIV on 40m from Pacific Grove, running X6100 at 5 watts.",
        b"N6DIV: K6PGV solid copy from Pacific Grove! Your X6100 signal is -8 dB here.",
        b"K6PGV: Roger N6DIV, copying you well too. Water temp at Breakwater Cove is 54F.",
        b"N6DIV: Copy Breakwater Cove 54F, K6PGV. Meet at 0800 local tomorrow, 73!",
    ]
    tx = QSOContextSession(weights, tok, use_copy_cache=True, system_preamble=b"HF QSO:\n")
    rx = QSOContextSession(weights, tok, use_copy_cache=True, system_preamble=b"HF QSO:\n")
    raw_tot, stateless_tot, stateful_tot = 0, 0, 0
    for t in turns:
        raw_tot += len(t)
        stateless_tot += len(codec_cache.encode_compact(t))
        wire = tx.encode_turn(t)
        assert rx.decode_turn(wire) == t
        stateful_tot += len(wire)
    print("-" * 108)
    print(
        f"4-Turn Stateful QSO      | {raw_tot:4d}B | stateless={stateless_tot:3d}B "
        f"({raw_tot/stateless_tot:.2f}x) | stateful QSO={stateful_tot:3d}B "
        f"({raw_tot/stateful_tot:.2f}x, {stateful_tot*8/raw_tot:.2f} b/B)"
    )
    print("=" * 108)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & export HF-RWKV-INT8 Phase 1 L4 codec")
    parser.add_argument("--steps", type=int, default=4000, help="Optimizer steps")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--d-model", type=int, default=192)
    parser.add_argument("--d-ff", type=int, default=384)
    parser.add_argument("--n-layers", type=int, default=6)
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--resume", action="store_true", help="Resume from data/hf_rwkv_ckpt.pt")
    parser.add_argument("--full-corpus", action="store_true", help="Use full 96 MB enwik8 + all stdlib .py + 12 MB HF")
    parser.add_argument("--export-only", action="store_true", help="Skip training, export & bench ckpt")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--gpu-mem-frac", type=float, default=0.60, help="Cap VRAM share on shared desktop GPU")
    parser.add_argument("--gpu-duty", type=float, default=0.65, help="Target GPU duty cycle (<1.0 yields to desktop)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(max(0.1, min(0.95, args.gpu_mem_frac)), 0)
    print(
        f"[train] Device: {device}"
        + (f" ({torch.cuda.get_device_name(0)}, mem_cap={args.gpu_mem_frac:.0%}, duty={args.gpu_duty:.0%})" if device.type == "cuda" else "")
    )

    data_dir = ROOT / "data"
    models_dir = ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    # Fast-path if tokenizer, zstd dict, and tokenized corpus are already cached on disk
    tok_path = models_dir / "tokenizer_bpe4k.json"
    dict_path = models_dir / "zstd_hf_dict.bin"
    tag_c = "full_" if args.full_corpus else ""
    cache_path = data_dir / f"tokens_{tag_c}v{args.vocab_size}.npy"
    val_cache_path = data_dir / f"val_tokens_{tag_c}v{args.vocab_size}.npy"

    if tok_path.exists() and dict_path.exists() and cache_path.exists() and val_cache_path.exists():
        tok = ByteBPETokenizer.load(tok_path)
        tok_sha = hashlib.sha256(tok_path.read_bytes()).hexdigest()
        hf_dict = dict_path.read_bytes()
        dict_sha = hashlib.sha256(hf_dict).hexdigest()
        train_ids = np.load(cache_path)
        val_ids = np.load(val_cache_path)
        print(
            f"[cache] Loaded tokenizer (V={tok.vocab_size}), zstd dict ({len(hf_dict)} B), "
            f"tokens train={len(train_ids)/1e6:.2f}M / val={len(val_ids)/1e6:.2f}M"
        )
    else:
        # 1. Build multi-domain corpus
        py_bytes = harvest_python_code(max_bytes=28_000_000 if args.full_corpus else 16_000_000)
        hf_bytes = generate_hf_radio_corpus(target_bytes=12_000_000 if args.full_corpus else 8_000_000)
        if args.skip_download:
            enwik_bytes = b""
        else:
            enwik_path = download_enwik8(data_dir)
            enwik_all = enwik_path.read_bytes()
            enwik_slice = enwik_all[:96_000_000] if args.full_corpus else enwik_all[:60_000_000]
            enwik_bytes = clean_enwik_prose(enwik_slice)

        # 2. Train or load 4,096-vocab byte-BPE tokenizer
        if tok_path.exists():
            tok = ByteBPETokenizer.load(tok_path)
            tok_sha = hashlib.sha256(tok_path.read_bytes()).hexdigest()
            print(f"[tok] Loaded existing tokenizer {tok_path} (V={tok.vocab_size}, sha={tok_sha[:12]}...)")
        else:
            print(f"[tok] Training {args.vocab_size}-vocab Byte-BPE tokenizer ...")
            sample_chunks: list[bytes] = []
            for src, lim in ((enwik_bytes, 10_000_000), (py_bytes, 5_000_000), (hf_bytes, 4_000_000)):
                sub = src[:lim]
                for off in range(0, len(sub), 4096):
                    sample_chunks.append(sub[off : off + 4096])
            tok = ByteBPETokenizer.train_from_corpus(sample_chunks, vocab_size=args.vocab_size, min_pair_freq=5)
            tok_sha = tok.save(tok_path)
            print(f"[tok] Saved {tok_path} (V={tok.vocab_size}, sha={tok_sha[:12]}...)")

        # 3. Train 32 KB pinned zstd HF dictionary (CodecID 0x03)
        z_samples = [hf_bytes[i : i + 1024] for i in range(0, min(len(hf_bytes), 2_000_000), 1024)]
        z_samples += [py_bytes[i : i + 1024] for i in range(0, min(len(py_bytes), 1_000_000), 1024)]
        if enwik_bytes:
            z_samples += [enwik_bytes[i : i + 1024] for i in range(0, min(len(enwik_bytes), 1_000_000), 1024)]
        dict_sha = train_zstd_hf_dict(z_samples, dict_path, dict_size=32768)
        hf_dict = dict_path.read_bytes()

        # 4. Tokenize & cache training + validation streams with <EOS> doc boundaries
        tr_docs: list[bytes] = []
        va_docs: list[bytes] = []
        for src, split in ((enwik_bytes, 0.97), (py_bytes, 0.95), (hf_bytes, 0.95)):
            if not src:
                continue
            cut = int(len(src) * split)
            tr, va = src[:cut], src[cut:]
            for d in tr.split(b"\n\n"):
                if len(d) >= 32:
                    tr_docs.append(d + b"\n")
            for d in va.split(b"\n\n"):
                if len(d) >= 32:
                    va_docs.append(d + b"\n")
        random.Random(42).shuffle(tr_docs)
        random.Random(43).shuffle(va_docs)
        train_ids = tokenize_corpus_fast(tr_docs, tok)
        val_ids = tokenize_corpus_fast(va_docs[:4000], tok)
        np.save(cache_path, train_ids)
        np.save(val_cache_path, val_ids)

    # Compute exact bytes/token on val (excluding EOS tokens) for accurate bpb reporting
    sample_ids = [int(t) for t in val_ids[:12000] if int(t) != EOS_TOKEN_ID]
    val_bytes_per_tok = len(tok.decode(sample_ids)) / max(1, len(sample_ids))
    print(f"[tok] Measured val bytes/token = {val_bytes_per_tok:.3f}")

    # 5. Train HFRWKVTorch in pure FP32 on GTX 1080 Ti
    torch.manual_seed(2026)
    model = HFRWKVTorch(
        vocab_size=tok.vocab_size,
        d_model=args.d_model,
        d_ff=args.d_ff,
        n_layers=args.n_layers,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[model] HFRWKVTorch: {n_params/1e6:.2f}M params "
        f"(V={tok.vocab_size}, D={args.d_model}, F={args.d_ff}, L={args.n_layers})"
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.02)
    B, T = args.batch_size, args.seq_len
    n_train = len(train_ids)
    n_val = len(val_ids)
    rng = np.random.default_rng(2026)

    def _eval_val_bpb() -> float:
        model.eval()
        losses = []
        with torch.no_grad():
            for _ in range(25):
                starts = rng.integers(0, n_val - T - 2, size=B)
                batch = np.stack([val_ids[s : s + T + 1] for s in starts]).astype(np.int64)
                xb = torch.from_numpy(batch[:, :-1]).to(device)
                yb = torch.from_numpy(batch[:, 1:]).to(device)
                logits = model(xb)
                loss = F.cross_entropy(logits.reshape(-1, tok.vocab_size), yb.reshape(-1))
                losses.append(float(loss.item()))
        model.train()
        mean_nats_per_tok = float(np.mean(losses))
        return (mean_nats_per_tok / math.log(2.0)) / val_bytes_per_tok

    t_start = time.time()
    warmup = min(200, args.steps // 10)
    # Train full FP32 through first 80% even on long --resume runs, then QAT-polish the final 20%!
    qat_start = int(args.steps * 0.80) if args.steps >= 3000 else (0 if args.resume else int(args.steps * 0.85))
    best_bpb = 99.0
    best_state = None
    ckpt_path = data_dir / "hf_rwkv_ckpt.pt"

    if (args.resume or args.export_only) and ckpt_path.exists():
        state = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(state)
        best_bpb = _eval_val_bpb()
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"[resume] Loaded {ckpt_path} -> initial val_bpb={best_bpb:.3f} ({8.0/best_bpb:.2f}x)")

    if not args.export_only:
        model.train()
        for step in range(1, args.steps + 1):
            use_qat = step >= qat_start
            # Cosine schedule with linear warmup
            if step <= warmup:
                lr = args.lr * step / max(1, warmup)
            else:
                prog = (step - warmup) / max(1, args.steps - warmup)
                lr = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = lr

            starts = rng.integers(0, n_train - T - 2, size=B)
            batch = np.stack([train_ids[s : s + T + 1] for s in starts]).astype(np.int64)
            xb = torch.from_numpy(batch[:, :-1]).to(device)
            yb = torch.from_numpy(batch[:, 1:]).to(device)

            t_step0 = time.perf_counter()
            logits = model(xb, qat=use_qat)
            loss = F.cross_entropy(logits.reshape(-1, tok.vocab_size), yb.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if device.type == "cuda" and 0.05 < args.gpu_duty < 0.99:
                torch.cuda.synchronize()
                step_dt = time.perf_counter() - t_step0
                time.sleep(step_dt * (1.0 - args.gpu_duty) / args.gpu_duty)

            if step % 250 == 0 or step == args.steps:
                val_bpb = _eval_val_bpb()
                tok_seen = step * B * T
                elapsed = time.time() - t_start
                tps = tok_seen / max(elapsed, 1e-3)
                tag = " [QAT]" if use_qat else ""
                print(
                    f"[step {step:5d}/{args.steps}]{tag} lr={lr:.2e} train_loss={loss.item():.3f} "
                    f"val_bpb={val_bpb:.3f} ({8.0/val_bpb:.2f}x) | {tps/1e3:.1f}k tok/s | {elapsed:.0f}s"
                )
                if val_bpb < best_bpb:
                    best_bpb = val_bpb
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    torch.save(best_state, ckpt_path)

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    # 6. Export to pure-integer `.hfrwkv` & pin SHA-256 in models/MANIFEST.json
    weights = export_torch_to_int8(model)
    w_path = models_dir / "hf_rwkv_l4_lite.hfrwkv"
    w_sha = weights.save(w_path)
    size_mb = w_path.stat().st_size / (1024 * 1024)
    print(f"\n[export] Saved pure-INT8 {w_path} ({size_mb:.2f} MB, {weights.param_count()/1e6:.2f}M params)")
    print(f"[export] SHA-256 = {w_sha}")

    # Reload with SHA-256 verification
    verified_w = HFRWKVWeightsInt8.load(w_path, expected_sha256=w_sha)

    # Update MANIFEST.json
    manifest_path = models_dir / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["models"]["l4_embedded_0x01"].update(
        {
            "status": "trained_verified",
            "architecture": "HF-RWKV-INT8 (Token-Shifted RG-LRU + ReLU2 ChannelMix + RMSNorm)",
            "file": "models/hf_rwkv_l4_lite.hfrwkv",
            "size_bytes": w_path.stat().st_size,
            "params": verified_w.param_count(),
            "d_model": args.d_model,
            "d_ff": args.d_ff,
            "n_layers": args.n_layers,
            "vocab_size": tok.vocab_size,
            "val_bpb_fp32": round(best_bpb, 4),
            "sha256": w_sha,
            "lut_sha256": lut_tables_sha256(),
            "tokenizer_file": "models/tokenizer_bpe4k.json",
            "tokenizer_sha256": tok_sha,
        }
    )
    manifest["models"]["l4_zstd_hf_dict_0x03"] = {
        "status": "trained_verified",
        "codec_id": "0x03",
        "file": "models/zstd_hf_dict.bin",
        "size_bytes": dict_path.stat().st_size,
        "sha256": dict_sha,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[manifest] Updated {manifest_path}")

    # 7. Run held-out benchmark!
    held_out_benchmark(verified_w, tok, hf_dict)


if __name__ == "__main__":
    main()
