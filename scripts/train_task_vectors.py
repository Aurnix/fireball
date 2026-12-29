"""Train & benchmark 4 pure-integer Domain Task Vectors (.hftv) via Weight-Space Arithmetic.

Respects the shared desktop GTX 1080 Ti constraint strictly:
  - Caps VRAM at 55% (`--gpu-mem-frac 0.55`)
  - Paces every optimizer step to ~60% GPU duty cycle (`--gpu-duty 0.60`)

Builds 4 strictly leak-free domain specialists from `data/hf_rwkv_ckpt.pt`:
  1. `prose`       (clean English prose)
  2. `code`        (Python stdlib + C/markdown, excluding hf-ai-modem!)
  3. `hf_winlink`  (HF QSOs, Winlink emails, ICS-213, live NOAA NWS marine/METAR if reachable)
  4. `json_telem`  (diverse structured JSON telemetry/configs/logs)

Then SVD-extracts compact INT8 `.hftv` task vectors, pins them in `MANIFEST.json`, and
benchmarks single specialists + weight-space blends + task-vector negation both standalone
and stacked with Pure-Integer Online Fast Weights!
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time
import urllib.request

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hf_ai_modem.l4_codec.model_torch import HFRWKVTorch
from hf_ai_modem.l4_codec.rwkv_int8 import HFRWKVWeightsInt8
from hf_ai_modem.l4_codec.session import EmbeddedL4Codec, QSOContextSession
from hf_ai_modem.l4_codec.task_vectors import (
    TaskVectorInt8,
    extract_task_vector_from_torch,
    merge_task_vectors_int8,
)
from hf_ai_modem.l4_codec.tokenizer import ByteBPETokenizer, EOS_TOKEN_ID

# Reuse corpus cleaners from train_l4 without leaking test samples
sys.path.insert(0, str(ROOT / "scripts"))
from train_l4 import clean_enwik_prose, harvest_python_code, tokenize_corpus_fast


def fetch_noaa_bulletins(max_bytes: int = 400_000) -> bytes:
    """Best-effort pull of live public NOAA/NWS marine & coastal bulletins (strictly public data)."""
    urls = [
        "https://tgftp.nws.noaa.gov/data/forecasts/marine/coastal/pz/pzz530.txt",
        "https://tgftp.nws.noaa.gov/data/forecasts/marine/coastal/pz/pzz560.txt",
        "https://tgftp.nws.noaa.gov/data/forecasts/marine/offshore/pz/pzz820.txt",
        "https://tgftp.nws.noaa.gov/data/forecasts/marine/high_seas/north_pacific.txt",
        "https://tgftp.nws.noaa.gov/data/forecasts/marine/high_seas/north_atlantic.txt",
        "https://tgftp.nws.noaa.gov/data/raw/fz/fzus66.kmtr.cwf.mtr.txt",
    ]
    chunks: list[bytes] = []
    for u in urls:
        try:
            with urllib.request.urlopen(u, timeout=4) as resp:
                chunks.append(resp.read(120_000) + b"\n\n")
        except Exception:
            pass
    out = b"".join(chunks)
    if out:
        print(f"[noaa] Fetched {len(out)/1024:.1f} KB of live public NOAA marine forecasts")
    return out[:max_bytes]


def build_hf_winlink_corpus(target_bytes: int = 5_000_000) -> bytes:
    """Diverse HF Winlink email, QSO, ICS-213, APRS & weather corpus (disjoint from Monterey test!)."""
    rng = random.Random(20261229)
    calls = [
        "W1AW", "K2MTR", "N3PAQ", "W4RLY", "K5TEX", "W6SFO", "K7SEA", "N8OHI", "W9CHI", "K0DEN",
        "VE3TOR", "VE7VAN", "G3XJP", "DL1HAM", "JA1YVT", "VK2SYD", "ZL1AKL", "EA4RCH", "F6KOP",
    ]
    qths = [
        "Boston MA", "Seattle WA", "Denver CO", "Austin TX", "Portland OR", "San Diego CA",
        "Halifax NS", "Anchorage AK", "Honolulu HI", "Fairbanks AK", "Key West FL", "Duluth MN",
        "Bozeman MT", "Burlington VT", "Asheville NC", "Bend OR", "Flagstaff AZ",
    ]
    rigs = ["IC-705", "KX2", "KX3", "FT-891", "IC-7300", "TS-590SG", "G90", "QMX", "FT-818"]
    ants = ["dipole at 30ft", "vertical on ground radials", "linked dipole", "random wire", "buddipole", "loop"]
    bands = ["80m", "60m", "40m", "30m", "20m", "17m", "15m", "10m"]
    grids = ["FN42", "CN87", "DM79", "EM10", "CN85", "DM12", "FN84", "BP51", "BL11", "EL94", "EN36"]
    subjects = [
        "Weekly ARES Check-In", "Offshore Passage Position Report", "ICS-213 Field SitRep",
        "Shelter Supply Request", "Weather Observation & Barometer", "POTA Activation Log",
        "Repeater Battery Telemetry", "Trailhead Check-In", "RMS Gateway Propagation Note",
    ]
    wx_lines = [
        "Barometer steady at 1016 hPa, light variable breeze 6 kt, broken cumulus at 4500 ft.",
        "Cold front passing with gusts to 28 kt from WSW, heavy rain showers, visibility 3 miles.",
        "Clear skies overnight, temperature 42F, dewpoint 36F, calm seas 2 ft at 9 seconds.",
        "Offshore ridge building, easterly wind 12 to 18 kt, moderate chop, good HF skywave on 20m.",
        "Solar flux 148, A-index 9, K-index 2; 40m regional NVIS open with light static crashes.",
    ]

    noaa = fetch_noaa_bulletins()
    chunks = [noaa] if noaa else []
    total = len(noaa)

    while total < target_bytes:
        c1, c2 = rng.sample(calls, 2)
        q1, q2 = rng.sample(qths, 2)
        g1, g2 = rng.sample(grids, 2)
        band = rng.choice(bands)
        rig = rng.choice(rigs)
        ant = rng.choice(ants)
        pwr = rng.choice([5, 10, 15, 25, 50, 100])
        rst1 = rng.choice(["559", "579", "599", "55", "57", "59", "449"])
        rst2 = rng.choice(["569", "589", "599", "56", "58", "59"])
        snr = rng.randint(-18, 18)
        freq = rng.choice([3585, 3592, 7042, 7068, 7102, 10132, 14078, 14105, 18104, 21080])
        utc = f"{rng.randint(0,23):02d}{rng.randint(0,59):02d}Z"

        kind = rng.random()
        if kind < 0.40:
            subj = rng.choice(subjects)
            wx = rng.choice(wx_lines)
            txt = (
                f"From: {c1}@winlink.org\nTo: {c2}@winlink.org\nSubject: {subj}\n\n"
                f"Station {c1} checking in from {q1} ({g1}) at {utc} on {band} ({freq} kHz). "
                f"Running {rig} at {pwr}W into a {ant}. {wx} "
                f"Battery bank at {rng.uniform(12.1, 13.6):.1f}V, solar charging nominal. "
                f"Next scheduled net at {rng.randint(0,23):02d}00 UTC. 73 de {c1}\n\n"
            )
        elif kind < 0.72:
            txt = (
                f"{c1}: CQ CQ DE {c1} {c1} {g1} PSE K\n"
                f"{c2}: {c1} DE {c2} UR {rst1} in {q2} ({g2}), SNR {snr:+d} dB, over.\n"
                f"{c1}: {c2} DE {c1} QSL TU UR {rst2} here in {q1}. Rig {rig} {pwr}W {ant}, over.\n"
                f"{c2}: {c1} DE {c2} roger solid copy on {band}, {rng.choice(wx_lines)} 73 SK.\n\n"
            )
        else:
            txt = (
                f"ICS-213 GENERAL MESSAGE\n"
                f"TO: {c2} (Net Control, {q2})\nFROM: {c1} (Field Unit {g1})\n"
                f"DATE: 2026-{rng.randint(1,12):02d}-{rng.randint(1,28):02d} {utc}\n"
                f"SUBJECT: {rng.choice(subjects)}\n"
                f"MESSAGE: All personnel accounted for. Power generator fuel at {rng.randint(45,98)} pct. "
                f"Road access clear on Hwy {rng.randint(1,99)}. {rng.choice(wx_lines)} Requesting relay via {band}.\n"
                f"APPROVED BY: {c1} / ARES\n\n"
            )
        b = txt.encode("utf-8")
        chunks.append(b)
        total += len(b)
    return b"".join(chunks)


def build_json_telem_corpus(target_bytes: int = 12_000_000, pure_json_path: Path | None = None) -> bytes:
    """Compact wire-format JSON: minified real GitHub JSON + diverse multi-schema NDJSON telemetry."""
    rng = random.Random(20261230)
    chunks: list[bytes] = []
    total = 0

    # 1. Minify real CommitPackFT JSON objects into compact HF-wire format (no 4-space pretty indent!)
    if pure_json_path is not None and pure_json_path.exists():
        raw_docs = pure_json_path.read_bytes()[:28_000_000].split(b"\n\n<|doc|>\n\n")
        for rd in raw_docs:
            try:
                obj = json.loads(rd.decode("utf-8", errors="ignore"))
                compact = json.dumps(obj, separators=(",", ":")).encode("utf-8")
            except Exception:
                continue
            if 40 <= len(compact) <= 6000:
                chunks.append(compact + b"\n")
                total += len(compact) + 1
                if total >= int(target_bytes * 0.45):
                    break

    # 2. Diverse multi-schema compact NDJSON telemetry (disjoint schemas -> learns compact JSON syntax!)
    stations = ["W1AW", "K2MTR", "N3PAQ", "W6SFO", "K7SEA", "VE7VAN", "N0DEN", "W4RLY", "K5TEX", "DL1HAM", "JA1YVT"]
    grids = ["FN42", "CN87", "DM79", "EM10", "FN84", "EL94", "EN36", "DN40", "CM87", "DM12"]
    modes = ["QPSK", "8PSK", "16APSK", "BPSK", "16FSK", "32FSK", "64QAM"]
    key_pools = [
        ("t", "id", "loc", "db", "v", "c", "ok"),
        ("time", "sta", "qth", "snr", "bat", "tmp", "pass"),
        ("epoch", "src", "grid", "rssi", "mv", "deg", "valid"),
        ("seq", "node", "zone", "ebn0", "pwr", "hum", "ack"),
        ("utc", "rig", "band", "fer", "amp", "baro", "rx"),
    ]
    while total < target_bytes:
        sta = rng.choice(stations)
        grid = rng.choice(grids)
        t0 = rng.randint(1700000000, 1790000000)
        step_s = rng.choice([5, 10, 15, 30, 60, 120])
        kp = rng.choice(key_pools)
        snr0 = rng.uniform(-18.0, 22.0)
        v0 = rng.uniform(11.4, 14.2)
        c0 = rng.uniform(-5.0, 48.0)
        n_rows = rng.randint(8, 22)
        lines = []
        for i in range(n_rows):
            rec = {
                kp[0]: t0 + i * step_s,
                kp[1]: sta,
                kp[2]: grid,
                kp[3]: round(snr0 + rng.uniform(-0.8, 0.8) + 0.2 * i, 1),
                "mode": rng.choice(modes),
                kp[4]: round(v0 - 0.01 * i, 2),
                kp[5]: round(c0 + 0.15 * i, 1),
                kp[6]: rng.random() > 0.08,
            }
            lines.append(json.dumps(rec, separators=(",", ":")))
        block = ("\n".join(lines) + "\n\n").encode("utf-8")
        chunks.append(block)
        total += len(block)

    rng.shuffle(chunks)
    return b"".join(chunks)[:target_bytes]


def fine_tune_domain(
    base_state: dict[str, torch.Tensor],
    train_ids: np.ndarray,
    val_ids: np.ndarray,
    *,
    name: str,
    vocab_size: int,
    d_model: int,
    d_ff: int,
    n_layers: int,
    steps: int,
    batch_size: int,
    seq_len: int,
    lr: float,
    gpu_duty: float,
    device: torch.device,
) -> HFRWKVTorch:
    model = HFRWKVTorch(vocab_size=vocab_size, d_model=d_model, d_ff=d_ff, n_layers=n_layers).to(device)
    model.load_state_dict(base_state)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    rng = np.random.default_rng(abs(hash(name)) % (2**31))
    n_tr = len(train_ids)
    n_va = len(val_ids)

    def _val_loss() -> float:
        model.eval()
        ls = []
        with torch.no_grad():
            for _ in range(12):
                st = rng.integers(0, n_va - seq_len - 2, size=batch_size)
                b = np.stack([val_ids[s : s + seq_len + 1] for s in st]).astype(np.int64)
                xb = torch.from_numpy(b[:, :-1]).to(device)
                yb = torch.from_numpy(b[:, 1:]).to(device)
                ls.append(float(F.cross_entropy(model(xb).reshape(-1, vocab_size), yb.reshape(-1)).item()))
        model.train()
        return float(np.mean(ls))

    init_loss = _val_loss()
    best_loss = init_loss
    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    t0 = time.time()
    warmup = max(20, steps // 10)
    model.train()

    for step in range(1, steps + 1):
        # Keep QAT active throughout specialist tuning so deltas stay inside INT8 valleys!
        use_qat = True
        if step <= warmup:
            cur_lr = lr * step / warmup
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        st = rng.integers(0, n_tr - seq_len - 2, size=batch_size)
        b = np.stack([train_ids[s : s + seq_len + 1] for s in st]).astype(np.int64)
        xb = torch.from_numpy(b[:, :-1]).to(device)
        yb = torch.from_numpy(b[:, 1:]).to(device)

        ts = time.perf_counter()
        logits = model(xb, qat=use_qat)
        loss = F.cross_entropy(logits.reshape(-1, vocab_size), yb.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        # Shared-desktop GPU duty-cycle pacing (never peg 100%!)
        if device.type == "cuda" and 0.05 < gpu_duty < 0.99:
            torch.cuda.synchronize()
            dt = time.perf_counter() - ts
            time.sleep(dt * (1.0 - gpu_duty) / gpu_duty)

        if step % max(1, steps // 4) == 0 or step == steps:
            vl = _val_loss()
            if vl < best_loss:
                best_loss = vl
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"  [{name:<10}] step {step:4d}/{steps}{' [QAT]' if use_qat else '      '} "
                f"val_nats={vl:.3f} (init {init_loss:.3f} -> best {best_loss:.3f}) | {time.time()-t0:.0f}s"
            )

    model.load_state_dict(best_sd)
    model.eval()
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & benchmark pure-INT8 Domain Task Vectors")
    parser.add_argument("--steps", type=int, default=360)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1.0e-4)
    parser.add_argument("--r-layer", type=int, default=12)
    parser.add_argument("--r-embed", type=int, default=24)
    parser.add_argument("--only", nargs="*", default=None, help="Optional subset of domain names to retrain")
    parser.add_argument("--gpu-mem-frac", type=float, default=0.55)
    parser.add_argument("--gpu-duty", type=float, default=0.60)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(max(0.1, min(0.85, args.gpu_mem_frac)), 0)
    print(
        f"[tv] Device: {device}"
        + (f" ({torch.cuda.get_device_name(0)}, mem_cap={args.gpu_mem_frac:.0%}, duty={args.gpu_duty:.0%})" if device.type == "cuda" else "")
    )

    models_dir = ROOT / "models"
    data_dir = ROOT / "data"
    tok = ByteBPETokenizer.load(models_dir / "tokenizer_bpe4k.json")
    base_weights = HFRWKVWeightsInt8.load(models_dir / "hf_rwkv_l4_lite.hfrwkv")
    base_sd = torch.load(data_dir / "hf_rwkv_ckpt.pt", map_location="cpu", weights_only=True)

    base_model = HFRWKVTorch(
        vocab_size=base_weights.vocab_size,
        d_model=base_weights.d_model,
        d_ff=base_weights.d_ff,
        n_layers=base_weights.n_layers,
    ).eval()
    base_model.load_state_dict(base_sd)

    # 1. Build/load 4 strictly domain-isolated corpora (preferring pure AurnixNAS domain slices!)
    bal_dir = data_dir / "balanced_v2"
    sep_b = b"\n\n<|doc|>\n\n"
    if (bal_dir / "prose.txt").exists():
        print("[tv] Loading clean domain buckets from AurnixNAS balanced_v2 corpus...")
        prose_bytes = (bal_dir / "prose.txt").read_bytes()[:35_000_000].replace(sep_b, b"\n\n")
        if (bal_dir / "pure_python.txt").exists():
            code_bytes = (
                (bal_dir / "pure_python.txt").read_bytes()[:18_000_000].replace(sep_b, b"\n\n")
                + harvest_python_code(max_bytes=10_000_000)
            )
        else:
            code_bytes = (bal_dir / "code_json.txt").read_bytes()[:20_000_000].replace(sep_b, b"\n\n")
        hf_bytes = (
            (bal_dir / "noaa_hf.txt").read_bytes()[:14_000_000].replace(sep_b, b"\n\n")
            + (bal_dir / "email.txt").read_bytes()[:12_000_000].replace(sep_b, b"\n\n")
            + (bal_dir / "ham_tech_qa.txt").read_bytes()[:6_000_000].replace(sep_b, b"\n\n")
        )
        json_bytes = build_json_telem_corpus(
            target_bytes=14_000_000,
            pure_json_path=(bal_dir / "pure_json.txt") if (bal_dir / "pure_json.txt").exists() else None,
        )
    else:
        enwik_path = data_dir / "enwik8"
        prose_bytes = clean_enwik_prose(enwik_path.read_bytes()[:35_000_000]) if enwik_path.exists() else b""
        code_bytes = harvest_python_code(max_bytes=12_000_000)
        hf_bytes = build_hf_winlink_corpus(target_bytes=5_000_000)
        json_bytes = build_json_telem_corpus(target_bytes=8_000_000)

    domains: dict[str, bytes] = {
        "prose": prose_bytes,
        "code": code_bytes,
        "hf_winlink": hf_bytes,
        "json_telem": json_bytes,
    }

    tvs: dict[str, TaskVectorInt8] = {}
    tv_manifest: dict[str, dict] = {}
    tok_tag = f"v2c_d{base_weights.d_model}"

    for dname, raw_bytes in domains.items():
        tv_path = models_dir / f"tv_{dname}.hftv"
        if args.only and dname not in args.only and tv_path.exists():
            tv = TaskVectorInt8.load(tv_path)
            sha = hashlib.sha256(tv_path.read_bytes()).hexdigest()
            tvs[dname] = tv
            tv_manifest[dname] = {
                "file": f"models/tv_{dname}.hftv",
                "size_bytes": tv_path.stat().st_size,
                "r_layer": tv.r_layer,
                "r_embed": tv.r_embed,
                "sha256": sha,
            }
            print(f"[reuse] Loaded existing {tv_path.name} ({tv_path.stat().st_size/1024:.1f} KB)")
            continue
        cache_tr = data_dir / f"tv_{tok_tag}_tok_{dname}_tr.npy"
        cache_va = data_dir / f"tv_{tok_tag}_tok_{dname}_va.npy"
        if cache_tr.exists() and cache_va.exists():
            tr_ids = np.load(cache_tr)
            va_ids = np.load(cache_va)
        else:
            docs = [d + b"\n\n" for d in raw_bytes.split(b"\n\n") if len(d) > 60]
            random.Random(101).shuffle(docs)
            split = max(1, int(len(docs) * 0.94))
            tr_ids = tokenize_corpus_fast(docs[:split], tok)
            va_ids = tokenize_corpus_fast(docs[split:], tok)
            np.save(cache_tr, tr_ids)
            np.save(cache_va, va_ids)

        print(f"\n[tv] Fine-tuning '{dname}' specialist ({len(tr_ids)/1e6:.2f}M train toks, {args.steps} steps)...")
        ft_model = fine_tune_domain(
            base_sd,
            tr_ids,
            va_ids,
            name=dname,
            vocab_size=base_weights.vocab_size,
            d_model=base_weights.d_model,
            d_ff=base_weights.d_ff,
            n_layers=base_weights.n_layers,
            steps=args.steps,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            lr=args.lr,
            gpu_duty=args.gpu_duty,
            device=device,
        )

        tv = extract_task_vector_from_torch(
            base_model, ft_model, name=dname, r_layer=args.r_layer, r_embed=args.r_embed
        )
        tv_path = models_dir / f"tv_{dname}.hftv"
        sha = tv.save(tv_path)
        tvs[dname] = tv
        tv_manifest[dname] = {
            "file": f"models/tv_{dname}.hftv",
            "size_bytes": tv_path.stat().st_size,
            "r_layer": args.r_layer,
            "r_embed": args.r_embed,
            "sha256": sha,
        }
        print(f"  [export] Saved {tv_path.name} ({tv_path.stat().st_size/1024:.1f} KB, sha256={sha[:12]}...)")

    # Pin task vectors in models/MANIFEST.json
    manifest_path = models_dir / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["models"]["l4_task_vectors"] = {
        "status": "trained_verified",
        "presets": tv_manifest,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # 2. Pure-integer Weight-Space Arithmetic Benchmark (Single, Blended, Negation, +FastWeights!)
    t_m0 = time.perf_counter()
    w_prose = merge_task_vectors_int8(base_weights, [(256, tvs["prose"])])
    merge_ms = (time.perf_counter() - t_m0) * 1000.0
    w_code = merge_task_vectors_int8(base_weights, [(256, tvs["code"])])
    w_hf = merge_task_vectors_int8(base_weights, [(256, tvs["hf_winlink"])])
    w_json = merge_task_vectors_int8(base_weights, [(256, tvs["json_telem"])])
    # Weight-space arithmetic blends & negation!
    w_blend_wl_prose = merge_task_vectors_int8(base_weights, [(154, tvs["hf_winlink"]), (102, tvs["prose"])])
    w_blend_code_prose = merge_task_vectors_int8(base_weights, [(128, tvs["code"]), (128, tvs["prose"])])
    w_neg_json = merge_task_vectors_int8(base_weights, [(256, tvs["json_telem"]), (-77, tvs["prose"])])

    real_py = (ROOT / "src" / "hf_ai_modem" / "l3_link" / "interleaver.py").read_bytes()
    real_spec = (ROOT / "SPEC.md").read_bytes()[:3200]
    json_stream = b"\n".join(
        f'{{"ts":{1735420800+i*30},"call":"K6PGV","grid":"CM96","snr_db":{-2.5+0.4*i:.1f},"mcs":2,"vbat":{12.4-0.02*i:.2f},"temp_c":{38.2+0.3*i:.1f},"crc_ok":true}}'.encode()
        for i in range(18)
    )
    prose_txt = (
        b"The propagation of high-frequency radio waves across the ionosphere depends strongly on "
        b"solar flux, geomagnetic activity, and the time of day. During quiet mid-latitude evenings, "
        b"signals on forty meters bounce cleanly off the F2 layer with modest multipath delay spread "
        b"of half a millisecond to one millisecond. However, distant thunderstorm activity injects "
        b"impulsive non-Gaussian lightning static across the entire passband, while adjacent voice "
        b"and Morse stations create sharp narrowband interference peaks. Combining a low-PAPR "
        b"single-carrier waveform with an integer neural arithmetic coder allows portable five-watt "
        b"transceivers to pass long emails and source files in a single five-second transmission "
        b"without overheating the final amplifier or relying on proprietary hardware modems."
    )
    winlink_txt = (
        b"From: K6PGV@winlink.org\nTo: N6DIV@winlink.org\nSubject: Monterey Weather & Dive Report\n\n"
        b"Conditions at Breakwater Cove are calm this morning. Visibility 25 ft, water temp 54F, "
        b"light NW breeze 8 knots. Operating portable on 40m USB with Xiegu X6100 at 5 watts "
        b"internal battery and EFHW wire in the cypress trees. Signal reports S7 to S9 across CA.\n"
        b"Will check back on 7074 kHz at 1800 UTC. 73 de K6PGV\n"
    )
    chat_txt = b"CQ CQ DE K6PGV/P CM96 X6100 5W portable Monterey Bay, how copy?"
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

    bench_cases = [
        ("1-Sent Chat",    chat_txt,    "hf_winlink",   w_hf),
        ("Winlink Email",  winlink_txt, "hf_winlink",   w_hf),
        ("Winlink+Prose",  winlink_txt, "0.6hf+0.4pr",  w_blend_wl_prose),
        ("English Prose",  prose_txt,   "prose",        w_prose),
        ("Real Python",    real_py,     "code",         w_code),
        ("SPEC.md (tech)", real_spec,   "0.5cd+0.5pr",  w_blend_code_prose),
        ("JSON Stream",    json_stream, "json_telem",   w_json),
        ("JSON (neg-pr)",  json_stream, "js-0.3pr",     w_neg_json),
    ]

    print(f"\n{'='*112}")
    print(f"WEIGHT-SPACE ARITHMETIC BENCHMARK (Pure-Integer Merge: {merge_ms:.1f} ms, ZERO extra inference FLOPs!)")
    print(f"{'='*112}")
    print(
        f"{'Payload':<16} | {'Raw':>5} | {'Base(Stat)':>10} | {'+TV(Stat)':>14} | "
        f"{'Base(+FW)':>10} | {'+TV(+FW)':>14} | {'Recipe':<12} | {'Best Ratio':>10}"
    )
    print("-" * 112)

    for label, data, recipe, w_tv in bench_cases:
        b_st = len(EmbeddedL4Codec(base_weights, tok, use_fast_weights=False).encode_compact(data))
        tv_st = len(EmbeddedL4Codec(w_tv, tok, use_fast_weights=False).encode_compact(data))
        b_fw = len(EmbeddedL4Codec(base_weights, tok, use_fast_weights=True).encode_compact(data))
        c_tv_fw = EmbeddedL4Codec(w_tv, tok, use_fast_weights=True)
        pkt = c_tv_fw.encode_compact(data)
        assert c_tv_fw.decode_compact(pkt) == data
        tv_fw = len(pkt)
        best = min(tv_st, tv_fw)
        print(
            f"{label:<16} | {len(data):>4}B | {b_st:>9}B | {tv_st:>5}B({tv_st-b_st:+4d}B) | "
            f"{b_fw:>9}B | {tv_fw:>5}B({tv_fw-b_fw:+4d}B) | {recipe:<12} | {len(data)/best:>5.2f}x ({best*8/len(data):.2f})"
        )

    # 8-Turn Stateful QSO comparison
    q_raw = sum(len(t) for t in qso_turns)
    def _qso_len(ww, fw):
        tx = QSOContextSession(ww, tok, use_fast_weights=fw)
        rx = QSOContextSession(ww, tok, use_fast_weights=fw)
        tot = 0
        for t in qso_turns:
            wire = tx.encode_turn(t)
            assert rx.decode_turn(wire) == t
            tot += len(wire)
        return tot

    qb_st = _qso_len(base_weights, False)
    qt_st = _qso_len(w_hf, False)
    qb_fw = _qso_len(base_weights, True)
    qt_fw = _qso_len(w_hf, True)
    best_q = min(qt_st, qt_fw)
    print(
        f"{'8-Turn QSO':<16} | {q_raw:>4}B | {qb_st:>9}B | {qt_st:>5}B({qt_st-qb_st:+4d}B) | "
        f"{qb_fw:>9}B | {qt_fw:>5}B({qt_fw-qb_fw:+4d}B) | {'hf_winlink':<12} | {q_raw/best_q:>5.2f}x ({best_q*8/q_raw:.2f})"
    )
    print("=" * 112)


if __name__ == "__main__":
    main()
