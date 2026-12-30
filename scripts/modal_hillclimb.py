#!/usr/bin/env python3
"""Modal fan-out screen trainer for HF-RWKV L4 v2 hillclimb candidates (hf-ai-modem).

Remote volume `hf-ai-modem` (mounted at /data inside the GPU container):
  /l4v2/tokenizer_bpe4k.json   v2 balanced 4096-vocab Byte-BPE (sha 951fbbd4...)
  /l4v2/train_4096.npy         244.8M-token train array (train_balanced_v2_4096.npy)
  /l4v2/val_4096.npy           4.70M-token held-out val array (val_balanced_v2_4096.npy)
  /l4v2/zstd_hf_dict.bin
Per-candidate outputs (unique paths, safe for concurrent containers):
  /l4v2/candidates/<run_id>.hfrwkv   exported pure-INT8 blob
  /l4v2/candidates/<run_id>.json     result row (this is the ledger: one JSON per candidate)

Usage (from repo root, project venv with the modal client installed):
  ./.venv/Scripts/python.exe scripts/modal_hillclimb.py --steps 2500
  HILLCLIMB_GPU=L4 ./.venv/Scripts/python.exe scripts/modal_hillclimb.py --steps 2500
On a rented GPU duty/memory caps stay at 100% (the 0.55/0.60 caps exist for the shared
1080 Ti only; this runner has no pacing).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import modal

GPU = os.environ.get("HILLCLIMB_GPU", "A10")
VOLUME_NAME = "hf-ai-modem"
DATA = "/data/l4v2"
REPO = Path(__file__).resolve().parents[1]

DEFAULTS = dict(
    steps=2500,
    batch_size=48,
    seq_len=256,
    d_model=256,
    d_ff=512,
    n_layers=6,
    lr=1.2e-3,
    seed=2027,
    qat_frac=0.18,
)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.5.1", "numpy==2.6.0")
    .add_local_dir(str(REPO / "src"), remote_path="/root/hf-ai-modem/src")
)

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

app = modal.App("hf-l4-hillclimb")


def _run_id(cfg: dict) -> str:
    base = {k: cfg[k] for k in sorted(DEFAULTS)}
    h = hashlib.sha256(json.dumps(base, sort_keys=True).encode()).hexdigest()[:8]
    tag = str(cfg.get("tag") or "").strip()
    return f"{tag}-{h}" if tag else f"l4v2-{h}"


@app.function(gpu=GPU, timeout=5400, volumes={"/data": volume}, image=image, max_containers=10, retries=1)
def run_candidate(cfg: dict) -> dict:
    import math
    import sys
    import time

    import numpy as np
    import torch
    import torch.nn.functional as F

    sys.path.insert(0, "/root/hf-ai-modem/src")
    from hf_ai_modem.l4_codec.model_torch import HFRWKVTorch, export_torch_to_int8
    from hf_ai_modem.l4_codec.tokenizer import ByteBPETokenizer, EOS_TOKEN_ID

    c = dict(DEFAULTS)
    c.update(cfg)
    steps = int(c["steps"])
    B = int(c["batch_size"])
    T = int(c["seq_len"])
    rid = _run_id(c)

    tok = ByteBPETokenizer.load(f"{DATA}/tokenizer_bpe4k.json")
    train_ids = np.load(f"{DATA}/train_4096.npy", mmap_mode="r")
    val_ids = np.load(f"{DATA}/val_4096.npy")
    sample_ids = [int(t) for t in val_ids[:15000] if int(t) != EOS_TOKEN_ID]
    val_bpt = len(tok.decode(sample_ids)) / max(1, len(sample_ids))

    # Fixed eval batches: identical across all candidates so screen scores are comparable.
    eval_rng = np.random.default_rng(4242)
    n_va = len(val_ids)
    eval_starts = [eval_rng.integers(0, n_va - T - 2, size=B) for _ in range(30)]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(int(c["seed"]))
    model = HFRWKVTorch(
        vocab_size=tok.vocab_size,
        d_model=int(c["d_model"]),
        d_ff=int(c["d_ff"]),
        n_layers=int(c["n_layers"]),
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    opt = torch.optim.AdamW(model.parameters(), lr=float(c["lr"]), betas=(0.9, 0.95), weight_decay=0.02)
    rng = np.random.default_rng(int(c["seed"]))
    n_tr = len(train_ids)

    def _eval_bpb() -> float:
        model.eval()
        losses = []
        with torch.no_grad():
            for st in eval_starts:
                b = np.stack([val_ids[s : s + T + 1] for s in st]).astype(np.int64)
                xb = torch.from_numpy(b[:, :-1]).to(device)
                yb = torch.from_numpy(b[:, 1:]).to(device)
                losses.append(float(F.cross_entropy(model(xb).reshape(-1, tok.vocab_size), yb.reshape(-1)).item()))
        model.train()
        return (float(np.mean(losses)) / math.log(2.0)) / val_bpt

    t0 = time.time()
    warmup = min(400, steps // 15)
    qat_start = int(steps * (1.0 - float(c["qat_frac"])))
    best_bpb = 99.0
    best_step = 0
    best_sd = None
    loss_val = float("nan")

    model.train()
    for step in range(1, steps + 1):
        use_qat = step >= qat_start
        if step <= warmup:
            cur_lr = float(c["lr"]) * step / max(1, warmup)
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            cur_lr = float(c["lr"]) * (0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        st = rng.integers(0, n_tr - T - 2, size=B)
        b = np.stack([np.asarray(train_ids[s : s + T + 1], dtype=np.int64) for s in st])
        xb = torch.from_numpy(b[:, :-1]).to(device)
        yb = torch.from_numpy(b[:, 1:]).to(device)
        logits = model(xb, qat=use_qat)
        loss = F.cross_entropy(logits.reshape(-1, tok.vocab_size), yb.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 500 == 0 or step == steps:
            vb = _eval_bpb()
            el = time.time() - t0
            tps = (step * B * T) / max(el, 1e-3)
            loss_val = float(loss.item())
            print(
                f"[{rid} step {step:5d}/{steps}]{' [QAT]' if use_qat else ''} lr={cur_lr:.2e} "
                f"loss={loss_val:.3f} val_bpb={vb:.3f} ({8.0/vb:.2f}x) | {tps/1e3:.1f}k tok/s | {el/60:.1f}m",
                flush=True,
            )
            if vb < best_bpb:
                best_bpb = vb
                best_step = step
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_sd is not None:
        model.load_state_dict(best_sd)
    model.eval()

    # Export the pure-INT8 blob the radio actually runs (the gate, not FP32 alone).
    w = export_torch_to_int8(model)
    out_dir = Path(f"{DATA}/candidates")
    out_dir.mkdir(parents=True, exist_ok=True)
    blob_path = out_dir / f"{rid}.hfrwkv"
    sha = w.save(blob_path)
    el = time.time() - t0

    row = {
        "run_id": rid,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cfg": c,
        "n_params": n_params,
        "val_bpt": round(val_bpt, 4),
        "val_bpb": round(best_bpb, 4),
        "best_step": best_step,
        "final_loss": round(loss_val, 4),
        "wall_secs": round(el, 1),
        "tokens": steps * B * T,
        "tok_per_s": round((steps * B * T) / max(el, 1e-3)),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "hfrwkv_sha256": sha,
        "hfrwkv_bytes": blob_path.stat().st_size,
    }
    (out_dir / f"{rid}.json").write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    print(f"[{rid}] DONE val_bpb={row['val_bpb']} ({8.0/row['val_bpb']:.2f}x) in {row['wall_secs']}s -> {blob_path} ({row['hfrwkv_bytes']} B)", flush=True)
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description="Run one L4 v2 hillclimb screen on Modal.")
    ap.add_argument("--steps", type=int, default=DEFAULTS["steps"])
    ap.add_argument("--batch-size", type=int, default=DEFAULTS["batch_size"])
    ap.add_argument("--seq-len", type=int, default=DEFAULTS["seq_len"])
    ap.add_argument("--d-model", type=int, default=DEFAULTS["d_model"])
    ap.add_argument("--d-ff", type=int, default=DEFAULTS["d_ff"])
    ap.add_argument("--n-layers", type=int, default=DEFAULTS["n_layers"])
    ap.add_argument("--lr", type=float, default=DEFAULTS["lr"])
    ap.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    ap.add_argument("--qat-frac", type=float, default=DEFAULTS["qat_frac"])
    ap.add_argument("--tag", type=str, default="")
    a = ap.parse_args()

    cfg = dict(
        steps=a.steps,
        batch_size=a.batch_size,
        seq_len=a.seq_len,
        d_model=a.d_model,
        d_ff=a.d_ff,
        n_layers=a.n_layers,
        lr=a.lr,
        seed=a.seed,
        qat_frac=a.qat_frac,
        tag=a.tag,
    )
    print(f"[dispatch] GPU={GPU} cfg={cfg}", flush=True)
    with app.run():
        row = run_candidate.remote(cfg)
    print(json.dumps(row, indent=2))


if __name__ == "__main__":
    main()
