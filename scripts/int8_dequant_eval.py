#!/usr/bin/env python3
"""Dequantize an .hfrwkv INT8 blob into HFRWKVTorch (float weights) and eval bpb.

Usage: ./.venv/Scripts/python.exe scripts/int8_dequant_eval.py <model.hfrwkv> [n_tokens] [offset]

Purpose: separate weight-quantization error from integer-activation rounding error:
  - dequant-FP32 eval ~= the FP32 val_bpb the trainer reports (if weights are healthy)
  - compare against the pure-int8 eval from int8_bpb_eval.py on the same slice.
"""
from __future__ import annotations

import math
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "src")
from hf_ai_modem.l4_codec.model_torch import HFRWKVTorch
from hf_ai_modem.l4_codec.rwkv_int8 import HFRWKVWeightsInt8, Q15_MAX

BPT = 2.7153


def _deq(w: np.ndarray, s: np.ndarray) -> np.ndarray:
    return w.astype(np.float64) * (s.astype(np.float64) / 65536.0)[:, None]


def build_float_model(w8: HFRWKVWeightsInt8) -> HFRWKVTorch:
    m = HFRWKVTorch(vocab_size=w8.vocab_size, d_model=w8.d_model, d_ff=w8.d_ff, n_layers=w8.n_layers).eval()
    with torch.no_grad():
        m.embed.weight.copy_(torch.from_numpy(_deq(w8.embed_i8, w8.embed_scale_q16)).float())
        m.head_bias.copy_(torch.from_numpy(w8.head_bias_q12.astype(np.float64) / 4096.0).float())
        m.ln_out.weight.copy_(torch.from_numpy(w8.ln_out_gamma_q12.astype(np.float64) / 4096.0).float())
        for blk, ly in zip(m.layers, w8.layers):
            blk.ln1.weight.copy_(torch.from_numpy(ly.ln1_gamma_q12.astype(np.float64) / 4096.0).float())
            blk.ln2.weight.copy_(torch.from_numpy(ly.ln2_gamma_q12.astype(np.float64) / 4096.0).float())
            for attr, q15 in (("mu_time_logit", ly.mu_time_q15), ("mu_chan_logit", ly.mu_chan_q15)):
                p = np.clip(q15.astype(np.float64) / Q15_MAX, 1e-4, 1 - 1e-4)
                torch.from_numpy(np.log(p / (1 - p)).astype(np.float32))
                getattr(blk, attr).copy_(torch.from_numpy(np.log(p / (1 - p)).astype(np.float32)))
            pairs = [
                ("w_a", ly.w_a), ("w_i", ly.w_i), ("w_g", ly.w_g), ("w_v", ly.w_v), ("w_o", ly.w_o),
                ("w_rc", ly.w_rc), ("w_kc", ly.w_kc), ("w_vc", ly.w_vc),
            ]
            for name, ql in pairs:
                lin = getattr(blk, name)
                lin.weight.copy_(torch.from_numpy(_deq(ql.weight_i8, ql.scale_q16)).float())
                if ql.bias_q12 is not None and lin.bias is not None:
                    lin.bias.copy_(torch.from_numpy(ql.bias_q12.astype(np.float64) / 4096.0).float())
    return m


def eval_slice(m: HFRWKVTorch, toks: list[int], n: int) -> float:
    x = torch.tensor([toks[:n]], dtype=torch.long)
    y = torch.tensor([toks[1 : n + 1]], dtype=torch.long)
    with torch.no_grad():
        logits = m(x)
    ce = float(F.cross_entropy(logits.reshape(-1, m.vocab_size), y.reshape(-1)))
    return ce / math.log(2.0) / BPT


def eval_fixed_batches(m: HFRWKVTorch, val: np.ndarray, n_batches: int = 30, B: int = 8, T: int = 256) -> float:
    """Same batch construction as the hillclimb runner's fixed eval (seed 4242), B=8 for speed."""
    rng = np.random.default_rng(4242)
    n_va = len(val)
    starts = [rng.integers(0, n_va - T - 2, size=B) for _ in range(n_batches)]
    losses = []
    with torch.no_grad():
        for st in starts:
            b = np.stack([val[s : s + T + 1] for s in st]).astype(np.int64)
            xb = torch.from_numpy(b[:, :-1])
            yb = torch.from_numpy(b[:, 1:])
            losses.append(float(F.cross_entropy(m(xb).reshape(-1, m.vocab_size), yb.reshape(-1))))
    return float(np.mean(losses)) / math.log(2.0) / BPT


def main() -> None:
    path = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 512
    off = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    val = np.load("data/val_balanced_v2_4096.npy")
    toks = [int(t) for t in val[off : off + n + 1]]
    w = HFRWKVWeightsInt8.load(path)
    m = build_float_model(w)
    print(f"{path}: slice off={off} n={n}: dequant-FP32 bpb={eval_slice(m, toks, n):.4f}")
    if len(sys.argv) > 4 and sys.argv[4] == "batches":
        print(f"fixed-eval (30x8x256): {eval_fixed_batches(m, val):.4f}")


if __name__ == "__main__":
    main()
