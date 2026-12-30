#!/usr/bin/env python3
"""Quick pure-INT8 val performarce check: bits/byte via the integer CDF predictor.

Usage: ./.venv/Scripts/python.exe scripts/int8_bpb_eval.py <model.hfrwkv> [n_tokens]

Runs HFRWKVInt8Model (no copy-cache / fast-weights / match-model) over the first
n_tokens of the held-out val array and reports the average bits/byte using the exact
integer CDF probabilities the arithmetic coder would use.
"""
from __future__ import annotations

import math
import sys

import numpy as np

sys.path.insert(0, "src")
from hf_ai_modem.l4_codec.range_coder import CDF_TOTAL
from hf_ai_modem.l4_codec.rwkv_int8 import HFRWKVInt8Model, HFRWKVWeightsInt8


def main() -> None:
    path = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 512
    off = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    val = np.load("data/val_balanced_v2_4096.npy")
    toks = [int(t) for t in val[off : off + n + 1]]

    w = HFRWKVWeightsInt8.load(path)
    m = HFRWKVInt8Model(w, use_copy_cache=False, use_fast_weights=False, use_match_model=False)
    m.reset_context()

    bits = 0.0
    for i in range(n):
        cdf = m.next_cdf()
        t = toks[i]
        p = (cdf[t + 1] - cdf[t]) / float(CDF_TOTAL)
        bits += -math.log2(max(p, 1e-9))
        m.step(t)

    print(f"{path}: off={off} n={n} bits={bits:.1f} -> bpb={bits / (n * 2.7153):.4f} (bytes/tok 2.7153)")


if __name__ == "__main__":
    main()
