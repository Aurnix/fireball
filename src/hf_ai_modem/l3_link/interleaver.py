"""Phase 3/4 Time Diversity: Intra-subframe bit interleaver & 5-subframe burst block interleaver.

Breaks up 0.4-1.0 s Watterson Rayleigh fade nulls and correlated lightning bursts
so every LDPC codeblock samples independent Doppler coherence intervals across
the full 5.0-second burst while preserving per-subframe CRC-32 selective IR-HARQ.
"""

from __future__ import annotations

import math
import numpy as np


def _coprime_stride(n: int) -> int:
    """Pick a deterministic stride near sqrt(n) that is strictly coprime to `n`."""
    if n <= 2:
        return 1
    cand = max(2, int(round(math.sqrt(n))))
    while math.gcd(cand, n) != 1:
        cand += 1
    return cand


def interleave_bits(bits: np.ndarray) -> np.ndarray:
    """Deterministic bijection scattering adjacent coded bits across the full codeblock."""
    n = len(bits)
    if n <= 2:
        return bits.copy()
    stride = _coprime_stride(n)
    idx = (np.arange(n, dtype=np.int64) * stride) % n
    out = np.empty_like(bits)
    out[idx] = bits
    return out


def deinterleave_llrs(llrs: np.ndarray) -> np.ndarray:
    """Exact inverse of `interleave_bits` operating on soft LLRs."""
    n = len(llrs)
    if n <= 2:
        return llrs.copy()
    stride = _coprime_stride(n)
    idx = (np.arange(n, dtype=np.int64) * stride) % n
    return llrs[idx].copy()


def interleave_subframe_blocks(subframe_syms_list: list[np.ndarray], *, data_per_block: int = 84) -> np.ndarray:
    """Round-robin interleave `S` subframes' 50 ms blocks across a multi-second burst.

    Each subframe `s` contributes `B` blocks (e.g. 19 blocks = 0.95 s). In the
    interleaved burst of `S * B` blocks (e.g. 95 blocks = 4.75 s), block `k`
    belongs to subframe `k % S` at local block `k // S`, giving every codeblock
    full 4.75-second Doppler diversity!
    """
    n_sf = len(subframe_syms_list)
    if n_sf == 0:
        raise ValueError("Need at least 1 subframe")
    sym_len = len(subframe_syms_list[0])
    if sym_len % data_per_block != 0:
        raise ValueError("Subframe symbol count must be a multiple of data_per_block")
    b_per_sf = sym_len // data_per_block

    stacked = np.stack([s.reshape(b_per_sf, data_per_block) for s in subframe_syms_list], axis=0)
    # Shape (S, B, 84) -> transpose to (B, S, 84) -> flatten to (B * S * 84,)
    return np.ascontiguousarray(stacked.transpose(1, 0, 2)).reshape(-1)


def deinterleave_subframe_blocks(
    burst_syms: np.ndarray,
    *,
    num_subframes: int,
    data_per_block: int = 84,
) -> list[np.ndarray]:
    """Exact inverse of `interleave_subframe_blocks` (works on symbols or per-block arrays)."""
    total_blocks = len(burst_syms) // data_per_block
    if total_blocks % num_subframes != 0:
        raise ValueError("Total blocks must be divisible by num_subframes")
    b_per_sf = total_blocks // num_subframes
    grid = burst_syms[: total_blocks * data_per_block].reshape(b_per_sf, num_subframes, data_per_block)
    # Transpose back to (S, B, 84)
    unstacked = grid.transpose(1, 0, 2)
    return [np.ascontiguousarray(unstacked[s]).reshape(-1) for s in range(num_subframes)]
