"""Regime B: 100 Hz Narrowband Deep Floor (16-FSK, 0.0 dB PAPR, -12 to -27 dB SNR_2500).

Geometry (matches SPEC.md Section 3.2):
  - 16 continuous-phase orthogonal tones spaced at 6.25 Hz (100 Hz total BW)
  - 160 ms/symbol (exact 1536 samples/sym at 9.6 kHz baseband)
  - 90 symbols per 15.0 s slot (14.4 s RF + 0.6 s guard):
      * 12 sync symbols (three 4-symbol Costas-like blocks at start/middle/end)
      * 78 data symbols = 312 coded bits (4 Gray-coded bits/symbol)
  - Flat fading inside 100 Hz -> zero channel equalizer required.
"""

from __future__ import annotations

import numpy as np

from hf_ai_modem.constants import (
    BASEBAND_FS_HZ,
    DEEP_FSK_DATA_SYMS,
    DEEP_FSK_M,
    DEEP_FSK_SYM_DURATION_S,
    DEEP_FSK_TONE_SPACING_HZ,
    DEEP_FSK_TOTAL_SYMS,
)

# Three 4-symbol sync clusters (distinct indices inside 0..15) at positions 0..3, 43..46, 86..89
SYNC_PATTERN: tuple[int, ...] = (3, 11, 1, 14, 5, 13, 2, 10, 7, 15, 0, 12)
SYNC_INDICES: tuple[int, ...] = (0, 1, 2, 3, 43, 44, 45, 46, 86, 87, 88, 89)
DATA_INDICES: tuple[int, ...] = tuple(
    i for i in range(DEEP_FSK_TOTAL_SYMS) if i not in set(SYNC_INDICES)
)

# 4-bit Gray code mapping (tone index <-> 4-bit nibble)
_GRAY_ENCODE = np.array([i ^ (i >> 1) for i in range(DEEP_FSK_M)], dtype=np.int32)
_GRAY_DECODE = np.empty(DEEP_FSK_M, dtype=np.int32)
for _b in range(DEEP_FSK_M):
    _GRAY_DECODE[_GRAY_ENCODE[_b]] = _b


def bits_to_fsk_tones(coded_bits: np.ndarray) -> np.ndarray:
    """Pack 312 coded bits into 78 Gray-mapped 16-FSK tone indices."""
    expected = DEEP_FSK_DATA_SYMS * 4
    if len(coded_bits) != expected:
        raise ValueError(f"Expected {expected} coded bits, got {len(coded_bits)}")
    nibbles = coded_bits.reshape(DEEP_FSK_DATA_SYMS, 4).astype(np.int32)
    vals = (nibbles[:, 0] << 3) | (nibbles[:, 1] << 2) | (nibbles[:, 2] << 1) | nibbles[:, 3]
    return _GRAY_ENCODE[vals]


def deep_fsk_modulate(
    coded_bits: np.ndarray,
    *,
    fs_hz: int = BASEBAND_FS_HZ,
    center_offset_hz: float = 0.0,
) -> np.ndarray:
    """Generate continuous-phase constant-envelope 16-FSK baseband IQ (exact 0.0 dB PAPR)."""
    data_tones = bits_to_fsk_tones(coded_bits)
    frame_tones = np.empty(DEEP_FSK_TOTAL_SYMS, dtype=np.int32)
    for k, idx in enumerate(SYNC_INDICES):
        frame_tones[idx] = SYNC_PATTERN[k]
    for k, idx in enumerate(DATA_INDICES):
        frame_tones[idx] = data_tones[k]

    sps = int(round(fs_hz * DEEP_FSK_SYM_DURATION_S))
    n_total = DEEP_FSK_TOTAL_SYMS * sps
    # Center the 16 tones symmetrically around center_offset_hz
    tone_freqs = center_offset_hz + (frame_tones - (DEEP_FSK_M - 1) / 2.0) * DEEP_FSK_TONE_SPACING_HZ
    inst_freq = np.repeat(tone_freqs, sps)
    phase = np.cumsum(2.0 * np.pi * inst_freq / fs_hz)
    return np.exp(1j * phase).astype(np.complex64)


def deep_fsk_demod_soft(
    iq: np.ndarray,
    *,
    fs_hz: int = BASEBAND_FS_HZ,
    center_offset_hz: float = 0.0,
    noise_var: float = 1.0,
) -> np.ndarray:
    """Non-coherent matched-filter 16-FSK soft LLR extractor (312 bit LLRs, + => bit 0)."""
    sps = int(round(fs_hz * DEEP_FSK_SYM_DURATION_S))
    needed = DEEP_FSK_TOTAL_SYMS * sps
    if len(iq) < needed:
        raise ValueError(f"IQ length {len(iq)} < required {needed} samples")

    t = np.arange(sps, dtype=np.float64) / fs_hz
    freqs = center_offset_hz + (np.arange(DEEP_FSK_M) - (DEEP_FSK_M - 1) / 2.0) * DEEP_FSK_TONE_SPACING_HZ
    basis = np.exp(-1j * 2.0 * np.pi * np.outer(freqs, t)) / np.sqrt(sps)

    symbols = iq[:needed].reshape(DEEP_FSK_TOTAL_SYMS, sps)
    data_syms = symbols[list(DATA_INDICES)]  # (78, sps)
    # Matched-filter tone energy matrix: (78, 16)
    corr = data_syms @ basis.T
    energy = (np.abs(corr) ** 2).astype(np.float64)

    # Max-log LLR approximation per Gray bit (positive LLR favors bit 0)
    scale = 1.0 / max(noise_var, 1e-6)
    llrs = np.empty((DEEP_FSK_DATA_SYMS, 4), dtype=np.float32)
    for bit_pos in range(4):
        shift = 3 - bit_pos
        mask0 = ((_GRAY_DECODE >> shift) & 1) == 0
        mask1 = ~mask0
        llrs[:, bit_pos] = (np.max(energy[:, mask0], axis=1) - np.max(energy[:, mask1], axis=1)) * scale

    return llrs.reshape(-1)
