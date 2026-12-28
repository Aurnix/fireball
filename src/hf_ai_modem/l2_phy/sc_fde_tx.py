"""Regime A TX: Unique-Word SC-FDE, Chu CAZAC pilot, RRC shaper, APSK constellations & PAPR meter."""

from __future__ import annotations

import numpy as np

from hf_ai_modem.constants import (
    SCFDE_DATA_SYMS,
    SCFDE_RRC_ALPHA,
    SCFDE_UW_SYMS,
)


def chu_unique_word(length: int = SCFDE_UW_SYMS) -> np.ndarray:
    """Generate unit-amplitude Chu CAZAC Unique Word (exact 0 dB PAPR, flat DFT).

    For even length M: u[k] = exp(j * pi * k^2 / M).
    For odd length M:  u[k] = exp(j * pi * k * (k + 1) / M).
    """
    k = np.arange(length, dtype=np.float64)
    if length % 2 == 0:
        phase = np.pi * (k * k) / length
    else:
        phase = np.pi * k * (k + 1.0) / length
    return np.exp(1j * phase).astype(np.complex64)


def apsk_constellation(name: str) -> np.ndarray:
    """Return unit-average-energy complex constellation for PSK / DVB-S2-style APSK."""
    key = name.lower()
    if key in ("bpsk", "pi/2-bpsk"):
        pts = np.array([-1.0 + 0j, 1.0 + 0j], dtype=np.complex64)
    elif key in ("qpsk", "pi/4-qpsk"):
        ang = np.pi / 4.0 + np.arange(4) * (np.pi / 2.0)
        pts = np.exp(1j * ang).astype(np.complex64)
    elif key == "8psk":
        pts = np.exp(1j * np.arange(8) * (np.pi / 4.0)).astype(np.complex64)
    elif key == "16-apsk":
        # 4 + 12 ring (DVB-S2 style, gamma = 2.85) -> ~1.5 dB lower PAPR than 16QAM
        r1, r2 = 1.0, 2.85
        inner = r1 * np.exp(1j * (np.pi / 4.0 + np.arange(4) * (np.pi / 2.0)))
        outer = r2 * np.exp(1j * (np.pi / 12.0 + np.arange(12) * (np.pi / 6.0)))
        pts = np.concatenate([inner, outer]).astype(np.complex64)
    elif key == "32-apsk":
        # 4 + 12 + 16 ring (DVB-S2 style, gamma1 = 2.72, gamma2 = 4.87)
        inner = 1.0 * np.exp(1j * (np.pi / 4.0 + np.arange(4) * (np.pi / 2.0)))
        mid = 2.72 * np.exp(1j * (np.pi / 12.0 + np.arange(12) * (np.pi / 6.0)))
        outer = 4.87 * np.exp(1j * (np.arange(16) * (np.pi / 8.0)))
        pts = np.concatenate([inner, mid, outer]).astype(np.complex64)
    elif key == "64-apsk":
        # 4 + 12 + 20 + 28 ring
        r = (1.0, 2.5, 4.1, 5.9)
        rings = [
            r[0] * np.exp(1j * (np.pi / 4.0 + np.arange(4) * (2.0 * np.pi / 4))),
            r[1] * np.exp(1j * (np.pi / 12.0 + np.arange(12) * (2.0 * np.pi / 12))),
            r[2] * np.exp(1j * (np.pi / 20.0 + np.arange(20) * (2.0 * np.pi / 20))),
            r[3] * np.exp(1j * (np.arange(28) * (2.0 * np.pi / 28))),
        ]
        pts = np.concatenate(rings).astype(np.complex64)
    else:
        raise ValueError(f"Unknown constellation: {name!r}")

    avg_p = float(np.mean(np.abs(pts) ** 2))
    return (pts / np.sqrt(avg_p)).astype(np.complex64)


def rrc_taps(
    sps: int = 5,
    span_symbols: int = 12,
    alpha: float = SCFDE_RRC_ALPHA,
) -> np.ndarray:
    """Design unit-energy Root-Raised-Cosine pulse-shaping FIR taps."""
    n_taps = span_symbols * sps + 1
    t = (np.arange(n_taps, dtype=np.float64) - (n_taps - 1) / 2.0) / sps
    h = np.zeros_like(t)

    for i, ti in enumerate(t):
        if abs(ti) < 1e-12:
            h[i] = 1.0 - alpha + (4.0 * alpha / np.pi)
        elif alpha > 0 and abs(abs(4.0 * alpha * ti) - 1.0) < 1e-12:
            h[i] = (alpha / np.sqrt(2.0)) * (
                (1.0 + 2.0 / np.pi) * np.sin(np.pi / (4.0 * alpha))
                + (1.0 - 2.0 / np.pi) * np.cos(np.pi / (4.0 * alpha))
            )
        else:
            num = np.sin(np.pi * ti * (1.0 - alpha)) + 4.0 * alpha * ti * np.cos(
                np.pi * ti * (1.0 + alpha)
            )
            den = np.pi * ti * (1.0 - (4.0 * alpha * ti) ** 2)
            h[i] = num / den

    h /= np.sqrt(np.sum(h * h))
    return h.astype(np.float32)


def assemble_uw_scfde_blocks(
    data_symbols: np.ndarray,
    *,
    uw_len: int = SCFDE_UW_SYMS,
    data_per_block: int = SCFDE_DATA_SYMS,
    append_closing_uw: bool = True,
) -> np.ndarray:
    """Insert Chu Unique Word before every `data_per_block` payload symbols."""
    if data_symbols.ndim != 1 or len(data_symbols) % data_per_block != 0:
        raise ValueError(
            f"data_symbols length ({len(data_symbols)}) must be a multiple of {data_per_block}"
        )
    uw = chu_unique_word(uw_len)
    n_blocks = len(data_symbols) // data_per_block
    blocks = data_symbols.reshape(n_blocks, data_per_block)
    uw_col = np.broadcast_to(uw, (n_blocks, uw_len))
    stream = np.concatenate([uw_col, blocks], axis=1).reshape(-1)
    if append_closing_uw:
        stream = np.concatenate([stream, uw])
    return stream.astype(np.complex64, copy=False)


def pulse_shape(symbols: np.ndarray, sps: int = 5, alpha: float = SCFDE_RRC_ALPHA) -> np.ndarray:
    """Upsample complex symbols by `sps` and apply RRC pulse shaping."""
    taps = rrc_taps(sps=sps, alpha=alpha)
    up = np.zeros(len(symbols) * sps, dtype=np.complex64)
    up[::sps] = symbols
    return np.convolve(up, taps, mode="same").astype(np.complex64)


def measure_papr_db(iq: np.ndarray) -> float:
    """Compute Peak-to-Average Power Ratio (dB) of complex baseband IQ."""
    power = np.abs(iq) ** 2
    avg_p = float(np.mean(power))
    if avg_p <= 0.0:
        return 0.0
    return float(10.0 * np.log10(float(np.max(power)) / avg_p))
