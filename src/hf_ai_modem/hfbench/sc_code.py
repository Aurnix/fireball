"""Coding for the optional 2.7 kHz single-carrier bench waveform."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..l2_phy.sc_fde_tx import apsk_constellation
from ..l3_link.ldpc import NRBG2LDPC, crc32_ieee

# The 4 parity groups of the Fireball graph give a 5/7 mother rate here.
# Only the tail of those groups is punctured for the high-rate mode.
_BITS = {"sc256": 8, "sc64": 6}
_OCTETS = {"sc256": 1750, "sc64": 1200}
MODES = tuple(_BITS)
DATA_SYMBOLS = 2240


def capacity(mode: str) -> int:
    """Number of application bytes in one frame, excluding its CRC."""
    if mode not in MODES:
        raise ValueError(f"Choose a single-carrier mode in {MODES}.")
    return _OCTETS[mode] - 4


@dataclass(frozen=True)
class _Code:
    bits: int
    levels: np.ndarray
    zero: np.ndarray
    mapper: np.ndarray
    perm: np.ndarray
    mask: np.ndarray
    fec: NRBG2LDPC
    checks: np.ndarray
    domain: bytes


@lru_cache(maxsize=len(MODES))
def code(mode: str) -> _Code:
    size = capacity(mode)
    bits = _BITS[mode]
    fec = NRBG2LDPC((size + 4) * 8, bits * DATA_SYMBOLS)
    rng = np.random.default_rng(0x46423237 + bits)
    perm = rng.permutation(fec.n_tx)
    mask = rng.integers(0, 2, fec.n_tx, dtype=np.uint8)
    points = apsk_constellation(f"{2 ** bits}-QAM")
    side = 2 ** (bits // 2)
    side_indexes = np.arange(side)
    gray = side_indexes ^ (side_indexes >> 1)
    levels = points[gray * side].real
    zero = (gray[None, :] & (1 << np.arange(bits // 2 - 1, -1, -1))[:, None]) == 0
    # Four core checks only. Every extension check has an unreceived
    # degree-one parity variable and thus sends zero to every other bit.
    checks = fec.g["cn_edges"][:4 * fec.z].reshape(4, fec.z, -1).transpose(0, 2, 1)
    edge = np.append(fec.g["edge_v"], np.int32(14 * fec.z))
    assert fec.k_bits == fec.k_full and fec.n_tx <= 14 * fec.z
    return _Code(bits, levels, zero, points,
                 perm, mask, fec, edge[checks], b"FB27" + bytes([bits]))


def map_bytes(payload: bytes, c: _Code) -> np.ndarray:
    """CRC, Fireball RV0, interleaving, fixed bit whitening and Gray QAM."""
    raw = payload + crc32_ieee(c.domain + payload).to_bytes(4, "big")
    bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8))
    coded = c.fec.encode(bits)[c.perm] ^ c.mask
    indexes = np.packbits(coded.reshape(-1, c.bits), axis=1)[:, 0] >> (8 - c.bits)
    return c.mapper[indexes]


def _crc(llrs: np.ndarray, c: _Code) -> bytes | None:
    raw = np.packbits(llrs[:c.fec.k_bits] < 0).tobytes()
    data = raw[:-4]
    return data if crc32_ieee(c.domain + data) == int.from_bytes(raw[-4:], "big") else None


def unmap_llrs(points: np.ndarray, variance: np.ndarray, c: _Code) -> np.ndarray:
    """Exploit independent I/Q labeling for fast max-log demapping."""
    axes = np.stack((points.real, points.imag), axis=-1).astype(np.float32).reshape(-1, 1)
    dist = np.square(axes - c.levels)
    llr = np.empty((len(axes), c.bits // 2), np.float32)
    for i, zero in enumerate(c.zero):
        llr[:, i] = dist[:, ~zero].min(axis=1) - dist[:, zero].min(axis=1)
    llr = llr.reshape(*points.shape, c.bits) / np.maximum(variance[..., None], 1e-5)
    llr = np.clip(llr.reshape(-1), -36, 36).astype(np.float32)
    out = np.empty_like(llr)
    out[c.perm] = np.where(c.mask, -llr, llr)
    return out


def decode(llrs: np.ndarray, c: _Code, iterations: int = 24) -> tuple[bytes | None, int]:
    """Return data only when verified, and the number of LDPC iterations."""
    data, it, _ = decode_soft(llrs, c, iterations)
    return data, it


def decode_soft(llrs: np.ndarray, c: _Code, iterations: int
                ) -> tuple[bytes | None, int, np.ndarray | None]:
    """Damped normalized min-sum on the transmitted part of Fireball's code.

    Include all four core rows, with zero LLRs for punctured bits.
    A sentinel after the graph is the neutral +infinity for short rows.
    On CRC failure return only extrinsic check messages for re-equalization.
    """
    if llrs.shape != (c.fec.n_tx,) or not np.isfinite(llrs).all():
        raise ValueError("Expected one finite LLR per transmitted coded bit.")
    data = _crc(llrs, c)
    if data is not None:
        return data, 0, None
    prior = np.zeros(14 * c.fec.z + 1, np.float32)
    prior[:len(llrs)] = llrs
    app = prior.copy()
    edges = c.checks
    prev = np.zeros(edges.shape, np.float32)
    for i in range(iterations):
        app[-1] = 1e4
        x = app[edges] - prev
        sign = x < 0
        sign ^= np.logical_xor.reduce(sign, axis=1, keepdims=True)
        # Exclusive minimum via two scans avoids ambiguity on tied LLRs.
        x = np.abs(x)
        left = np.minimum.accumulate(x, axis=1)
        right = np.minimum.accumulate(x[:, ::-1], axis=1)[:, ::-1]
        x[:, 0] = right[:, 1]
        x[:, -1] = left[:, -2]
        x[:, 1:-1] = np.minimum(left[:, :-2], right[:, 2:])
        np.minimum(x, 40.0, out=x)
        prev = np.float32(0.78 * 0.8) * np.where(sign, -x, x) + np.float32(0.2) * prev
        app = prior + np.bincount(edges.ravel(), prev.ravel(), minlength=len(prior)).astype(np.float32)
        data = _crc(app, c)
        if data is not None:
            return data, i + 1, None
    return None, iterations, app[:len(llrs)] - llrs


def posterior(points, variance, extrinsic, c: _Code):
    """QAM means and variances given the observation and parity evidence."""
    axes = np.stack((points.real, points.imag), axis=-1).astype(np.float32).reshape(-1, 1)
    dist = np.square(axes - c.levels).reshape(*points.shape, 2, -1)
    logs = -dist / variance[..., None, None].astype(np.float32)
    # Reverse the LLR permutation and whitening. Bound check evidence so
    # an error in a deep spectral null does not lock all future passes.
    ext = np.where(c.mask, -extrinsic[c.perm], extrinsic[c.perm])
    ext = np.clip(ext.reshape(*points.shape, 2, -1), -10, 10)
    for i, zero in enumerate(c.zero):
        logs += ext[..., i, None] * zero
    w = np.exp(logs - logs.max(axis=-1, keepdims=True))
    w /= np.sum(w, axis=-1, keepdims=True)
    mean = w @ c.levels
    var = w @ (c.levels**2) - mean**2
    return mean[..., 0] + 1j * mean[..., 1], np.maximum(1e-7, var.sum(axis=-1))
