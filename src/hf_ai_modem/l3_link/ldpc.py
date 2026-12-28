"""5G NR BG2 rate-compatible LDPC, CRC-16/32, and OSD-1/2 hooks (Phase 3)."""

from __future__ import annotations

import zlib
import numpy as np


def crc32_ieee(data: bytes) -> int:
    """Standard IEEE 802.3 CRC-32 (used per SC-FDE subframe)."""
    return zlib.crc32(data) & 0xFFFFFFFF


def crc16_ccitt(data: bytes, init: int = 0xFFFF) -> int:
    """CRC-16/CCITT-FALSE (used on plaintext headers, ACKs, and Deep Floor frames)."""
    crc = init & 0xFFFF
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


class NRBG2LDPC:
    """5G NR Base Graph 2 quasi-cyclic LDPC codec (Phase 3 implementation target).

    Supports short-to-medium HF codeblocks (k = 104..3840 bits), native mother
    rate 1/5, and rate-matched Redundancy Versions RV0..RV3 for IR-HARQ.
    """

    def __init__(self, k_bits: int, rate: float) -> None:
        self.k_bits = k_bits
        self.rate = rate

    def encode(self, info_bits: np.ndarray, rv: int = 0) -> np.ndarray:
        raise NotImplementedError("5G NR BG2 encoder scheduled for Phase 3")

    def decode(
        self,
        llrs: np.ndarray,
        *,
        max_iter: int = 30,
        damping: float = 0.75,
        osd_order: int = 0,
    ) -> tuple[np.ndarray, bool]:
        raise NotImplementedError("5G NR BG2 damped min-sum + OSD-1/2 scheduled for Phase 3")
