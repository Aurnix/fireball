"""Selective multi-subframe IR-HARQ, 2-byte CSI telemetry, and Deep Floor slot stacker."""

from __future__ import annotations

from dataclasses import dataclass
import struct
import numpy as np


@dataclass(frozen=True)
class CSITelemetry:
    """Compact 2-byte Channel State Information embedded inside every ACK/NACK."""

    snr_2500_db: float     # Quantized in 0.5 dB steps [-32.0 .. +31.5 dB] (7 bits + sign)
    doppler_hz: float      # Quantized [0.0 .. 3.75 Hz] in 0.25 Hz steps (4 bits)
    recommended_mcs: int   # Signed MCS ID [-2 .. +6] (4 bits)

    def pack(self) -> bytes:
        snr_q = int(round(max(-32.0, min(31.5, self.snr_2500_db)) * 2.0)) & 0xFF
        dop_q = int(round(max(0.0, min(3.75, self.doppler_hz)) * 4.0)) & 0x0F
        mcs_q = (self.recommended_mcs + 2) & 0x0F
        return struct.pack("!BB", snr_q, (dop_q << 4) | mcs_q)

    @classmethod
    def unpack(cls, raw: bytes) -> "CSITelemetry":
        if len(raw) != 2:
            raise ValueError("CSI telemetry must be exactly 2 bytes")
        snr_u, hi = struct.unpack("!BB", raw)
        snr_s = snr_u - 256 if snr_u >= 128 else snr_u
        dop_q = (hi >> 4) & 0x0F
        mcs_q = (hi & 0x0F) - 2
        return cls(
            snr_2500_db=snr_s * 0.5,
            doppler_hz=dop_q * 0.25,
            recommended_mcs=mcs_q,
        )


def recommend_mcs(
    snr_2500_db: float,
    current_mcs: int,
    *,
    margin_db: float = 1.5,
    max_mcs: int = 10,
) -> int:
    """Select next MCS (-2..11) with hysteresis around the SC-FDE <-> Deep Floor handoff."""
    # Hysteresis boundary between Regime A (SC-FDE) and Regime B (Deep 100 Hz)
    if current_mcs >= 0 and snr_2500_db < -10.0:
        return -1 if snr_2500_db >= -21.0 else -2
    if current_mcs < 0 and snr_2500_db < -8.0:
        return -1 if snr_2500_db >= -21.0 else -2

    eff = snr_2500_db - margin_db
    thresholds = (
        (26.5, 11),
        (20.0, 10),
        (17.5, 9),
        (15.0, 8),
        (11.5, 7),
        (8.5, 6),
        (5.5, 5),
        (3.0, 4),
        (0.0, 3),
        (-3.0, 2),
        (-6.0, 1),
        (-10.0, 0),
    )
    for thr, mcs in thresholds:
        if mcs <= max_mcs and eff >= thr:
            return mcs
    return -1 if snr_2500_db >= -21.0 else -2


class SelectiveIRHARQBuffer:
    """Soft-LLR combiner for multi-subframe SC-FDE bursts (5 subframes per 5 s burst)."""

    def __init__(self, num_subframes: int, llr_len: int) -> None:
        self.num_subframes = num_subframes
        self.llr_len = llr_len
        self.llr_sum = np.zeros((num_subframes, llr_len), dtype=np.float32)
        self.acked = [False] * num_subframes
        self.rv_count = [0] * num_subframes

    def combine(self, subframe_idx: int, new_llrs: np.ndarray) -> np.ndarray:
        """Accumulate incoming soft LLRs into subframe buffer (Rule #3: never discard)."""
        if new_llrs.shape != (self.llr_len,):
            raise ValueError(f"Expected shape ({self.llr_len},), got {new_llrs.shape}")
        self.llr_sum[subframe_idx] += new_llrs.astype(np.float32, copy=False)
        self.rv_count[subframe_idx] += 1
        return self.llr_sum[subframe_idx]

    def mark_acked(self, subframe_idx: int) -> None:
        self.acked[subframe_idx] = True

    def ack_bitmap(self) -> int:
        bits = 0
        for i, ok in enumerate(self.acked):
            if ok:
                bits |= 1 << i
        return bits

    def all_acked(self) -> bool:
        return all(self.acked)


class DeepSlotStacker:
    """Multi-slot soft-LLR / power stacker for Narrowband Deep Floor (MCS -2, 2-4 slots).

    Mirrors OpenX6X00 Turbo Deep FT8's time-aligned multi-slot combining:
    accumulates soft bit LLRs across consecutive 15 s slots and resets on
    clock-step or retune.
    """

    def __init__(self, coded_bits: int, max_slots: int = 4) -> None:
        self.coded_bits = coded_bits
        self.max_slots = max_slots
        self._ring: list[np.ndarray] = []

    def reset(self) -> None:
        self._ring.clear()

    def push(self, slot_llrs: np.ndarray) -> np.ndarray:
        if slot_llrs.shape != (self.coded_bits,):
            raise ValueError(f"Expected shape ({self.coded_bits},), got {slot_llrs.shape}")
        self._ring.append(slot_llrs.astype(np.float32, copy=True))
        if len(self._ring) > self.max_slots:
            self._ring.pop(0)
        return np.sum(self._ring, axis=0, dtype=np.float32)

    @property
    def depth(self) -> int:
        return len(self._ring)
