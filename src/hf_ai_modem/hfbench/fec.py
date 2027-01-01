"""Systematic repeat-accumulate code for the experimental audio OFDM link.

Each information bit meets three checks. The checks form a parity accumulator,
so both the encoding and the decoder's gather tables are linear in frame size.
The short ACK uses rate 1/2 and the bulk frames use 3/4.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import zlib

import numpy as np


@dataclass(frozen=True)
class Code:
    k: int
    checks: np.ndarray
    order: np.ndarray
    mask: np.ndarray

    @property
    def capacity(self) -> int:
        return self.k // 8 - 4

    def encode(self, payload: bytes) -> np.ndarray:
        if len(payload) != self.capacity:
            raise ValueError(f"Expected {self.capacity} bytes")
        data = payload + zlib.crc32(payload).to_bytes(4, "big")
        info = np.unpackbits(np.frombuffer(data, dtype=np.uint8))
        rhs = np.bitwise_xor.reduce(info[self.checks[:, :-2]], axis=1)
        parity = np.bitwise_xor.accumulate(rhs)
        return np.concatenate((info, parity))[self.order] ^ self.mask

    def _payload(self, hard: np.ndarray) -> bytes | None:
        raw = np.packbits(hard[:self.k]).tobytes()
        data = raw[:-4]
        return data if zlib.crc32(data) == int.from_bytes(raw[-4:], "big") else None

    def decode(self, llr: np.ndarray, iterations: int = 30) -> bytes | None:
        """Normalized min-sum. CRC also gates early exit on a clean channel."""
        return self.decode_soft(llr, iterations)[0]

    def decode_soft(self, llr: np.ndarray, iterations: int) -> tuple[bytes | None, np.ndarray | None]:
        """Expose tentative beliefs in transmitted order for channel refinement.

        A failed hard decision is never returned as a payload. Skip refinement
        on near-random syndromes, where added work rarely repairs the frame.
        """
        if llr.shape != self.order.shape or not np.all(np.isfinite(llr)) or iterations < 1:
            raise ValueError("Invalid soft observations")
        channel = np.empty(len(self.order) + 1, dtype=np.float32)
        channel[self.order] = np.clip(llr * (1.0 - 2.0 * self.mask), -36, 36)
        channel[-1] = 1e4  # Known zero previous parity of the first check.
        direct = self._payload(channel < 0)
        if direct is not None:
            return direct, None

        h = self.checks
        msg = channel[h]
        hard = channel < 0
        initial_errors = np.count_nonzero(np.bitwise_xor.reduce(hard[h], axis=1))
        if len(h) > 1000 and initial_errors > 0.44 * len(h):
            return None, None
        prev = np.zeros_like(msg)
        for _ in range(iterations):
            mag = np.abs(msg)
            neg = msg < 0
            signs = neg ^ np.bitwise_xor.reduce(neg, axis=1, keepdims=True)
            # For each edge, send the minimum excluding that edge.
            left = np.minimum.accumulate(mag, axis=1)
            right = np.minimum.accumulate(mag[:, ::-1], axis=1)[:, ::-1]
            mag[:, 0] = right[:, 1]
            mag[:, -1] = left[:, -2]
            mag[:, 1:-1] = np.minimum(left[:, :-2], right[:, 2:])
            # Damp short cycles and keep the accumulator's zero boundary fixed.
            nxt = .12*prev + np.where(signs, -mag, mag)*np.float32(.80*.88)
            belief = channel + np.bincount(h.ravel(), weights=nxt.ravel(),
                                           minlength=len(channel)).astype(np.float32)
            belief[-1] = 1e4
            hard = belief < 0
            decoded = self._payload(hard)
            if decoded is not None:
                return decoded, None
            if not np.bitwise_xor.reduce(hard[h], axis=1).any():
                break
            prev = nxt
            msg = belief[h] - nxt
        if initial_errors > .415 * len(h):
            return None, None
        return None, belief[self.order]*(1.0 - 2.0*self.mask)


@lru_cache(maxsize=4)
def build(n: int, *, ack: bool = False) -> Code:
    """Construct three rows of circulants followed by dual-diagonal parity."""
    groups = 3 if ack else 9
    if n % (groups + 3):
        raise ValueError("Incompatible code size")
    z = n // (groups + 3)
    if z < 32:
        raise ValueError("Code too short")
    rng = np.random.Generator(np.random.PCG64(0xF2700000 + n))
    k = z * groups
    shifts = np.zeros((3, groups), dtype=int)
    for row in (1, 2):
        for col in range(groups):
            used = set()
            for earlier in range(row):
                delta = shifts[row, :col] - shifts[earlier, :col]
                used.update((delta + shifts[earlier, col]) % z)
            for shift in rng.permutation(z):
                if shift not in used:
                    shifts[row, col] = shift
                    break
    indices = (np.arange(z)[None, :, None] + shifts[:, None, :]) % z
    info = (indices + z * np.arange(groups)).reshape(-1, groups)
    parity = np.arange(k, n)
    prev = np.r_[n, parity[:-1]]
    h = np.column_stack((info, prev, parity))
    return Code(k, h, rng.permutation(n), rng.integers(0, 2, n, dtype=np.uint8))
