"""Bit-exact 64-bit integer arithmetic coder with 24-bit integer CDFs.

Design invariants (for 1-to-1 C99 / ARMv7 portability):
  - State width: 32 bits (`low`, `high`, `code` in [0, 2^32 - 1]).
  - CDF precision: 24 bits (`CDF_TOTAL = 1 << 24 = 16,777,216`).
  - Intermediate product `span * cdf[s] <= 2^56 < 2^64` (overflow-free in uint64_t).
  - Minimum interval after renormalization: `QUARTER = 2^30 = 64 * CDF_TOTAL`,
    guaranteeing zero interval collapse for any symbol with `freq >= 1`.
  - Zero floating-point operations anywhere in encode, decode, or CDF normalization.
"""

from __future__ import annotations

from bisect import bisect_right
from typing import Sequence

STATE_BITS: int = 32
TOP: int = 1 << STATE_BITS
HALF: int = 1 << (STATE_BITS - 1)
QUARTER: int = 1 << (STATE_BITS - 2)
THREE_QUARTERS: int = 3 * QUARTER
STATE_MASK: int = TOP - 1

CDF_BITS: int = 24
CDF_TOTAL: int = 1 << CDF_BITS


def counts_to_cdf(weights: Sequence[int]) -> list[int]:
    """Normalize non-negative integer weights into a strictly monotonic 24-bit CDF.

    Every symbol is guaranteed a minimum frequency floor of 1 so arithmetic
    coding can never divide by zero or collapse an interval. Pure integer math.
    """
    n = len(weights)
    if n < 2:
        raise ValueError("Alphabet must have at least 2 symbols")
    if n > CDF_TOTAL:
        raise ValueError(f"Alphabet size {n} exceeds CDF_TOTAL {CDF_TOTAL}")

    # Guarantee minimum 1 per symbol; allocate remaining budget proportionally.
    budget = CDF_TOTAL - n
    clamped = [w if w > 0 else 0 for w in weights]
    total_w = sum(clamped)

    freqs = [1] * n
    if total_w > 0 and budget > 0:
        allocated = 0
        for i, w in enumerate(clamped):
            add = (w * budget) // total_w
            freqs[i] += add
            allocated += add
        rem = budget - allocated
        if rem > 0:
            # Deterministic remainder tie-break: give +1 to largest-weight symbols
            # (lowest index breaks ties).
            order = sorted(range(n), key=lambda idx: (-clamped[idx], idx))
            for idx in order[:rem]:
                freqs[idx] += 1
    elif budget > 0:
        base, rem = divmod(budget, n)
        for i in range(n):
            freqs[i] += base + (1 if i < rem else 0)

    cdf = [0] * (n + 1)
    acc = 0
    for i, f in enumerate(freqs):
        acc += f
        cdf[i + 1] = acc
    assert cdf[-1] == CDF_TOTAL
    return cdf


class _BitWriter:
    __slots__ = ("_buf", "_cur", "_nbits")

    def __init__(self) -> None:
        self._buf = bytearray()
        self._cur = 0
        self._nbits = 0

    def write_bit(self, bit: int) -> None:
        self._cur = (self._cur << 1) | (bit & 1)
        self._nbits += 1
        if self._nbits == 8:
            self._buf.append(self._cur)
            self._cur = 0
            self._nbits = 0

    def finish(self) -> bytes:
        if self._nbits:
            self._buf.append(self._cur << (8 - self._nbits))
            self._cur = 0
            self._nbits = 0
        return bytes(self._buf)


class _BitReader:
    __slots__ = ("_data", "_byte_pos", "_bit_pos")

    def __init__(self, data: bytes) -> None:
        self._data = data
        self._byte_pos = 0
        self._bit_pos = 0

    def read_bit(self) -> int:
        if self._byte_pos >= len(self._data):
            return 0
        bit = (self._data[self._byte_pos] >> (7 - self._bit_pos)) & 1
        self._bit_pos += 1
        if self._bit_pos == 8:
            self._bit_pos = 0
            self._byte_pos += 1
        return bit


class IntegerArithmeticEncoder:
    """Bit-exact E1/E2/E3 integer arithmetic encoder."""

    __slots__ = ("_low", "_high", "_pending", "_out", "_finished")

    def __init__(self) -> None:
        self._low = 0
        self._high = STATE_MASK
        self._pending = 0
        self._out = _BitWriter()
        self._finished = False

    def _emit_with_pending(self, bit: int) -> None:
        self._out.write_bit(bit)
        inv = bit ^ 1
        while self._pending > 0:
            self._out.write_bit(inv)
            self._pending -= 1

    def encode_symbol(self, symbol: int, cdf: Sequence[int]) -> None:
        if self._finished:
            raise RuntimeError("Encoder already finished")
        lo_c = cdf[symbol]
        hi_c = cdf[symbol + 1]
        if not (0 <= lo_c < hi_c <= CDF_TOTAL):
            raise ValueError(f"Invalid CDF interval [{lo_c}, {hi_c}) for symbol {symbol}")

        span = self._high - self._low + 1
        self._high = self._low + ((span * hi_c) >> CDF_BITS) - 1
        self._low = self._low + ((span * lo_c) >> CDF_BITS)

        while True:
            if self._high < HALF:
                self._emit_with_pending(0)
            elif self._low >= HALF:
                self._emit_with_pending(1)
                self._low -= HALF
                self._high -= HALF
            elif self._low >= QUARTER and self._high < THREE_QUARTERS:
                self._pending += 1
                self._low -= QUARTER
                self._high -= QUARTER
            else:
                break
            self._low = (self._low << 1) & STATE_MASK
            self._high = ((self._high << 1) | 1) & STATE_MASK

    def finish(self) -> bytes:
        if self._finished:
            raise RuntimeError("Encoder already finished")
        self._finished = True
        self._pending += 1
        if self._low < QUARTER:
            self._emit_with_pending(0)
        else:
            self._emit_with_pending(1)
        return self._out.finish()


class IntegerArithmeticDecoder:
    """Bit-exact E1/E2/E3 integer arithmetic decoder."""

    __slots__ = ("_low", "_high", "_code", "_inp")

    def __init__(self, data: bytes) -> None:
        self._low = 0
        self._high = STATE_MASK
        self._inp = _BitReader(data)
        code = 0
        for _ in range(STATE_BITS):
            code = (code << 1) | self._inp.read_bit()
        self._code = code

    def decode_symbol(self, cdf: Sequence[int]) -> int:
        span = self._high - self._low + 1
        # Exact inverse of `low + ((span * c) >> CDF_BITS)`
        scaled = (((self._code - self._low + 1) << CDF_BITS) - 1) // span
        # Find largest index s with cdf[s] <= scaled
        symbol = bisect_right(cdf, scaled) - 1
        if symbol < 0 or symbol >= len(cdf) - 1:
            raise ValueError(f"Decoded out-of-range symbol {symbol} (scaled={scaled})")

        lo_c = cdf[symbol]
        hi_c = cdf[symbol + 1]
        self._high = self._low + ((span * hi_c) >> CDF_BITS) - 1
        self._low = self._low + ((span * lo_c) >> CDF_BITS)

        while True:
            if self._high < HALF:
                pass
            elif self._low >= HALF:
                self._code -= HALF
                self._low -= HALF
                self._high -= HALF
            elif self._low >= QUARTER and self._high < THREE_QUARTERS:
                self._code -= QUARTER
                self._low -= QUARTER
                self._high -= QUARTER
            else:
                break
            self._low = (self._low << 1) & STATE_MASK
            self._high = ((self._high << 1) | 1) & STATE_MASK
            self._code = ((self._code << 1) | self._inp.read_bit()) & STATE_MASK

        return symbol
