"""Terminated K=7 convolutional code with puncturing and batched soft Viterbi."""

from __future__ import annotations

import numpy as np


# Encoder produces two parity bits per input bit. False positions are deleted
# before transmission and restored as zero-reliability observations at RX.
_PATTERNS = {
    "1/2": (1, 1),
    "3/4": (1, 1, 1, 0, 0, 1),
    "5/6": (1, 1, 1, 0, 0, 1, 1, 0, 0, 1),
}
_PARITY = np.array([
    [(reg & generator).bit_count() & 1 for generator in (0o171, 0o133)]
    for reg in range(128)
], dtype=np.uint8)
_SIGNS = (1.0 - 2.0 * _PARITY[:64]).astype(np.float32).reshape(32, 2, 2)
_STRIP = 480


def _layout(n: int, rate: str) -> tuple[int, int, np.ndarray]:
    """Use strips of up to 480 input bits to bound traceback storage."""
    pattern = _PATTERNS[rate]
    period = len(pattern) // 2
    rows = (n + _STRIP - 1) // _STRIP
    periods = (n + rows * period - 1) // (rows * period)
    width = periods * period
    # The six zeros terminating each strip are always unpunctured.
    keep = np.array(pattern * periods + (1,) * 12, dtype=bool)
    return rows, width, keep


def coded_size(n: int, rate: str) -> int:
    rows, _, keep = _layout(n, rate)
    return rows * int(keep.sum())


def encode(bits: np.ndarray, rate: str) -> np.ndarray:
    rows, width, keep = _layout(len(bits), rate)
    groups = np.pad(bits, (0, rows * width - len(bits))).reshape(rows, width)
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(groups, ((0, 0), (6, 6))), 7, axis=1)
    indices = windows @ np.array([64, 32, 16, 8, 4, 2, 1], dtype=np.uint8)
    return _PARITY[indices].reshape(rows, -1)[:, keep].ravel()


def _viterbi(obs: np.ndarray) -> np.ndarray:
    """Two candidate predecessors per state, with complementary parity signs."""
    rows, steps, _ = obs.shape
    score = np.full((rows, 64), -np.inf, dtype=np.float32)
    score[:, 0] = 0
    decisions = np.empty((steps, rows, 64), dtype=bool)
    for t in range(steps):
        branch = (obs[:, t, 0, None, None] * _SIGNS[:, :, 0]
                  + obs[:, t, 1, None, None] * _SIGNS[:, :, 1])
        low = score[:, :32, None] + branch
        high = score[:, 32:, None] - branch
        decisions[t] = (high > low).reshape(rows, 64)
        score = np.maximum(high, low).reshape(rows, 64)

    state = np.zeros(rows, dtype=np.intp)
    index = np.arange(rows)
    output = np.empty((rows, steps), dtype=np.uint8)
    for t in range(steps - 1, -1, -1):
        output[:, t] = state & 1
        state = (state >> 1) + 32 * decisions[t, index, state]
    return output[:, :-6]


def decode(llrs: np.ndarray, n: int, rate: str) -> np.ndarray:
    """Recover n bits from signed observations where positive favors bit zero."""
    rows, width, keep = _layout(n, rate)
    soft = llrs.reshape(rows, int(keep.sum()))
    out = np.empty((rows, width), dtype=np.uint8)
    for start in range(0, rows, 128):
        group = soft[start : start + 128]
        obs = np.zeros((len(group), len(keep)), dtype=np.float32)
        obs[:, keep] = group
        out[start : start + len(group)] = _viterbi(obs.reshape(len(group), -1, 2))
    return out.ravel()[:n]
