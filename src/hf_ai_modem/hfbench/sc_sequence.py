"""Bidirectional sequence feedback for a deeply notched SC-FDE block.

When linear MMSE fails CRC, estimate a short-memory minimum-phase equivalent
channel in both time directions. Keep a bounded list of likely symbol paths
from one known UW edge to the other. Each solution constrains the next
equalization pass. The decoder still requires the full frame CRC.
"""

from __future__ import annotations

import numpy as np

# Keep the search cost independent of the received values.
_STATES = 8
_MEMORY = 12


def _whiten(power: np.ndarray, matched: np.ndarray, noise: float):
    """Minimum-phase factorization of the regularized channel power."""
    n = power.shape[1]
    cep = np.fft.ifft(np.log(power + noise))
    cep[:, 0] *= 0.5
    cep[:, n // 2] *= 0.5
    cep[:, n // 2 + 1:] = 0
    # Normalize the constant coefficient to unity for nearest-neighbor slicing.
    cep[:, 0] = 0
    b = np.exp(np.fft.fft(cep))
    y = np.fft.ifft(b * matched / (power + noise))
    return np.fft.ifft(b)[:, 1:_MEMORY + 1][:, ::-1], y


def _paths(power: np.ndarray, matched: np.ndarray, noise: float, word: np.ndarray,
           scale: float, span: int) -> np.ndarray:
    """Reduced-state sequence detector with four extensions per survivor."""
    taps, y = _whiten(power, matched, noise)
    n, size = y.shape
    edge = len(word) // 2
    length = size - 2 * edge
    # Each row is a separate block. Forward search tracks only the short
    # decision memory and stores compact predecessor indices for traceback.
    rows = np.arange(n)[:, None]
    costs = np.full((n, _STATES), np.inf)
    costs[:, 0] = 0
    history = np.broadcast_to(word[-_MEMORY:], (n, _STATES, _MEMORY)).copy()
    pred = np.empty((length, n, _STATES), np.int8)
    symbols = np.empty((length, n, _STATES), np.complex64)
    grid = np.array([0, 2, 2j, 2 + 2j])
    for i in range(length):
        u = y[:, edge + i, None] - np.einsum("bi,bki->bk", taps, history)
        # The scaled I and Q levels are odd integers. Test the two nearest
        # choices on each axis and include the cost of reaching this state.
        v = u * scale
        lo = np.clip(np.floor((v.real - 1) * 0.5) * 2 + 1, -span, span - 2)
        lq = np.clip(np.floor((v.imag - 1) * 0.5) * 2 + 1, -span, span - 2)
        choices = (lo + 1j * lq)[:, :, None] + grid
        distances = np.abs(choices - v[:, :, None]) ** 2
        scores = (distances + costs[:, :, None]).reshape(n, -1)
        best = np.argpartition(scores, _STATES - 1, axis=1)[:, :_STATES]
        costs = scores[rows, best]
        pred[i] = best // 4
        symbols[i] = choices.reshape(n, -1)[rows, best] / scale
        history[:, :, :-1] = history[rows, pred[i], 1:]
        history[:, :, -1] = symbols[i]

    # The right-hand unique word supplies a terminal constraint.
    for j in range(_MEMORY):
        u = y[:, edge + length + j, None] - np.einsum("bi,bki->bk", taps, history)
        costs += np.abs(u - word[j]) ** 2 * scale**2
        history[:, :, :-1] = history[:, :, 1:]
        history[:, :, -1] = word[j]

    best = np.argmin(costs, axis=1)
    result = np.empty_like(y)
    result[:, :edge] = word[edge:]
    result[:, -edge:] = word[:edge]
    for i in reversed(range(length)):
        result[:, edge + i] = symbols[i, rows[:, 0], best]
        best = pred[i, rows[:, 0], best]
    return result


def refine(power: np.ndarray, matched: np.ndarray, noise: float,
           word: np.ndarray, levels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Soft cancellation from bidirectional survivor agreement."""
    scale = 1 / float(levels[len(levels) // 2])
    span = len(levels) - 1
    front = _paths(power, matched, noise, word, scale, span)
    # A time reversal negates the bin index of the channel autocorrelation.
    rev = np.roll(power[:, ::-1], 1, axis=1)
    flipped = np.fft.fft(np.fft.ifft(matched)[:, ::-1])
    back = _paths(rev, flipped, noise, word[::-1], scale, span)[:, ::-1]

    # A large discrepancy means the paths cannot be trusted in this
    # particular block. Fall back toward the original linear solution.
    uncertainty = 0.0005 + np.mean(np.abs(front - back) ** 2, axis=1, keepdims=True) / 2
    prior = np.fft.fft((front + back) / 2)
    coeff = 1 / (power + noise / uncertainty)
    coeff /= (coeff * power).mean(axis=1, keepdims=True)
    err = np.fft.ifft(coeff * (matched - prior * power))
    pts = np.fft.ifft(prior) + err
    variance = np.maximum(np.mean(np.abs(err)**2, axis=1, keepdims=True), uncertainty)
    variance = np.maximum(variance, noise / np.maximum(1e-12, power.mean(axis=1, keepdims=True)))
    edge = len(word) // 2
    return pts[:, edge:-edge], variance
