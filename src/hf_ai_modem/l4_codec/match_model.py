"""Pure-integer LZP match model with adaptive Bayesian mixture confidence.

Small recurrent LMs are strong on grammar and semantics but occasionally slow to
lock onto long verbatim token repeats (JSON record templates, repeated code
lines, Winlink headers, callsigns echoed across a QSO).  This module adds a
bounded-window LZP hash matcher (contexts of 4, 3 and 2 tokens, tried in that
order) whose single-token prediction is mixed into the LM probability
distribution.

The mixture weight is the Bayes-optimal point-mass posterior for a two-outcome
(hit / miss) expert given the LM probability ``p`` of the predicted token and
the online-estimated hit rate ``h`` of this match-length bucket:

    q* = max(0, (h - p) / (1 - p))

``h`` is tracked online as integer Q8 counts with a Beta(1, 2) prior, so the
matcher can never dominate on ambiguous contexts and automatically becomes
near-deterministic on long JSON/code repeats.  Both TX and RX observe the same
decoded token sequence, so the estimator is bit-exact and deterministic.

100% pure integer arithmetic (int32 tables, int64 weights, bit shifts): zero
floats, bounded O(window) RAM.
"""

from __future__ import annotations

import numpy as np

PROB_Q16: int = 1 << 16

# Hash table geometry (3 tables x 8192 x int32 = 96 KB total, cache friendly on ARMv7)
HASH_BITS: int = 13
HASH_MASK: int = (1 << HASH_BITS) - 1
_HASH_MUL: int = 2654435761
_HASH_MIX: int = 40503
_HASH_SEED: int = 17

MAX_MATCH_LEN: int = 12
# Prior Q8 pseudo-counts: 1 hit in 2 trials (h = 0.5)
PRIOR_HITS_Q8: int = 256
PRIOR_TOTAL_Q8: int = 512
# Conservative ceilings so a streak of lucky matches cannot over-commit
MAX_CONF_Q16: int = 60293        # ~0.92 for long matches (L >= 6)
MAX_CONF_SHORT_Q16: int = 52429  # ~0.80 for short matches (L < 6)


class IntegerLZPMatchModel:
    """Deterministic pure-integer LZP matcher + adaptive point-mass mixture."""

    def __init__(
        self,
        *,
        context_lengths: tuple[int, ...] = (4, 3, 2),
        window_tokens: int = 4096,
        table_bits: int = HASH_BITS,
    ) -> None:
        self.context_lengths = tuple(int(k) for k in context_lengths)
        self.window_tokens = int(window_tokens)
        self._mask = (1 << int(table_bits)) - 1
        self._tables = [
            np.full(1 << int(table_bits), -1, dtype=np.int32)
            for _ in self.context_lengths
        ]
        self._history: list[int] = []
        self._base: int = 0
        self._stats: dict[tuple[int, int], tuple[int, int]] = {}
        self.reset()

    def reset(self) -> None:
        self._history.clear()
        self._base = 0
        for t in self._tables:
            t.fill(-1)
        self._stats.clear()

    def _ctx_hash(self, start: int, k: int) -> int:
        h = _HASH_SEED
        hist = self._history
        for j in range(start, start + k):
            h = ((h * _HASH_MUL) ^ (hist[j] * _HASH_MIX)) & self._mask
        return h

    def predict(self) -> tuple[int, int, int]:
        """Pure lookup: return `(predicted_token, match_length, context_len)` or `(-1, 0, 0)`."""
        hist = self._history
        n = len(hist)
        base = self._base
        for k, table in zip(self.context_lengths, self._tables):
            if n < k:
                continue
            h = self._ctx_hash(n - k, k)
            pos_abs = int(table[h])
            pos = pos_abs - base
            if pos < k or pos >= n:
                continue
            # Verify the hashed context (guards against collisions and evicted entries)
            if hist[pos - k : pos] != hist[n - k : n]:
                continue
            length = k
            while (
                length < MAX_MATCH_LEN
                and pos - length - 1 >= 0
                and n - length - 1 >= 0
                and hist[pos - length - 1] == hist[n - length - 1]
            ):
                length += 1
            return hist[pos], length, k
        return -1, 0, 0

    def hit_rate_q16(self, context_len: int, match_len: int) -> int:
        """Online hit-rate estimate (Q16) for this (context, length) bucket."""
        bucket = (context_len, min(match_len, MAX_MATCH_LEN))
        hits_q8, total_q8 = self._stats.get(bucket, (PRIOR_HITS_Q8, PRIOR_TOTAL_Q8))
        return (hits_q8 << 16) // total_q8

    def apply_to_weights(
        self,
        weights: np.ndarray,
        pred: int,
        match_len: int,
        context_len: int,
    ) -> np.ndarray:
        """Mix a point mass at `pred` into integer LM weights (Bayes-optimal q*)."""
        total = int(weights.sum())
        if total <= 0 or pred < 0 or pred >= len(weights):
            return weights
        p_pred_q16 = (int(weights[pred]) << 16) // total
        h_q16 = self.hit_rate_q16(context_len, match_len)
        if h_q16 <= p_pred_q16:
            # Matcher is no more confident than the LM already is: do nothing.
            return weights
        q_q16 = ((h_q16 - p_pred_q16) << 16) // (PROB_Q16 - p_pred_q16)
        cap = MAX_CONF_SHORT_Q16 if match_len < 6 else MAX_CONF_Q16
        if q_q16 > cap:
            q_q16 = cap
        if q_q16 <= 0:
            return weights
        out = (weights * (PROB_Q16 - q_q16)) >> 16
        out[pred] += (q_q16 * total) >> 16
        return out

    def observe(self, token_id: int) -> None:
        """Update hit-rate statistics and LZP tables AFTER `token_id` is coded."""
        pred, match_len, context_len = self.predict()
        if pred >= 0:
            bucket = (context_len, min(match_len, MAX_MATCH_LEN))
            hits_q8, total_q8 = self._stats.get(bucket, (PRIOR_HITS_Q8, PRIOR_TOTAL_Q8))
            hit = 1 if pred == token_id else 0
            self._stats[bucket] = (hits_q8 + 256 * hit, total_q8 + 256)

        hist = self._history
        n = len(hist)
        pos_abs = self._base + n
        for k, table in zip(self.context_lengths, self._tables):
            if n >= k:
                h = self._ctx_hash(n - k, k)
                table[h] = pos_abs  # token at abs index pos_abs follows this context
        hist.append(int(token_id))

        # Bound history RAM by evicting the oldest half when the window doubles;
        # stale table entries simply fail the `pos < k` / context checks.
        if len(hist) >= 2 * self.window_tokens:
            drop = len(hist) - self.window_tokens
            del hist[:drop]
            self._base += drop
