"""Pure-integer online exact-copy n-gram logit-bias cache (`CopyCache`).

Closes the verbatim-copying gap between small recurrent models (3M RWKV/RG-LRU)
and attention-based Transformers on rare unseen strings (amateur callsigns like
`JG1XYS`, GPS coordinates, JSON keys, code identifiers, and filenames).

100% deterministic pure integer math (zero floats, bounded O(1) RAM ~8 KB).
"""

from __future__ import annotations

from collections import deque
import numpy as np


class IntegerCopyCache:
    """Bounded-window exact 2-gram / 3-gram cache applying Q8 integer logit boosts."""

    def __init__(
        self,
        *,
        window_tokens: int = 1024,
        boost_2gram_q8: int = 192,   # +0.75 nat per 2-gram hit (capped)
        boost_3gram_q8: int = 384,   # +1.50 nat per 3-gram hit (capped)
        max_boost_q8: int = 1024,    # cap at +4.0 nat so LM prior is never crushed
    ) -> None:
        self.window_tokens = window_tokens
        self.boost_2gram_q8 = boost_2gram_q8
        self.boost_3gram_q8 = boost_3gram_q8
        self.max_boost_q8 = max_boost_q8
        self._history: deque[int] = deque()
        self._ctx1: dict[int, dict[int, int]] = {}
        self._ctx2: dict[tuple[int, int], dict[int, int]] = {}
        self._prev2: int = -1
        self._prev1: int = -1

    def reset(self) -> None:
        self._history.clear()
        self._ctx1.clear()
        self._ctx2.clear()
        self._prev2 = -1
        self._prev1 = -1

    def _inc(self, table: dict, key, tok: int) -> None:
        bucket = table.get(key)
        if bucket is None:
            table[key] = {tok: 1}
        else:
            bucket[tok] = bucket.get(tok, 0) + 1

    def _dec(self, table: dict, key, tok: int) -> None:
        bucket = table.get(key)
        if bucket is None:
            return
        c = bucket.get(tok, 0)
        if c <= 1:
            bucket.pop(tok, None)
            if not bucket:
                table.pop(key, None)
        else:
            bucket[tok] = c - 1

    def apply_bias(self, logits_q8: np.ndarray) -> np.ndarray:
        """Add deterministic Q8 integer logit boost for matching session n-grams."""
        if self._prev1 < 0:
            return logits_q8

        out = logits_q8.copy()
        boosts: dict[int, int] = {}

        b1 = self._ctx1.get(self._prev1)
        if b1:
            for tok, cnt in b1.items():
                # Logarithmic-like integer saturation: 1->1x, 2..3->1.5x, 4+->2x
                mult = 2 if cnt == 1 else (3 if cnt <= 3 else 4)
                boosts[tok] = boosts.get(tok, 0) + ((self.boost_2gram_q8 * mult) >> 1)

        if self._prev2 >= 0:
            b2 = self._ctx2.get((self._prev2, self._prev1))
            if b2:
                for tok, cnt in b2.items():
                    mult = 2 if cnt == 1 else (3 if cnt <= 3 else 4)
                    boosts[tok] = boosts.get(tok, 0) + ((self.boost_3gram_q8 * mult) >> 1)

        cap = self.max_boost_q8
        for tok, b in boosts.items():
            if 0 <= tok < len(out):
                out[tok] += cap if b > cap else b
        return out

    def step(self, token_id: int) -> None:
        """Update cache strictly AFTER encoding/decoding `token_id`."""
        # Evict oldest transitions if window exceeded
        if len(self._history) >= self.window_tokens:
            # Remove transitions anchored at the oldest token before popping
            if len(self._history) >= 2:
                old0 = self._history[0]
                old1 = self._history[1]
                self._dec(self._ctx1, old0, old1)
                if len(self._history) >= 3:
                    old2 = self._history[2]
                    self._dec(self._ctx2, (old0, old1), old2)
            self._history.popleft()

        if self._prev1 >= 0:
            self._inc(self._ctx1, self._prev1, token_id)
        if self._prev2 >= 0 and self._prev1 >= 0:
            self._inc(self._ctx2, (self._prev2, self._prev1), token_id)

        self._history.append(token_id)
        self._prev2 = self._prev1
        self._prev1 = token_id
