"""Deterministic integer-only language-model arithmetic coder interface (Phase 1).

Per SPEC.md Section 5 (Hard Engineering Rule #1):
  Normative on-air CDF generation MUST use pure integer fixed-point math
  (int8 weights x int8/int16 activations -> int32 accumulators + LUT exp/softmax)
  so x86_64, ARM64, and X6100 ARMv7 Cortex-A7 produce bit-identical CDFs.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

from hf_ai_modem.constants import CodecID
from hf_ai_modem.l4_codec.range_coder import (
    IntegerArithmeticDecoder,
    IntegerArithmeticEncoder,
    counts_to_cdf,
)


class IntegerTokenModel(ABC):
    """Abstract contract for a cross-platform bit-exact integer token predictor."""

    codec_id: CodecID
    vocab_size: int

    @abstractmethod
    def reset_context(self, seed_tokens: Sequence[int] = ()) -> None:
        """Reset sliding QSO context (optionally conditioned on verified prior tokens)."""

    @abstractmethod
    def next_cdf(self) -> Sequence[int]:
        """Return strictly monotonic 24-bit integer CDF of length `vocab_size + 1`."""

    @abstractmethod
    def step(self, token_id: int) -> None:
        """Advance recurrent/KV state by one token using integer-only math."""


class Order0ByteBaseline(IntegerTokenModel):
    """Tiny adaptive integer byte model (used to verify end-to-end determinism before weights)."""

    codec_id = CodecID.LM_EMBEDDED
    vocab_size = 256

    def __init__(self) -> None:
        self._counts = [1] * 256

    def reset_context(self, seed_tokens: Sequence[int] = ()) -> None:
        self._counts = [1] * 256
        for t in seed_tokens:
            self.step(t)

    def next_cdf(self) -> list[int]:
        return counts_to_cdf(self._counts)

    def step(self, token_id: int) -> None:
        self._counts[token_id] += 16
        # Periodically halve to bound int32 and stay adaptive
        if sum(self._counts) > (1 << 20):
            self._counts = [max(1, c >> 1) for c in self._counts]


def encode_tokens(tokens: Sequence[int], model: IntegerTokenModel) -> bytes:
    """Losslessly arithmetic-encode token sequence with `model`."""
    enc = IntegerArithmeticEncoder()
    for tok in tokens:
        cdf = model.next_cdf()
        enc.encode_symbol(tok, cdf)
        model.step(tok)
    return enc.finish()


def decode_tokens(bitstream: bytes, num_tokens: int, model: IntegerTokenModel) -> list[int]:
    """Losslessly arithmetic-decode `num_tokens` symbols with `model`."""
    dec = IntegerArithmeticDecoder(bitstream)
    out: list[int] = []
    for _ in range(num_tokens):
        cdf = model.next_cdf()
        tok = dec.decode_symbol(cdf)
        model.step(tok)
        out.append(tok)
    return out
