"""Strict bit-exact determinism tests for L4 integer arithmetic coder & framing."""

from __future__ import annotations

import hashlib
import numpy as np
import pytest

from hf_ai_modem.constants import CodecID
from hf_ai_modem.l4_codec.framing import decode_frame, encode_frame
from hf_ai_modem.l4_codec.llm_arith import Order0ByteBaseline, decode_tokens, encode_tokens
from hf_ai_modem.l4_codec.range_coder import (
    CDF_TOTAL,
    IntegerArithmeticDecoder,
    IntegerArithmeticEncoder,
    counts_to_cdf,
)


def _make_100_payloads() -> list[bytes]:
    rng = np.random.default_rng(20261228)
    payloads: list[bytes] = [
        b"",
        b"A",
        b"\x00" * 64,
        b"\xff" * 64,
        b"CQ CQ DE K1ABC K",
        b'{"call":"K1ABC","grid":"FN20","snr_2500":-18.5,"mcs":-1}',
        b"for i in range(96): y[i] = x[i] * conj(h[i]) / (abs(h[i])**2 + n[i])\n",
    ]
    # Diverse synthetic prose, code, JSON, and incompressible binary to reach 100 payloads
    for i in range(30):
        n = int(rng.integers(10, 300))
        words = [b"73", b"QTH", b"X6100", b"Monterey", b"5W", b"QSB", b"Winlink", b"COPY", b"ARQ"]
        msg = b" ".join(words[int(k)] for k in rng.integers(0, len(words), size=max(1, n // 5)))
        payloads.append(msg[:n])
    for i in range(30):
        n = int(rng.integers(1, 256))
        payloads.append(rng.bytes(n))
    while len(payloads) < 100:
        idx = len(payloads)
        payloads.append(f"frame={idx:03d};status=OK;vbat=12.{idx % 9}V\n".encode("ascii") * (1 + idx % 5))
    return payloads


def test_counts_to_cdf_invariants() -> None:
    for weights in ([0, 0, 0, 0], [1, 0, 100000, 0, 5], [1] * 256, [10**9, 1, 1]):
        cdf = counts_to_cdf(weights)
        assert cdf[0] == 0
        assert cdf[-1] == CDF_TOTAL
        assert all(cdf[i + 1] > cdf[i] for i in range(len(weights)))


def test_100_payloads_bit_exact_roundtrip_and_cross_run_hash() -> None:
    payloads = _make_100_payloads()
    assert len(payloads) == 100

    for seq, raw in enumerate(payloads):
        def _enc(data: bytes):
            m = Order0ByteBaseline()
            return m.codec_id, encode_tokens(data, m)

        def _dec(_cid: CodecID, body: bytes, raw_len: int) -> bytes:
            m = Order0ByteBaseline()
            return bytes(decode_tokens(body, raw_len, m))

        wire_a = encode_frame(raw, session_seq=seq, lm_encoder=_enc)
        wire_b = encode_frame(raw, session_seq=seq, lm_encoder=_enc)
        assert wire_a == wire_b
        assert hashlib.sha256(wire_a).digest() == hashlib.sha256(wire_b).digest()

        # Zero-expansion guard: wire length never exceeds raw + 6-byte L4 header
        assert len(wire_a) <= len(raw) + 6

        decoded = decode_frame(wire_a, lm_decoder=_dec)
        assert decoded.payload == raw
        assert decoded.header.session_seq == seq


def test_skewed_alphabet_near_entropy_bound() -> None:
    rng = np.random.default_rng(7)
    # 95% symbol 0, 5% symbol 1 -> H ~ 0.286 bits/symbol
    syms = (rng.random(2000) < 0.05).astype(int).tolist()
    cdf = counts_to_cdf([95, 5])

    enc = IntegerArithmeticEncoder()
    for s in syms:
        enc.encode_symbol(s, cdf)
    bitstream = enc.finish()

    # Theoretical entropy ~ 72 bytes; arithmetic coder should be within a few bytes
    assert len(bitstream) < 95

    dec = IntegerArithmeticDecoder(bitstream)
    recovered = [dec.decode_symbol(cdf) for _ in range(len(syms))]
    assert recovered == syms


def test_random_binary_falls_back_to_raw() -> None:
    rng = np.random.default_rng(99)
    raw = rng.bytes(512)

    def _enc(data: bytes):
        m = Order0ByteBaseline()
        return m.codec_id, encode_tokens(data, m)

    wire = encode_frame(raw, lm_encoder=_enc)
    dec = decode_frame(wire)
    assert dec.header.codec_id is CodecID.RAW
    assert dec.payload == raw
