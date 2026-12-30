"""High-level Embedded L4 (`0x01`) codec: compact <EOS> Deep-Floor mode + stateful QSO sessions."""

from __future__ import annotations

from hf_ai_modem.constants import CodecID
from hf_ai_modem.l4_codec.framing import decode_frame, encode_frame
from hf_ai_modem.l4_codec.range_coder import (
    IntegerArithmeticDecoder,
    IntegerArithmeticEncoder,
)
from hf_ai_modem.l4_codec.rwkv_int8 import HFRWKVInt8Model, HFRWKVWeightsInt8
from hf_ai_modem.l4_codec.tokenizer import ByteBPETokenizer, EOS_TOKEN_ID


class EmbeddedL4Codec:
    """Stateless + compact-EOS wrapper around `ByteBPETokenizer` + `HFRWKVInt8Model`."""

    def __init__(
        self,
        weights: HFRWKVWeightsInt8,
        tokenizer: ByteBPETokenizer,
        *,
        use_copy_cache: bool = True,
        use_fast_weights: bool = True,
        use_match_model: bool = True,
        hf_dict: bytes | None = None,
    ) -> None:
        if weights.vocab_size != tokenizer.vocab_size:
            raise ValueError(
                f"Vocab mismatch: model={weights.vocab_size} vs tokenizer={tokenizer.vocab_size}"
            )
        self.weights = weights
        self.tokenizer = tokenizer
        self.use_copy_cache = use_copy_cache
        self.use_fast_weights = use_fast_weights
        self.use_match_model = use_match_model
        self.hf_dict = hf_dict

    def _new_model(self) -> HFRWKVInt8Model:
        return HFRWKVInt8Model(
            self.weights,
            use_copy_cache=self.use_copy_cache,
            use_fast_weights=self.use_fast_weights,
            use_match_model=self.use_match_model,
        )

    def encode_raw_stream(self, data: bytes) -> bytes:
        """Encode bytes into an <EOS>-terminated arithmetic bitstream (zero length header)."""
        tokens = self.tokenizer.encode_chunked(data, add_eos=True)
        model = self._new_model()
        enc = IntegerArithmeticEncoder()
        for tok in tokens:
            enc.encode_symbol(tok, model.next_cdf())
            model.step(tok)
        return enc.finish()

    def decode_raw_stream(self, bitstream: bytes, *, max_tokens: int = 65536) -> bytes:
        """Decode an <EOS>-terminated arithmetic bitstream back to exact raw bytes."""
        model = self._new_model()
        dec = IntegerArithmeticDecoder(bitstream)
        tokens: list[int] = []
        for _ in range(max_tokens):
            tok = dec.decode_symbol(model.next_cdf())
            if tok == EOS_TOKEN_ID:
                break
            model.step(tok)
            tokens.append(tok)
        else:
            raise ValueError("Decoded stream exceeded max_tokens without <EOS>")
        return self.tokenizer.decode(tokens)

    def encode_compact(self, data: bytes) -> bytes:
        """ts_sms-style 1-byte-header short burst (ideal for 11-24 B Deep Floor frames).

        Wire format: `[1-byte CodecID][body]`. Automatically falls back to `0x00` RAW
        if arithmetic coding does not shrink `data`.
        """
        if not data:
            return bytes([int(CodecID.RAW)])
        ac = self.encode_raw_stream(data)
        if len(ac) < len(data):
            return bytes([int(CodecID.LM_EMBEDDED)]) + ac
        return bytes([int(CodecID.RAW)]) + data

    def decode_compact(self, packet: bytes) -> bytes:
        if not packet:
            raise ValueError("Empty compact packet")
        cid = CodecID(packet[0])
        body = packet[1:]
        if cid is CodecID.RAW:
            return body
        if cid is CodecID.LM_EMBEDDED:
            return self.decode_raw_stream(body)
        raise ValueError(f"Unsupported compact codec ID: {cid!r}")

    def encode_framed(self, data: bytes, *, session_seq: int = 0) -> bytes:
        """Full 6-byte L4 framed encode with automatic 0x01 / 0x03 / 0x02 / 0x00 selection."""
        return encode_frame(
            data,
            session_seq=session_seq,
            lm_encoder=lambda b: (CodecID.LM_EMBEDDED, self.encode_raw_stream(b)),
            hf_dict=self.hf_dict,
        )

    def decode_framed(self, frame: bytes) -> bytes:
        dec = decode_frame(
            frame,
            lm_decoder=lambda _cid, body, _n: self.decode_raw_stream(body),
            hf_dict=self.hf_dict,
        )
        return dec.payload


class QSOContextSession:
    """Stateful multi-turn QSO encoder/decoder keeping recurrent state + CopyCache warm.

    Both TX and RX maintain identical recurrent `h_t` and `CopyCache` state across
    CRC-verified ARQ turns, yielding major extra compression on back-and-forth HF chats.
    """

    def __init__(
        self,
        weights: HFRWKVWeightsInt8,
        tokenizer: ByteBPETokenizer,
        *,
        use_copy_cache: bool = True,
        use_fast_weights: bool = True,
        use_match_model: bool = True,
        system_preamble: bytes = b"",
    ) -> None:
        self.tokenizer = tokenizer
        self.model = HFRWKVInt8Model(
            weights,
            use_copy_cache=use_copy_cache,
            use_fast_weights=use_fast_weights,
            use_match_model=use_match_model,
        )
        self._preamble = system_preamble
        self.reset()

    def reset(self) -> None:
        seed = self.tokenizer.encode_chunked(self._preamble, add_eos=False) if self._preamble else []
        self.model.reset_context(seed_tokens=seed)

    def encode_turn(self, turn_bytes: bytes) -> bytes:
        """Encode one QSO turn using warm session state, then advance state with <EOS>."""
        tokens = self.tokenizer.encode_chunked(turn_bytes, add_eos=True)
        enc = IntegerArithmeticEncoder()
        for tok in tokens:
            enc.encode_symbol(tok, self.model.next_cdf())
            self.model.step(tok)
        return enc.finish()

    def decode_turn(self, bitstream: bytes, *, max_tokens: int = 16384) -> bytes:
        """Decode one QSO turn using warm session state, keeping state locked with TX."""
        dec = IntegerArithmeticDecoder(bitstream)
        tokens: list[int] = []
        for _ in range(max_tokens):
            tok = dec.decode_symbol(self.model.next_cdf())
            self.model.step(tok)
            if tok == EOS_TOKEN_ID:
                break
            tokens.append(tok)
        else:
            raise ValueError("QSO turn exceeded max_tokens without <EOS>")
        return self.tokenizer.decode(tokens)
