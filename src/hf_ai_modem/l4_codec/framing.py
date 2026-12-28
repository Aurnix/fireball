"""L4 codec framing: Codec ID header, zero-expansion fallback, and QSO context tracking."""

from __future__ import annotations

from dataclasses import dataclass
import struct
from typing import Callable

from hf_ai_modem.constants import CodecID

try:
    import zstandard as _zstd  # type: ignore[import-not-found]
except ImportError:
    _zstd = None


# Compact 6-byte L4 header:
#   uint8  codec_id
#   uint8  flags (bit 0 = context_resync)
#   uint16 session_seq
#   uint16 raw_len (or extended via chunking for payloads > 65535 B)
_HDR_FMT = "!BBHH"
_HDR_SIZE = struct.calcsize(_HDR_FMT)

FLAG_CONTEXT_RESYNC = 0x01


@dataclass(frozen=True)
class FrameHeader:
    codec_id: CodecID
    flags: int
    session_seq: int
    raw_len: int


@dataclass(frozen=True)
class DecodedFrame:
    header: FrameHeader
    payload: bytes


def _compress_zstd(data: bytes, dict_bytes: bytes | None = None) -> bytes | None:
    if _zstd is None:
        return None
    if dict_bytes is not None:
        cdict = _zstd.ZstdCompressionDict(dict_bytes)
        cctx = _zstd.ZstdCompressor(level=12, dict_data=cdict)
    else:
        cctx = _zstd.ZstdCompressor(level=12)
    return cctx.compress(data)


def _decompress_zstd(data: bytes, dict_bytes: bytes | None = None) -> bytes:
    if _zstd is None:
        raise RuntimeError("zstandard package is required to decode CodecID.ZSTD frames")
    if dict_bytes is not None:
        ddict = _zstd.ZstdCompressionDict(dict_bytes)
        dctx = _zstd.ZstdDecompressor(dict_data=ddict)
    else:
        dctx = _zstd.ZstdDecompressor()
    return dctx.decompress(data)


def encode_frame(
    payload: bytes,
    *,
    session_seq: int = 0,
    resync_context: bool = False,
    lm_encoder: Callable[[bytes], tuple[CodecID, bytes]] | None = None,
    hf_dict: bytes | None = None,
) -> bytes:
    """Encode payload picking the smallest valid codec (guaranteed zero expansion over raw).

    Fallback order:
      1. Optional LM-AC (`0x01` embedded or `0x04` full) if supplied.
      2. `0x03` zstd + HF dictionary (if zstandard & hf_dict available).
      3. `0x02` zstd raw (if zstandard available).
      4. `0x00` raw uncompressed (always wins on random/already-compressed data).
    """
    if len(payload) > 0xFFFF:
        raise ValueError("Single L4 frame max length is 65535 bytes; chunk larger streams")

    best_codec = CodecID.RAW
    best_body = payload

    candidates: list[tuple[CodecID, bytes]] = []
    if lm_encoder is not None and len(payload) > 0:
        cid, cbody = lm_encoder(payload)
        candidates.append((cid, cbody))

    if hf_dict is not None:
        zd = _compress_zstd(payload, dict_bytes=hf_dict)
        if zd is not None:
            candidates.append((CodecID.ZSTD_HF_DICT, zd))

    zr = _compress_zstd(payload)
    if zr is not None:
        candidates.append((CodecID.ZSTD, zr))

    for cid, cbody in candidates:
        if len(cbody) < len(best_body):
            best_codec = cid
            best_body = cbody

    flags = FLAG_CONTEXT_RESYNC if resync_context else 0
    hdr = struct.pack(_HDR_FMT, int(best_codec), flags, session_seq & 0xFFFF, len(payload))
    return hdr + best_body


def decode_frame(
    frame: bytes,
    *,
    lm_decoder: Callable[[CodecID, bytes, int], bytes] | None = None,
    hf_dict: bytes | None = None,
) -> DecodedFrame:
    """Decode an L4 frame back into its exact original bytes."""
    if len(frame) < _HDR_SIZE:
        raise ValueError("Truncated L4 frame header")
    cid_raw, flags, session_seq, raw_len = struct.unpack(_HDR_FMT, frame[:_HDR_SIZE])
    cid = CodecID(cid_raw)
    body = frame[_HDR_SIZE:]
    header = FrameHeader(codec_id=cid, flags=flags, session_seq=session_seq, raw_len=raw_len)

    if cid is CodecID.RAW:
        out = body
    elif cid is CodecID.ZSTD:
        out = _decompress_zstd(body)
    elif cid is CodecID.ZSTD_HF_DICT:
        if hf_dict is None:
            raise ValueError("HF dictionary bytes required for CodecID.ZSTD_HF_DICT")
        out = _decompress_zstd(body, dict_bytes=hf_dict)
    elif cid in (CodecID.LM_EMBEDDED, CodecID.LM_FULL):
        if lm_decoder is None:
            raise ValueError(f"LM decoder required for {cid.name}")
        out = lm_decoder(cid, body, raw_len)
    else:
        raise NotImplementedError(f"Unsupported codec ID: {cid!r}")

    if len(out) != raw_len:
        raise ValueError(f"Decoded length {len(out)} != header raw_len {raw_len}")
    return DecodedFrame(header=header, payload=out)
