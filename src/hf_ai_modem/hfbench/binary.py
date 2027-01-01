"""Explicit raw-file envelope for a single HF bench WAV transaction.

End-to-end integrity only. There is no encryption, sender authentication,
compression, filename, automatic delivery or interpretation of the contents.
"""
from __future__ import annotations

import hashlib
import struct

from . import frames as wire

_INFO = struct.Struct("!4sII16s")
_MAGIC = b"FBW1"


def capacity(mode: str) -> int:
    return wire.MAX_FRAMES * wire.size(mode) - _INFO.size


def _digest(payload: bytes) -> bytes:
    return hashlib.blake2s(payload, digest_size=16).digest()


def _info(payload: bytes) -> dict:
    return dict(file_bytes=len(payload), file_tag=_digest(payload).hex())


def prepare(mode: str, frames: int, seed: int, payload: bytes | None) -> tuple[bytes, dict]:
    if payload is None:
        return wire.source(mode, frames, seed), {}
    if type(seed) is not int or not 0 <= seed < 2**31:
        raise ValueError("Use a nonnegative 31-bit seed")
    if not isinstance(payload, bytes) or not 1 <= len(payload) <= capacity(mode):
        raise ValueError(f"Choose 1 to {capacity(mode)} raw bytes for {mode}")
    blob = _INFO.pack(_MAGIC, len(payload), seed, _digest(payload)) + payload
    return blob + bytes(-len(blob) % wire.size(mode)), _info(payload)


def extract(data: bytes, mode: str) -> tuple[bytes | None, dict]:
    """Return only a canonical file already reassembled from verified frames."""
    if not data.startswith(_MAGIC):
        return None, {}
    if len(data) < _INFO.size:
        raise ValueError("Incomplete binary header")
    _, size, seed, check = _INFO.unpack_from(data)
    end = _INFO.size + size
    if (not 1 <= size <= capacity(mode) or seed >= 2**31
            or len(data) % wire.size(mode) or not 0 <= len(data)-end < wire.size(mode)
            or any(data[end:])):
        raise ValueError("Invalid binary length, seed or padding")
    payload = data[_INFO.size:end]
    if _digest(payload) != check:
        raise ValueError("File digest failed")
    return payload, _info(payload)
