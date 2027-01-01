"""On-air test framing. The decoder does not accept the seed or source bytes."""
from __future__ import annotations

import hashlib
import struct

import numpy as np

from . import FS, MODES, ofdm, scfde

# Mode ID is independent of presentation order. Counts and indexes are bounded
# by the 64 positions in an ACK. The selected PHY checks the entire frame CRC.
_IDS = {"ofdm256": 1, "ofdm64": 2, "sc256": 3, "sc64": 4}
_HEADER = struct.Struct("!2sBBBBB8s")
_ACK = struct.Struct("!2sBB8sQ")
MAX_FRAMES = 64
MAX_STREAM_WINDOW = 24
GUARD = FS // 20  # 50 ms budget per edge including filtering tails
WAV_GUARD = FS // 2


def codec(mode: str):
    if mode not in MODES:
        raise ValueError("Unknown HF waveform")
    return ofdm if mode in ofdm.MODES else scfde


def size(mode: str) -> int:
    return codec(mode).capacity(mode) - _HEADER.size


def tag(data: bytes) -> bytes:
    """Content identifier and end-of-transfer integrity check, not authentication."""
    return hashlib.blake2s(data, digest_size=8).digest()


def source(mode: str, frames: int, seed: int) -> bytes:
    if type(frames) is not int or not 1 <= frames <= MAX_FRAMES:
        raise ValueError("Use 1–64 frames")
    if type(seed) is not int or not 0 <= seed < 2**31:
        raise ValueError("Seed must be an integer from 0 to 2147483647")
    gen = np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed, spawn_key=(17,))))
    return gen.bytes(frames * size(mode))


def render(data: bytes, mode: str, indices: list[int], guard: int = GUARD) -> np.ndarray:
    n = size(mode)
    count, tail = divmod(len(data), n)
    if (tail or not 1 <= count <= MAX_FRAMES or not indices or len(indices) > count
            or len(set(indices)) != len(indices)):
        raise ValueError("Expected complete frames")
    transfer = tag(data)
    phy = codec(mode)
    out = []
    for slot, seq in enumerate(indices):
        if type(seq) is not int or not 0 <= seq < count:
            raise ValueError("Invalid sequence index")
        header = _HEADER.pack(b"F1", _IDS[mode], count, seq, slot, len(indices), transfer)
        out.append(phy.encode(header + data[seq*n:(seq+1)*n], mode))
    iq = np.pad(np.concatenate(out), guard)
    return ofdm.shape(iq) if phy is ofdm else iq


def unpack(payload: bytes | None, mode: str):
    if payload is None or len(payload) != codec(mode).capacity(mode):
        return None
    magic, code, total, index, slot, window, transfer = _HEADER.unpack_from(payload)
    if (magic != b"F1" or code != _IDS[mode] or not 0 <= index < total <= MAX_FRAMES
            or not 0 <= slot < window <= total):
        return None
    return transfer, total, index, slot, window, payload[_HEADER.size:]


class Receiver:
    """Group captures by transfer. Never splice different senders' recordings."""

    def __init__(self, mode: str, *, impulse_repair: bool = False):
        if type(impulse_repair) is not bool or (impulse_repair and mode != "ofdm256"):
            raise ValueError("Impulse repair requires ofdm256")
        self.phy = codec(mode)
        self.mode = mode
        self.impulse_repair = impulse_repair
        self.impulse_repaired_frames = 0
        self.groups: dict[tuple[bytes, int], dict[int, bytes]] = {}
        self.invalid: set[tuple[bytes, int]] = set()
        self.observations: list[dict] = []
        self.reply_after_sample: int | None = None
        self._active: set[tuple[bytes, int]] = set()
        self._ends: list[int] = []

    def repair_stats(self) -> dict:
        if not self.impulse_repair:
            return {}
        return dict(impulse_repair=True, impulse_repaired_frames=self.impulse_repaired_frames)

    def ingest(self, iq: np.ndarray, elapsed: float = 0.) -> tuple[bytes, int] | None:
        """Ingest a leg. Only an unambiguous, decodable transfer can prompt a reply."""
        options = {"impulse_repair": True} if self.impulse_repair else {}
        return self.accept(self.phy.scan(iq, self.mode, **options), elapsed)

    def accept(self, observations: list[dict], elapsed: float = 0., *,
               append: bool = False) -> tuple[bytes, int] | None:
        """Process detections from a whole recording or an incremental PCM stream."""
        active, ends = self._active, self._ends
        if not append:
            active.clear()
            ends.clear()
        self.reply_after_sample = None
        for d in observations:
            frame = unpack(d["payload"], self.mode)
            index = -1
            if frame:
                if d.get("impulse_repaired"):
                    self.impulse_repaired_frames += 1
                transfer, total, index, slot, window, piece = frame
                # Even if the tail is lost, any protected header identifies
                # the end of the window. Do not rely on the recording length.
                ends.append(d["start"] + (window - slot) * self.phy.samples(self.mode))
                key = (transfer, total)
                group = self.groups.setdefault(key, {})
                if group.setdefault(index, piece) != piece:
                    self.invalid.add(key)
                if len(group) == total and not self.verified(key):
                    self.invalid.add(key)
                active.add(key)
            self.observations.append(dict(
                index=index, start_s=float(elapsed + d["start"]/FS), ok=frame is not None,
                cfo_hz=d["cfo_hz"], evm_pct=d["evm_pct"],
            ))
        if len(active) == 1 and max(ends) - min(ends) < GUARD:
            key, = active
            if key not in self.invalid:
                self.reply_after_sample = int(max(ends) + GUARD)
                return key
        return None

    def verified(self, key: tuple[bytes, int]) -> bool:
        if key in self.invalid or key not in self.groups or len(self.groups[key]) != key[1]:
            return False
        return tag(b"".join(self.groups[key][i] for i in range(key[1]))) == key[0]

    def best(self) -> tuple[bytes, int]:
        return max((k for k in self.groups if k not in self.invalid),
                   key=lambda k: (len(self.groups[k]) == k[1], len(self.groups[k])),
                   default=(b"", 0))

    def reply(self, key: tuple[bytes, int], guard: int = GUARD) -> np.ndarray:
        if key not in self.groups or key in self.invalid:
            raise ValueError("No valid receipt for this recording")
        mask = sum(1 << i for i in self.groups[key])
        raw = _ACK.pack(b"A1", _IDS[self.mode], key[1], key[0], mask)
        return ofdm.shape(np.pad(ofdm.encode(raw, "ack"), guard))


def read_receipt(iq: np.ndarray, mode: str, transfer: bytes, count: int) -> set[int]:
    """Decode the actual reverse waveform and require a matching transfer."""
    received = set()
    for d in ofdm.scan(iq, "ack"):
        raw = d["payload"]
        if raw is None or len(raw) != _ACK.size:
            continue
        magic, code, total, ident, mask = _ACK.unpack(raw)
        if ((magic, code, total, ident) != (b"A1", _IDS[mode], count, transfer)
                or mask >> count):
            continue
        received.update(i for i in range(count) if mask & (1 << i))
    return received
