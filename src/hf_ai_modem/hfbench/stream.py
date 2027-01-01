"""Long uncompressed transfers over consecutive HF bench ARQ windows.

The emitter and receiver exchange only sampled data and ACKs. Each piece has
a self-contained file identifier, length and offset so retries can be packed
in a fresh window. This is a test format, separate from Fireball Network.
"""
from __future__ import annotations

from collections.abc import Callable
import hashlib
import math
import struct
import time

import numpy as np

from . import AUDIO_FS, CENTER, FS, SCHEMA, frames as wire, link, live

MAX_BYTES = 1024*1024
_PIECE = struct.Struct("!2sII16s")


def _digest(data: bytes) -> bytes:
    return hashlib.blake2s(data, digest_size=16).digest()


def _pack(data: bytes, ident: bytes, capacity: int, index: int) -> bytes:
    start = index*capacity
    chunk = data[start:start+capacity]
    return _PIECE.pack(b"S1", len(data), start, ident) + chunk.ljust(capacity, b"\0")


class _File:
    """Reassemble decoded bytes without the source, seed or simulated clock."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.key = None
        self.pieces = {}

    def accept(self, raw: bytes) -> None:
        if len(raw) != self.capacity + _PIECE.size:
            raise ValueError("Wrong stream piece size")
        magic, size, offset, ident = _PIECE.unpack_from(raw)
        if (magic != b"S1" or not 0 <= offset < size <= MAX_BYTES or offset % self.capacity
                or (self.key is not None and self.key != (size, ident))):
            raise ValueError("Invalid or mismatched stream piece")
        self.key = size, ident
        data = raw[_PIECE.size:]
        if any(data[size-offset:]):
            raise ValueError("Nonzero stream padding")
        piece = data[:size-offset]
        if self.pieces.setdefault(offset, piece) != piece:
            raise ValueError("Conflicting file bytes")

    def result(self) -> bytes | None:
        if self.key is None:
            return None
        size, ident = self.key
        if len(self.pieces) != math.ceil(size/self.capacity):
            return None
        user = b"".join(self.pieces[i] for i in range(0, size, self.capacity))
        if len(user) != size or _digest(user) != ident:
            raise RuntimeError("End-of-stream digest failed")
        return user


def endurance(mode: str = "ofdm256", *, seed: int = 42, channel: str = "skywave",
              snr_db: float = 32, window: int = 12, turnaround_ms: int = 550, retries: int = 3,
              impulses_per_s: float = 0., kib: int = 1024, payload: bytes | None = None,
              realtime: bool = False, min_retry_s: float = 0., start_s: float = 0.,
              impulse_repair: bool = False, progress: Callable[[dict], None] | None = None) -> dict:
    """Send one file. Keep channel state over all windows and selective repairs."""
    if (type(window) is not int or not 1 <= window <= wire.MAX_STREAM_WINDOW or type(retries) is not int
            or not 0 <= retries <= 3 or type(seed) is not int or not 0 <= seed < 2**31):
        raise ValueError(f"Use a 31-bit seed, 1–{wire.MAX_STREAM_WINDOW} frame windows and 0–3 retries")
    if type(min_retry_s) not in (int, float) or not 0 <= min_retry_s <= 30:
        raise ValueError("Use 0–30 s minimum repair spacing")
    if type(start_s) not in (int, float) or not 0 <= start_s < 1e9:
        raise ValueError("Use a finite, nonnegative starting time")
    if payload is None:
        if type(kib) is not int or not 1 <= kib <= MAX_BYTES//1024:
            raise ValueError("Use 1–1024 KiB")
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed, spawn_key=(18,))))
        payload = rng.bytes(kib*1024)
    if not isinstance(payload, bytes) or not 1 <= len(payload) <= MAX_BYTES:
        raise ValueError("Test payload must be 1 byte to 1 MiB")

    start = time.perf_counter()
    clock = live.Clock(realtime=realtime)
    ident = _digest(payload)
    size = wire.size(mode)
    capacity = size - _PIECE.size
    frames = math.ceil(len(payload) / capacity)
    rx = _File(capacity)
    batch = (wire.MAX_FRAMES // window)*window
    gaps = list(range(frames))
    elapsed = 0.
    frame_s = wire.codec(mode).samples(mode)/FS
    sent_at = {}
    legs = []
    turns = attempts = confirmed = credited = 0

    def update(count: int, added: set[int], duration: float) -> None:
        # The sender has only a provisional bitmap at this point. Do not
        # report completion or a digest until the final bytewise check.
        nonlocal turns, attempts, confirmed, credited
        turns += 1
        attempts += count
        confirmed += len(added)
        credited += sum(min(capacity, len(payload) - seq[j]*capacity) for j in added)
        seconds = elapsed + duration
        progress(dict(
            schema="fireball.hfbench.progress.v1", pass_number=attempt+1, turns=turns, frames=frames,
            attempts=attempts, retry_frames=max(0, attempts-frames), confirmed_frames=confirmed,
            payload_bytes=len(payload), confirmed_bytes=credited, seconds=seconds,
            goodput_bps=8*credited/seconds,
        ))

    for attempt in range(retries + 1):
        if not gaps:
            break
        pending, gaps = gaps, []
        for i in range(0, len(pending), batch):
            seq = pending[i:i+batch]
            # Space the remaining repairs without consulting channel state.
            # Index times refer to our own transmitted first samples. Bound
            # the earliest start of every still missing piece in this pass.
            wait = 0.
            if i == 0 and attempt and min_retry_s:
                guard_s = wire.GUARD / FS
                deadline = max(sent_at[k]+min_retry_s-j*frame_s-guard_s
                               for j, k in enumerate(pending))
                wait = max(0., deadline-elapsed)
                clock.until(time.perf_counter()+wait)
                elapsed += wait
            data = b"".join(_pack(payload, ident, capacity, k) for k in seq)
            report, received = link.exchange(
                data, mode, seed, channel=channel, snr_db=snr_db, window=window,
                turnaround_ms=turnaround_ms, retries=0, impulses_per_s=impulses_per_s, start_s=start_s+elapsed,
                clock=clock, impulse_repair=impulse_repair, on_turn=update if progress is not None else None,
            )
            # The exchange returns only positions acknowledged at the sender.
            # Repack the remaining positions after all new data to get time
            # diversity without sending padding frames or an extra handshake.
            offset = elapsed
            for group in report["rounds"]:
                for slot, pos in enumerate(group["indices"]):
                    sent_at[seq[pos]] = offset + wire.GUARD / FS + slot*frame_s
                offset += group["seconds"]
            gaps.extend(k for pos, k in enumerate(seq) if pos not in received)
            for frame in received.values():
                rx.accept(frame)
            legs.append(dict(
                start_s=elapsed, pass_number=attempt+1, repair_wait_s=wait,
                **({"impulse_repaired_frames": report["impulse_repaired_frames"]} if impulse_repair else {}),
                **{k: report[k] for k in (
                    "tag", "frames", "confirmed_frames", "seconds", "data_s", "turn_s", "timeout_s",
                    "ack_s", "ack_ok", "ack_attempts", "cpu_s", "worst_reply_ms", "response_overrun_s",
                    "occupied_99_hz", "peak_dbfs", "clip_pct", "outside_db", "max_sync_error_ms",
                    "reply_occupied_99_hz", "reply_peak_dbfs", "reply_clip_pct", "reply_outside_db",
                    "late_replies", "expired_replies", "timeout_risks",
                )},
            ))
            elapsed += report["seconds"]

    result = rx.result()
    delivered = sum(map(len, rx.pieces.values()))
    if progress is not None and (credited != delivered or confirmed != len(rx.pieces)):
        raise RuntimeError("Progress and transfer disagree")
    if (result is None) != bool(gaps) or (result is not None and result != payload):
        raise RuntimeError("Confirmed stream and source disagree")
    wall = time.perf_counter()-start
    cpu = wall-clock.waited

    def total(key):
        return sum(leg[key] for leg in legs)

    return dict(
        schema=SCHEMA, operation="endurance", mode=mode, channel=channel, seed=seed, snr_db=snr_db,
        **(dict(impulse_repair=True, impulse_repaired_frames=total("impulse_repaired_frames"))
           if impulse_repair else {}),
        window=window, turnaround_ms=turnaround_ms, retries=retries, impulses_per_s=impulses_per_s,
        bandwidth_hz=2700, center_hz=CENTER, sample_rate_hz=AUDIO_FS, tag=ident.hex(),
        received_tag=_digest(result).hex() if result is not None else None,
        frame_bytes=capacity, piece_header_bytes=_PIECE.size, payload_bytes=len(payload),
        frames=frames, attempts=total("frames"), retry_frames=total("frames")-frames,
        confirmed_frames=len(rx.pieces), missing=gaps, confirmed_bytes=delivered,
        complete=result is not None, start_s=start_s, seconds=elapsed, cpu_s=cpu,
        realtime=realtime, wall_s=wall, wall_bps=8*delivered/wall if realtime else None,
        data_s=total("data_s"), turn_s=total("turn_s"), ack_s=total("ack_s"),
        min_retry_s=min_retry_s, repair_wait_s=total("repair_wait_s"),
        timeout_s=total("timeout_s"), ack_ok=total("ack_ok"), ack_attempts=total("ack_attempts"),
        goodput_bps=8*delivered/elapsed, serial_bps=8*delivered/(elapsed+cpu),
        completed_bps=8*delivered/elapsed if result is not None else 0.,
        reply_budget_ms=turnaround_ms/2, worst_reply_ms=max(r["worst_reply_ms"] for r in legs),
        response_overrun_s=total("response_overrun_s"),
        expired_replies=total("expired_replies"), timeout_risks=total("timeout_risks"),
        late_replies=total("late_replies"), adjusted_bps=8*delivered/(elapsed+total("response_overrun_s")),
        max_sync_error_ms=max(r["max_sync_error_ms"] for r in legs),
        max_occupied_99_hz=max(max(r["occupied_99_hz"], r["reply_occupied_99_hz"] or 0) for r in legs),
        max_clip_pct=max(max(r["clip_pct"], r["reply_clip_pct"] or 0) for r in legs), legs=legs,
    )
