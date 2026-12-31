"""Carry complete Network envelopes over bounded, acknowledged Fireball Direct packets."""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import blake2s
from math import isfinite
import struct
from time import monotonic
from typing import Iterator

from hf_ai_modem.arq import DaemonConfig, FireballDaemon
from hf_ai_modem.arq.packet import packet_capacity
from hf_ai_modem.io.rigctld import NullPTTController
from hf_ai_modem.l3_link.harq import recommend_mcs

from .wire import MAX_WIRE, callsign


_MAGIC = b"FF\x01"
_FRAGMENT = struct.Struct("!3s8sHHI")  # magic, whole-message fingerprint, index, count, total bytes
_MAX_PACKET = 5 * packet_capacity(10)
_WIDTHS = frozenset(5 * packet_capacity(mcs) - _FRAGMENT.size for mcs in range(3, 11))
_MAX_CHUNKS = (MAX_WIRE + min(_WIDTHS) - 1) // min(_WIDTHS)


def _fingerprint(data: bytes) -> bytes:
    return blake2s(data, digest_size=8).digest()


def _validate_data(data: bytes) -> None:
    if not isinstance(data, bytes) or len(data) > MAX_WIRE:
        raise ValueError(f"Expected up to {MAX_WIRE} bytes")


def fragments(data: bytes, mcs: int) -> Iterator[bytes]:
    """Leave single envelopes untouched and escape arbitrary bytes beginning with FF/1."""
    _validate_data(data)
    capacity = packet_capacity(mcs) * 5
    if data and len(data) <= capacity and not data.startswith(_MAGIC):
        yield data
        return
    width = capacity - _FRAGMENT.size
    count = max(1, (len(data) + width - 1) // width)
    ident = _fingerprint(data)
    for index in range(count):
        header = _FRAGMENT.pack(_MAGIC, ident, index, count, len(data))
        yield header + data[index * width : (index + 1) * width]


@dataclass
class _Partial:
    total: int
    count: int
    width: int
    touched: float
    parts: dict[int, bytes] = field(default_factory=dict)


class Reassembler:
    """Reassemble interleaved transfers. Discard incomplete state after five idle minutes."""

    def __init__(self):
        self._pending: dict[tuple[bytes, int], _Partial] = {}

    def feed(self, chunk: bytes) -> bytes | None:
        """Accept one Direct payload. Return bytes only once all pieces match."""
        now = monotonic()
        self._pending = {k: p for k, p in self._pending.items() if now - p.touched < 300}
        if not isinstance(chunk, bytes) or not 1 <= len(chunk) <= _MAX_PACKET:
            raise ValueError("Invalid Direct payload length")
        if not chunk.startswith(_MAGIC):
            return chunk
        if len(chunk) < _FRAGMENT.size:
            raise ValueError("Truncated fragment header")
        _, ident, index, count, total = _FRAGMENT.unpack_from(chunk)
        part = chunk[_FRAGMENT.size:]
        if not 0 <= index < count <= _MAX_CHUNKS or total > MAX_WIRE:
            raise ValueError("Invalid fragment index, count or length")
        if count == 1:
            if len(part) != total or _fingerprint(part) != ident:
                raise ValueError("Invalid escaped payload")
            return part

        # The final fragment can arrive first. Infer the sender's width and
        # verify every byte range before reserving space for a new transfer.
        width = len(part) if index < count - 1 else (total - len(part)) // (count - 1)
        last = total - (count - 1) * width
        if (width not in _WIDTHS
                or not 1 <= last <= width or (index == count - 1 and len(part) != last)):
            raise ValueError("Inconsistent fragment lengths")
        # A later send of the same envelope at a different MCS may use a
        # smaller packet width. Keep partial copies independent.
        key = (ident, width)
        pending = self._pending.get(key)
        if pending is None:
            reserved = sum(p.total for p in self._pending.values())
            if len(self._pending) >= 8 or reserved + total > 2 * MAX_WIRE:
                raise ValueError("Too many pending transfers")
            pending = self._pending[key] = _Partial(total, count, width, now)
        if (pending.total, pending.count, pending.width) != (total, count, width):
            raise ValueError("Conflicting transfer metadata")
        if index in pending.parts:
            if pending.parts[index] != part:
                raise ValueError("Conflicting duplicate fragment")
            return None
        pending.parts[index] = part
        pending.touched = now
        if len(pending.parts) < count:
            return None
        del self._pending[key]
        data = b"".join(pending.parts[i] for i in range(count))
        if len(data) != total or _fingerprint(data) != ident:
            raise ValueError("Reassembled payload checksum mismatch")
        return data


def send_wire(
    daemon: FireballDaemon, peer: str, data: bytes, *, mcs: int = 10, attempts: int = 3
) -> dict:
    """Send through an already-running Direct station. Require a receipt for each packet."""
    peer = callsign(peer)
    retry = daemon.cfg.packet_retry_mcs
    fragment_mcs = min(mcs, retry) if retry is not None else mcs
    chunks = packet_attempts = transport_bytes = combined = compact = 0
    seconds = tx_s = data_s = 0.0
    for chunk in fragments(data, fragment_mcs):
        if not daemon.send_packet(peer, chunk, mcs=mcs, attempts=attempts):
            raise RuntimeError(f"Direct packet {chunks + 1} was not acknowledged")
        m = daemon.metrics
        chunks += 1
        packet_attempts += m.packet_attempts
        transport_bytes += len(chunk)
        combined += m.packet_combined_attempts
        compact += int(m.packet_compact_acked)
        seconds += m.total_air_s
        tx_s += m.air_tx_s
        data_s += m.air_tx_data_s
    return {
        "seconds": seconds, "attempts": packet_attempts, "chunks": chunks, "mcs": mcs,
        "wire_bytes": len(data), "transport_bytes": transport_bytes,
        "combined_attempts": combined, "compact_acked": compact,
        "tx_s": tx_s, "data_s": data_s,
    }


def recv_wire(
    daemon: FireballDaemon, *, timeout_s: float = 10.0, reassembler: Reassembler | None = None
) -> bytes | None:
    """Receive one transfer. Reuse a Reassembler across timeouts and interleaved traffic."""
    if not isfinite(timeout_s) or timeout_s < 0:
        raise ValueError("Expected a nonnegative finite timeout")
    decoder = reassembler if reassembler is not None else Reassembler()
    deadline = monotonic() + timeout_s
    while True:
        chunk = daemon.recv_data(timeout_s=max(0.0, deadline - monotonic()))
        if chunk is None:
            return None
        result = decoder.feed(chunk)
        if result is not None or monotonic() >= deadline:
            return result


def loopback(
    data: bytes, sender: str, peer: str, *, snr_db: int = 20, turnaround_ms: int = 550, seed: int = 42
) -> tuple[bytes, dict]:
    """Exercise actual 48 kHz passband Direct TX/RX using in-memory audio and null PTT."""
    from hf_ai_modem.cli import make_passband_channel_hub

    _validate_data(data)
    sender, peer = callsign(sender), callsign(peer)
    if sender == peer:
        raise ValueError("Direct loopback requires distinct stations")
    if type(turnaround_ms) is not int or not 0 <= turnaround_ms <= 5000:
        raise ValueError("Turnaround must be between 0 and 5000 ms")
    if type(seed) is not int or seed < 0 or not isfinite(snr_db):
        raise ValueError("Expected a nonnegative seed and a finite SNR")
    mcs = max(3, recommend_mcs(snr_db, 3, margin_db=0, max_mcs=10))
    hub = make_passband_channel_hub(snr_db, seed=seed)
    cfg = dict(
        use_l4=False, packet_mode=True, variable_burst=True, combined_burst=True, compact_receipt=True,
        packet_token_start=seed & 0xFFFF, realtime_pacing=False,
        turnaround_s=turnaround_ms / 1000, ack_timeout_s=3.0,
    )
    with (
        FireballDaemon(hub.station_a, NullPTTController(), DaemonConfig(callsign=sender, **cfg)) as tx,
        FireballDaemon(hub.station_b, NullPTTController(), DaemonConfig(callsign=peer, **cfg)) as rx,
    ):
        stats = send_wire(tx, peer, data, mcs=mcs)
        received = recv_wire(rx)
        if received != data:
            raise RuntimeError("Direct loopback did not recover the exact transmitted bytes")
        # Include each actual return transmission, even if its receipt was lost.
        receipts = rx.metrics.tx_control_bursts
        turns = (stats["attempts"] + receipts) * cfg["turnaround_s"] / 2
        seconds = stats["tx_s"] + rx.metrics.air_tx_s + turns
        stats.update(
            verified=True, seconds=seconds, receipts=receipts, receipt_s=rx.metrics.air_tx_s,
            turnaround_s=turns, turnaround_ms=turnaround_ms, snr_db=snr_db, seed=seed,
            raw_bps=8 * len(data) / seconds,
        )
        return received, stats
