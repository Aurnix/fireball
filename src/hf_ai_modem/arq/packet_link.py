"""Bounded direct packet exchange. The daemon thread owns the radio and timers."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from secrets import randbits
from threading import Event, current_thread
from time import monotonic
from typing import TYPE_CHECKING

import numpy as np

from . import packet
from .frames import (
    COMPACT_RECEIPT_PROFILE, COMPACT_RECEIPT_SECONDS, decode_compact_receipt, encode_compact_receipt,
    FAST_CONTROL_BLOCKS, FAST_CONTROL_PROFILE, ControlFrame, ControlFrameType,
    decode_control_burst, encode_control_burst,
)
from hf_ai_modem.modem import scfde_profile_for_mcs

if TYPE_CHECKING:
    from .session import FireballDaemon
    from .detector import DetectedBurst


@dataclass
class _Flight:
    payload: bytes
    requests: tuple[ControlFrame, ...]
    combined_attempts: int
    # Only receipts for a waveform actually sent may confirm this delivery.
    receipts: dict[ControlFrame | tuple[int, int], int] = field(default_factory=dict)
    encoded: tuple[ControlFrame, bool] | None = None
    iq: np.ndarray | None = None
    deadline: float = 0.0
    done: Event = field(default_factory=Event)
    acked: bool = False
    error: Exception | None = None


class PacketLink:
    """One outstanding raw message per station. No connected ARQ state is shared."""

    def __init__(self, station: FireballDaemon):
        self.station = station
        first = station.cfg.packet_token_start
        if first is not None and (type(first) is not int or not 0 <= first <= 0xffff):
            raise ValueError("Packet start token must fit in 16 bits")
        self._token = randbits(16) if first is None else first
        self.flight: _Flight | None = None
        self.request: ControlFrame | None = None
        self._combined_rx = False
        self._expires = 0.0
        self._seen: dict[tuple[str, int], tuple[bytes, float]] = {}

    def cancel(self) -> None:
        # Caller holds the station lock.
        if self.flight is not None:
            self.flight.done.set()
            self.flight = None
        self.request = None
        self.station._detector.set_expected_data(None, None)
        self.station._detector.set_compact_receipts(False)

    def _requests(self, peer: str, size: int, mcs: int, attempts: int) -> tuple[ControlFrame, ...]:
        """Validate all rates before keying, but only encode a retry when needed."""
        cfg = self.station.cfg
        retry = cfg.packet_retry_mcs
        if retry is not None and (type(retry) is not int or not 3 <= retry < mcs or attempts < 2):
            raise ValueError("Choose a lower retry MCS of at least 3 and allow at least two attempts")

        def request(rate: int, shorten: bool) -> ControlFrame:
            capacity = packet.packet_capacity(rate)
            slots = (size + capacity - 1) // capacity
            if slots > 5:
                which = "retry " if rate != mcs else ""
                raise ValueError(f"Direct packet exceeds {capacity * 5} bytes at {which}MCS {rate}")
            blocks = packet.plan_blocks(rate, size) if shorten else None
            return packet.make_request(cfg.callsign, peer, self._token, rate, slots, blocks=blocks,
                                       compact_receipt=shorten and cfg.compact_receipt)

        first = request(mcs, cfg.variable_burst)
        if attempts == 1:
            return (first,)
        # Only the final retry forces full slots for older Direct receivers.
        rate = retry if retry is not None else mcs
        middle = request(rate, cfg.variable_burst) if retry and attempts > 2 else first
        return (first,) + (middle,) * (attempts - 2) + (request(rate, False),)

    def send(self, peer: str, payload: bytes, mcs: int, attempts: int) -> bool:
        from .session import SessionMetrics

        st = self.station
        peer = peer.strip().upper()
        if not peer or peer == st.cfg.callsign or not st.cfg.callsign:
            raise ValueError("A distinct source and destination are required")
        if not isinstance(payload, bytes) or not payload:
            raise ValueError("Direct packets need nonempty raw bytes")
        if type(mcs) is not int or not 3 <= mcs <= min(10, st._max_mcs):
            raise ValueError("Direct packets require a 2.4 kHz MCS from 3 to 10")
        if type(attempts) is not int or not 1 <= attempts <= 5:
            raise ValueError("Choose 1 to 5 attempts")
        if st.cfg.compact_receipt and not (st.cfg.variable_burst and st.cfg.combined_burst):
            raise ValueError("Compact receipts require variable and combined bursts")
        if not isfinite(st.cfg.turnaround_s) or not 0 <= st.cfg.turnaround_s <= 5:
            raise ValueError("Packet turnaround must be between 0 and 5 seconds")
        if not isfinite(st.cfg.ack_timeout_s) or not 0 < st.cfg.ack_timeout_s <= 30:
            raise ValueError("Packet receipt timeout must be positive and at most 30 s")
        with st._lock:
            if (not st._thread or not st._thread.is_alive() or st._stop_ev.is_set()
                    or current_thread() is st._thread):
                raise RuntimeError("Call send_packet from outside a running daemon")
            if self.flight or self.request:
                raise RuntimeError("Packet station busy")
            # A single attempt uses the requested mode. With retries, reserve
            # the last attempt for a full-length legacy Direct transmission.
            combined = max(1, attempts - 1) if st.cfg.combined_burst else 0
            tx = _Flight(payload, self._requests(peer, len(payload), mcs, attempts), combined)
            self._token = (self._token + 1) & 0xffff
            st.metrics = SessionMetrics(session_start_mono=monotonic(),
                                        tx_app_bytes=len(payload), tx_wire_bytes=len(payload))
            self.flight = tx
        while not tx.done.wait(0.2):
            with st._lock:
                if not st._thread or not st._thread.is_alive() or st._stop_ev.is_set():
                    if self.flight is tx:
                        self.cancel()
                    break
        if tx.error is not None:
            raise RuntimeError("Packet transmission failed") from tx.error
        return tx.acked

    def step(self) -> None:
        st = self.station
        now = monotonic()
        with st._lock:
            if self.request and now >= self._expires:
                self.cancel()
            tx = self.flight
            if tx is None or now < tx.deadline:
                return
            m = st.metrics
            if m.packet_attempts >= len(tx.requests):
                m.disconnected_mono = now
                self.cancel()
                st._emit("PACKET_TIMEOUT", attempts=m.packet_attempts)
                return
        try:
            # Re-encode only when necessary. The same token and bytes identify
            # a retry even when both the data rate and the slot count change.
            frame = tx.requests[m.packet_attempts]
            _, mcs, slots = packet.parse_request(frame)
            blocks = packet.request_blocks(frame)
            combined = m.packet_attempts < tx.combined_attempts
            if (frame, combined) != tx.encoded:
                encode = packet.encode_combined if combined else packet.encode_packet
                tx.iq = encode(frame, tx.payload)
                tx.encoded = (frame, combined)
            with st._lock:
                if self.flight is not tx:
                    return
                m.packet_attempts += 1
                m.mcs_history.append(mcs)
                m.packet_block_history.append(blocks)
            assert tx.iq is not None
            duration = st._transmit_iq(tx.iq, is_control=False)
        except Exception as exc:
            with st._lock:
                if self.flight is tx:
                    tx.error = exc
                    self.cancel()
            return
        with st._lock:
            if self.flight is not tx:
                return
            if not duration:
                self.cancel()
                return
            # Charge only the incremental header time. Combined requests
            # carry their own two blocks, without a separate fast control.
            if combined:
                m.packet_combined_attempts += 1
                m.air_tx_data_s -= packet.COMBINED_HEADER_SECONDS
            else:
                m.air_tx_data_s -= packet.HEADER_SECONDS
                m.tx_control_bursts += 1
                m.fast_controls += 1
            m.tx_subframes_sent += slots
            ack = packet.make_receipt(frame, tx.payload)
            if packet.wants_compact_receipt(frame):
                # The CRC covers the serialized request (including both calls,
                # receipt mode and geometry) and the exact delivered bytes.
                tx.receipts[(ack.seq, ack.receipt_crc)] = slots
                st._detector.set_compact_receipts(True)
            else:
                tx.receipts[ack] = slots
            tx.deadline = monotonic() + st.cfg.ack_timeout_s

    def receive(self, burst: DetectedBurst) -> None:
        if not burst.is_control:
            self._data(burst)
            return
        if burst.packet_header is not None:
            with self.station._lock:
                self._header(burst.packet_header, combined=True)
            return
        if burst.profile_name == COMPACT_RECEIPT_PROFILE.name:
            compact = decode_compact_receipt(burst.iq)
            if compact is not None:
                with self.station._lock:
                    self._receipt(compact)
            return
        if burst.profile_name != FAST_CONTROL_PROFILE.name:
            return
        frame, _ = decode_control_burst(burst.iq, fast=True)
        if frame is None:
            return
        with self.station._lock:
            if frame.frame_type is ControlFrameType.PACKET_ACK:
                self._receipt(frame)
            elif packet.is_packet_request(frame):
                self._header(frame)

    def _receipt(self, frame: ControlFrame | tuple[int, int]) -> None:
        from .session import _burst_seconds

        st = self.station
        tx = self.flight
        if tx is None or frame not in tx.receipts:
            return
        m = st.metrics
        m.packet_compact_acked = isinstance(frame, tuple)
        if m.packet_compact_acked:
            m.air_rx_s += COMPACT_RECEIPT_SECONDS
        else:
            m.air_rx_s += _burst_seconds(FAST_CONTROL_PROFILE, FAST_CONTROL_BLOCKS)
            m.fast_controls += 1
        if st.cfg.simulated_turnaround:
            m.air_turnaround_s += st.cfg.turnaround_s / 2
        m.rx_control_bursts += 1
        m.tx_subframes_acked = tx.receipts[frame]
        m.packet_acked = tx.acked = True
        m.disconnected_mono = monotonic()
        self.flight = None
        st._detector.set_compact_receipts(False)
        tx.done.set()
        st._emit("PACKET_ACK", peer=tx.requests[0].dst_call, attempts=m.packet_attempts,
                 compact=m.packet_compact_acked)

    def _header(self, frame: ControlFrame, *, combined: bool = False) -> None:
        from .session import _burst_seconds

        st = self.station
        if packet.wants_compact_receipt(frame) and not combined:
            return
        if (self.flight or frame.dst_call != st.cfg.callsign or not frame.src_call
                or frame.src_call == st.cfg.callsign or st._max_mcs < 10):
            return
        try:
            _, mcs, _ = packet.parse_request(frame)
            blocks = packet.request_blocks(frame)
        except ValueError:
            return
        prof = scfde_profile_for_mcs(mcs)
        duration = _burst_seconds(prof, blocks)
        self.request = frame
        self._combined_rx = combined
        self._expires = monotonic() + duration + 1.0
        # A combined capture already owns the preamble and the body samples.
        if combined:
            st._detector.set_expected_data(None, None)
        else:
            st._detector.set_expected_data(prof.name, blocks)
        m = st.metrics
        if combined:
            m.air_rx_s += packet.COMBINED_HEADER_SECONDS
        else:
            m.rx_control_bursts += 1
            m.fast_controls += 1
            m.air_rx_s += packet.HEADER_SECONDS
        if st.cfg.simulated_turnaround:
            m.air_turnaround_s += st.cfg.turnaround_s / 2

    def _data(self, burst: DetectedBurst) -> None:
        from .session import _burst_seconds

        st = self.station
        with st._lock:
            frame = self.request
            if frame is None or monotonic() > self._expires:
                return
            token, mcs, _ = packet.parse_request(frame)
            profile = scfde_profile_for_mcs(mcs)
            combined = burst.packet_header is not None
            if combined != self._combined_rx:
                return
            if combined:
                if burst.packet_header is not frame or burst.profile_name != packet.COMBINED_PROFILE.name:
                    return
            elif burst.profile_name != profile.name:
                return
            st._detector.set_expected_data(None, None)
            m = st.metrics
            m.rx_data_bursts += 1
            duration = _burst_seconds(profile, packet.request_blocks(frame))
            m.air_rx_s += duration
            m.air_rx_data_s += duration
        decode = packet.decode_combined_data if combined else packet.decode_packet_data
        data = decode(frame, burst.iq)
        with st._lock:
            if frame is not self.request or st._stop_ev.is_set():
                return
            self.request = None
            if not data:
                return
            ack = packet.make_receipt(frame, data)
            now = monotonic()
            key = (frame.src_call, token)
            self._seen = {k: v for k, v in self._seen.items() if v[1] > now}
            if key in self._seen:
                if self._seen[key][0] != data:
                    return
                m.packet_duplicates += 1
            else:
                # Never evict a still-valid entry to make room for a new one.
                if len(self._seen) >= 512:
                    return
                self._seen[key] = (data, now + 240.0)
                m.rx_wire_bytes += len(data)
                st._rx_decode_queue.put((data, False))
            # A retry with identical bytes gets a fresh receipt, no new delivery.
            if packet.wants_compact_receipt(frame):
                self._send_receipt(ack, compact=True)
            else:
                self._send_receipt(ack)

    def _send_receipt(self, ack: ControlFrame, *, compact: bool = False) -> None:
        st = self.station
        iq = encode_compact_receipt(ack) if compact else encode_control_burst(ack, fast=True)
        if st._transmit_iq(iq, is_control=True):
            if compact:
                st.metrics.packet_compact_receipts += 1
            else:
                st.metrics.fast_controls += 1
