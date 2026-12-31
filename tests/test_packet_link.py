"""Real half-duplex audio loopbacks for the one-turn packet protocol."""

from contextlib import contextmanager
from dataclasses import replace
from threading import Event, Thread

import numpy as np
import pytest

from hf_ai_modem.arq import ARQState, DaemonConfig, FireballDaemon
from hf_ai_modem.arq.packet import HEADER_SECONDS, packet_capacity
from hf_ai_modem.cli import make_passband_channel_hub
from hf_ai_modem.io.rigctld import NullPTTController


@contextmanager
def pair(*, snr=20, seed=42, packet_rx=True, timeout=1.5, **channel):
    hub = make_passband_channel_hub(snr, seed=seed, **channel)
    transmissions = []

    def station(port, call, enabled):
        cfg = DaemonConfig(callsign=call, packet_mode=enabled, packet_token_start=65535,
                           ack_timeout_s=timeout, use_l4=False, realtime_pacing=False,
                           read_chunk_ms=100)
        def observe(event, fields):
            if event == "PTT" and fields["state"] == "ON":
                transmissions.append((call, fields["control"]))
        return FireballDaemon(port, NullPTTController(), cfg, on_event=observe)

    with station(hub.station_a, "K6PGV", True) as tx, station(hub.station_b, "N6DIV", packet_rx) as rx:
        yield tx, rx, transmissions


@pytest.mark.parametrize("snr,mcs,size,slots", [(10, 6, 938, 3), (20, 9, 938, 2),
                                              (20, 10, 987, 1), (20, 10, 4935, 5)])
def test_minimum_window_and_one_turn(snr, mcs, size, slots):
    data = np.random.default_rng(42).bytes(size)
    with pair(snr=snr, timeout=4) as (tx, rx, events):
        assert tx.send_packet("n6div", data, mcs=mcs)
        assert rx.recv_data() == data
        assert events == [("K6PGV", False), ("N6DIV", True)]
        assert tx.state == rx.state == ARQState.IDLE
        m = tx.metrics
        assert m.packet_acked and not m.disconnect_acked
        assert m.packet_attempts == 1 and m.tx_subframes_acked == slots
        assert m.air_turnaround_s == pytest.approx(tx.cfg.turnaround_s)
        assert m.air_tx_s == pytest.approx(rx.metrics.air_rx_s)
        assert m.air_rx_s == pytest.approx(rx.metrics.air_tx_s)
        assert m.air_tx_data_s == pytest.approx(slots * 0.95 + 13 / 120)
        assert m.total_air_s == pytest.approx(m.air_tx_data_s + HEADER_SECONDS + 0.3 + 0.55)
        assert m.fast_controls == 2 and m.tx_control_bursts == m.rx_control_bursts == 1


@pytest.mark.parametrize("fault", ["lost", "crc", "source", "token"])
def test_receipt_loss_or_mismatch_never_duplicates_delivery(fault):
    with pair() as (tx, rx, events):
        send = rx._packet._send_receipt
        def corrupt_once(ack):
            rx._packet._send_receipt = send
            if fault == "crc":
                send(replace(ack, receipt_crc=ack.receipt_crc ^ 1))
            elif fault == "source":
                send(replace(ack, src_call="K6ZZZ"))
            elif fault == "token":
                send(replace(ack, seq=0))

        rx._packet._send_receipt = corrupt_once
        assert tx.send_packet("N6DIV", b"once", mcs=9, attempts=2)
        assert tx.metrics.packet_attempts == 2
        assert rx.metrics.packet_duplicates == 1
        assert rx.recv_data() == b"once"
        assert rx.recv_data(0.05) is None
        assert events.count(("K6PGV", False)) == 2
        # A second intentional send, even with identical bytes, is new.
        assert tx.send_packet("N6DIV", b"once", mcs=9)
        assert rx.recv_data() == b"once"
        assert rx.metrics.packet_duplicates == 1


def test_lost_all_receipts_does_not_claim_success_or_switch_modes():
    with pair(timeout=1) as (tx, rx, _):
        rx._packet._send_receipt = lambda ack: None
        assert not tx.send_packet("N6DIV", b"ambiguous", mcs=6, attempts=2)
        assert tx.metrics.packet_attempts == 2
        assert not tx.metrics.packet_acked and not tx.metrics.disconnect_acked
        assert rx.recv_data() == b"ambiguous"
        assert rx.recv_data(0.1) is None


@pytest.mark.parametrize("peer,enabled", [("K0ABC", True), ("N6DIV", False)])
def test_other_recipient_or_standard_station_stays_silent(peer, enabled):
    with pair(packet_rx=enabled, timeout=1) as (tx, rx, events):
        assert not tx.send_packet(peer, b"unaddressed", mcs=6, attempts=1)
        assert events == [("K6PGV", False)]
        assert rx.recv_data(0.01) is None


def test_invalid_packet_never_keys_transmitter():
    with pair() as (tx, _, events):
        for mcs, data, attempts in [(10, b"", 1), (2, b"abc", 1), (11, b"x", 1),
                                    (9, b"x", 0), (6, bytes(5 * packet_capacity(6) + 1), 1)]:
            with pytest.raises(ValueError):
                tx.send_packet("N6DIV", data, mcs=mcs, attempts=attempts)
        with pytest.raises(RuntimeError):
            tx.connect("N6DIV")
        assert events == []


def test_abort_interrupts_wait_and_concurrent_send_is_rejected():
    with pair(timeout=10) as (tx, rx, _):
        arrived = Event()
        rx._packet._send_receipt = lambda ack: arrived.set()
        result = []
        worker = Thread(target=lambda: result.append(tx.send_packet("N6DIV", b"first", mcs=6)))
        worker.start()
        assert arrived.wait(5)
        with pytest.raises(RuntimeError, match="busy"):
            tx.send_packet("N6DIV", b"second", mcs=6)
        tx.abort()
        worker.join(2)
        assert result == [False]
        assert not tx.metrics.packet_acked
