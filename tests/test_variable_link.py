"""Exercise real packet delivery and receipts with the variable-length watcher."""

from contextlib import contextmanager

import numpy as np
import pytest

from hf_ai_modem.arq import ControlFrameType, DaemonConfig, FireballDaemon
from hf_ai_modem.arq.packet import HEADER_SECONDS
from hf_ai_modem.cli import make_passband_channel_hub
from hf_ai_modem.io.rigctld import NullPTTController


@contextmanager
def stations(*, retry=None, variable=True, combined=False, timeout=2, **channel):
    hub = make_passband_channel_hub(20, seed=42, **channel)
    config = dict(use_l4=False, packet_mode=True, packet_token_start=42, realtime_pacing=False,
                  ack_timeout_s=timeout, read_chunk_ms=100)
    # All updated Direct receivers recognize both forms. Only the sender
    # needs to opt in to shortening its own data bursts.
    a = DaemonConfig(callsign="K6PGV", variable_burst=variable, combined_burst=combined,
                     packet_retry_mcs=retry, **config)
    b = DaemonConfig(callsign="N6DIV", **config)
    with (FireballDaemon(hub.station_a, NullPTTController(), a) as tx,
          FireballDaemon(hub.station_b, NullPTTController(), b) as rx):
        yield tx, rx


@pytest.mark.parametrize("mcs,size,blocks", [
    (10, 1, 4), (10, 190, 4), (10, 200, 4), (10, 201, 5),
    (10, 935, 18), (10, 936, 19), (10, 987, 19), (10, 988, 23),
    (6, 190, 9), (6, 938, 43), (6, 1681, 80), (6, 2100, 95),
])
def test_airtime_matches_actual_detector_capture(mcs, size, blocks):
    payload = np.random.default_rng(123).bytes(size)
    with stations(timeout=4) as (tx, rx):
        assert tx.send_packet("N6DIV", payload, mcs=mcs, attempts=1)
        assert rx.recv_data() == payload
        m = tx.metrics
        assert m.packet_acked and m.packet_block_history == [blocks]
        assert tx.status_dict()["packet_block_history"] == [blocks]
        assert m.air_tx_data_s == pytest.approx(13 / 120 + blocks * .05)
        assert m.air_tx_data_s == pytest.approx(rx.metrics.air_rx_data_s)
        assert m.air_tx_s == pytest.approx(rx.metrics.air_rx_s)
        assert m.total_air_s == pytest.approx(m.air_tx_data_s + HEADER_SECONDS + .3 + .55)
        assert m.tx_subframes_acked == (blocks + 18) // 19


def test_variable_size_changes_per_packet_and_can_be_disabled():
    with stations(cfo_hz=10, sfo_ppm=30) as (tx, rx):
        for variable, size, blocks in [(True, 50, 4), (True, 840, 17), (False, 50, 19), (True, 1100, 23)]:
            tx.cfg.variable_burst = variable
            data = np.random.default_rng(size).bytes(size)
            assert tx.send_packet("N6DIV", data, mcs=10, attempts=1)
            assert rx.recv_data() == data
            assert tx.metrics.packet_block_history == [blocks]


def test_legacy_direct_receiver_can_accept_final_retry():
    with stations(timeout=1) as (tx, rx):
        original = rx._packet._header
        def only_full(frame):
            if frame.frame_type is ControlFrameType.PACKET_REQ:
                original(frame)
        rx._packet._header = only_full
        assert tx.send_packet("N6DIV", b"short", mcs=10)
        assert tx.metrics.packet_block_history == [4, 4, 19]
        assert rx.recv_data() == b"short"
        assert rx.recv_data(.05) is None
        assert rx.metrics.rx_data_bursts == 1


def test_retry_changes_rate_then_uses_full_slots_without_duplicate_delivery():
    with stations(timeout=1.5, retry=6) as (tx, rx):
        send = rx._packet._send_receipt
        rx._packet._send_receipt = lambda ack: send(ack) if rx.metrics.packet_duplicates == 2 else None
        data = np.random.default_rng(44).bytes(190)
        assert tx.send_packet("N6DIV", data, mcs=10)
        assert tx.metrics.packet_block_history == [4, 9, 19]
        assert tx.metrics.mcs_history == [10, 6, 6]
        assert tx.metrics.air_tx_data_s == pytest.approx(3 * 13 / 120 + 32 * .05)
        assert rx.recv_data() == data and rx.recv_data(.05) is None
        assert rx.metrics.packet_duplicates == 2


def test_variable_burst_requires_direct_mode():
    hub = make_passband_channel_hub(20)
    with pytest.raises(ValueError, match="packet_mode"):
        FireballDaemon(hub.station_a, NullPTTController(), DaemonConfig(variable_burst=True))


@pytest.mark.parametrize("size,blocks", [(1, 4), (190, 4), (938, 19), (988, 23), (4935, 95)])
def test_combined_single_ptt_and_receipt(size, blocks):
    from hf_ai_modem.arq.packet import COMBINED_HEADER_SECONDS

    payload = np.random.default_rng(123).bytes(size)
    with stations(combined=True, timeout=4) as (tx, rx):
        assert tx.send_packet("N6DIV", payload, mcs=10, attempts=1)
        assert rx.recv_data() == payload
        m = tx.metrics
        assert tx.status_dict()["packet_combined_attempts"] == m.packet_attempts == 1
        assert m.packet_block_history == [blocks]
        assert m.tx_control_bursts == rx.metrics.rx_control_bursts == 0
        assert m.tx_data_bursts == rx.metrics.rx_data_bursts == 1
        assert m.fast_controls == rx.metrics.fast_controls == 1
        assert m.air_tx_data_s == pytest.approx(13 / 120 + blocks * .05)
        assert m.air_tx_data_s == pytest.approx(rx.metrics.air_rx_data_s)
        assert m.air_tx_s == pytest.approx(rx.metrics.air_rx_s)
        assert m.total_air_s == pytest.approx(m.air_tx_data_s + COMBINED_HEADER_SECONDS + .3 + .55)


def test_combined_legacy_retry_reencodes_even_if_full_frame_is_identical():
    with stations(combined=True, timeout=1.5) as (tx, rx):
        rx._detector.set_combined_packets(None)
        data = np.random.default_rng(1).bytes(938)
        assert tx.send_packet("N6DIV", data, mcs=10, attempts=2)
        assert tx.metrics.packet_block_history == [19, 19]
        assert tx.metrics.packet_combined_attempts == 1
        assert tx.metrics.tx_control_bursts == 1
        assert rx.metrics.rx_data_bursts == 1
        assert rx.recv_data() == data and rx.recv_data(.05) is None


def test_combined_retry_via_legacy_header_does_not_redeliver():
    with stations(combined=True, retry=6, timeout=1.5) as (tx, rx):
        send = rx._packet._send_receipt
        rx._packet._send_receipt = lambda ack: send(ack) if rx.metrics.packet_duplicates else None
        data = np.random.default_rng(44).bytes(190)
        assert tx.send_packet("N6DIV", data, mcs=10, attempts=2)
        assert tx.metrics.mcs_history == [10, 6]
        assert tx.metrics.packet_block_history == [4, 19]
        assert rx.metrics.packet_duplicates == 1
        assert rx.recv_data() == data and rx.recv_data(.05) is None


def test_combined_and_legacy_can_alternate_and_follow_callsign_changes():
    with stations(combined=True, cfo_hz=10, sfo_ppm=30) as (tx, rx):
        rx.set_callsign(" n6abc ")
        for i, mode in enumerate([True, False, True]):
            tx.cfg.combined_burst = mode
            data = np.random.default_rng(i).bytes(190)
            assert tx.send_packet("N6ABC", data, mcs=10, attempts=1)
            assert rx.recv_data() == data
            assert tx.metrics.packet_combined_attempts == int(mode)


def test_combined_requires_variable():
    hub = make_passband_channel_hub(20)
    with pytest.raises(ValueError, match="variable_burst"):
        FireballDaemon(hub.station_a, NullPTTController(), DaemonConfig(packet_mode=True, combined_burst=True))
