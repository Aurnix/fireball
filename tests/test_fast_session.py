"""Exercise negotiated short controls using blind passband RX and no radio."""

from contextlib import contextmanager

import pytest

from hf_ai_modem.arq import (
    CONTROL_BLOCKS, CONTROL_PROFILE, FAST_CONTROL_BLOCKS, FAST_CONTROL_PROFILE,
    ControlFrame, ControlFrameType as FT, DaemonConfig, FireballDaemon, encode_control_burst,
)
from hf_ai_modem.arq.session import _burst_seconds
from hf_ai_modem.cli import make_passband_channel_hub
from hf_ai_modem.io.rigctld import NullPTTController


@contextmanager
def stations(a=True, b=True, **options):
    hub = make_passband_channel_hub(20, seed=42)

    def make(audio, call, enabled):
        cfg = DaemonConfig(
            callsign=call, use_l4=False, fast_control=enabled, realtime_pacing=False,
            connect_timeout_s=2, ack_timeout_s=2, disc_timeout_s=2,
            burst_subframes=options.get("sf", 1),
            max_bw_hz=options.get("bw", 2400), fixed_mcs=options.get("mcs"),
        )
        return FireballDaemon(audio, NullPTTController(), cfg)

    with make(hub.station_a, "K6PGV", a) as tx, make(hub.station_b, "N6DIV", b) as rx:
        yield tx, rx


def transfer(tx, rx):
    assert tx.connect("N6DIV", wait=True, timeout_s=8)
    message = bytes(range(20))
    tx.send_data(message)
    assert tx.wait_tx_drained(timeout_s=10)
    assert rx.recv_data(timeout_s=2) == message
    assert tx.disconnect(wait=True, timeout_s=8)
    assert tx.metrics.disconnect_acked
    assert rx.recv_data(timeout_s=0.05) is None


@pytest.mark.parametrize("a,b,bw,mcs,count", [
    (True, True, 2400, None, 4),
    (False, True, 2400, None, 0),
    (True, False, 2400, None, 0),
    (True, True, 500, 0, 0),
    (True, True, 2400, 2, 0),
])
def test_negotiation_and_accounting(a, b, bw, mcs, count):
    with stations(a, b, bw=bw, mcs=mcs) as (tx, rx):
        transfer(tx, rx)
        assert tx.metrics.fast_controls == rx.metrics.fast_controls == count
        assert tx.metrics.air_rx_s == pytest.approx(rx.metrics.air_tx_s)
        assert tx.metrics.air_tx_s == pytest.approx(rx.metrics.air_rx_s)
        assert tx.metrics.air_tx_data_s == pytest.approx(rx.metrics.air_rx_data_s)
        assert tx.metrics.air_turnaround_s == pytest.approx(rx.metrics.air_turnaround_s)


@pytest.mark.parametrize("drop", [FT.ACK, FT.CON_ACK, FT.DISC_ACK])
def test_missing_reply_recovers_without_duplicate_payload(drop):
    with stations(sf=3) as (tx, rx):
        send = rx._transmit_control
        dropped = []

        def once(frame, **kwargs):
            if frame.frame_type == drop and not dropped:
                dropped.append(frame)
                return 0.0
            return send(frame, **kwargs)

        rx._transmit_control = once
        transfer(tx, rx)
        assert dropped
        assert tx.metrics.tx_data_bursts == 1
        assert tx.metrics.ack_polls == int(drop == FT.ACK)
        if drop == FT.CON_ACK:
            assert tx.metrics.fast_controls == 0


def test_missing_data_is_resent_on_robust_poll():
    with stations(sf=2) as (tx, rx):
        handle = rx._handle_data_burst
        rx._handle_data_burst = lambda burst: setattr(rx, "_handle_data_burst", handle)
        transfer(tx, rx)
        assert tx.metrics.tx_data_bursts == 2
        assert tx.metrics.ack_polls == 1


def test_lost_data_cannot_trigger_unbounded_poll_exchange():
    with stations() as (tx, rx):
        rx._handle_data_burst = lambda burst: None
        tx.cfg.max_data_rvs = 1
        tx.cfg.ack_timeout_s = 1.25
        assert tx.connect("N6DIV", wait=True, timeout_s=6)
        tx.send_data(b"lost")
        assert not tx.wait_tx_drained(timeout_s=7)
        assert tx.state.value == "IDLE"
        assert tx.metrics.ack_polls == 1
        assert not tx.metrics.disconnect_acked


@pytest.mark.parametrize("snr,fast_count", [(8, 0), (16, 4)])
def test_moderate_fading_frequency_and_clock_offset(snr, fast_count):
    # The narrow handshake falls in a fade. At +8 dB the receiver measures
    # -0.42 dB on the request. At +16 dB it measures +0.21 dB.
    hub = make_passband_channel_hub(snr, hf_profile="moderate", cfo_hz=20, sfo_ppm=50, seed=303)
    settings = dict(use_l4=False, fast_control=True, realtime_pacing=False,
                    burst_subframes=2, fixed_mcs=3, ack_timeout_s=2)
    with (
        FireballDaemon(hub.station_a, NullPTTController(), DaemonConfig(callsign="K6PGV", **settings)) as tx,
        FireballDaemon(hub.station_b, NullPTTController(), DaemonConfig(callsign="N6DIV", **settings)) as rx,
    ):
        transfer(tx, rx)
        assert tx.metrics.fast_controls == fast_count


@pytest.mark.parametrize("fast", [False, True])
def test_airtime_matches_transmitted_samples(fast):
    profile = FAST_CONTROL_PROFILE if fast else CONTROL_PROFILE
    blocks = FAST_CONTROL_BLOCKS if fast else CONTROL_BLOCKS
    frame = ControlFrame(frame_type=FT.ACK, session_id=1, src_call="K6PGV")
    assert _burst_seconds(profile, blocks) == pytest.approx(len(encode_control_burst(frame, fast=fast)) / 9600)
