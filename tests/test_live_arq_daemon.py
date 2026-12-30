"""End-to-end two-station live audio + rigctld + TCP TNC Fireball ARQ daemon tests."""

from __future__ import annotations

import json
import socket
import time

import numpy as np

from hf_ai_modem.arq.session import (
    ARQState,
    DaemonConfig,
    FireballDaemon,
    load_default_l4_codec,
)
from hf_ai_modem.cli import make_passband_channel_hub
from hf_ai_modem.io.rigctld import MockRigctldServer, NullPTTController, RigctldClient
from hf_ai_modem.io.tnc_server import FireballTNCServer


def _fast_cfg(call: str, **kwargs) -> DaemonConfig:
    defaults = dict(
        callsign=call,
        max_bw_hz=2400,
        burst_subframes=1,
        use_l4=False,
        realtime_pacing=False,
        connect_timeout_s=1.5,
        ack_timeout_s=2.5,
        disc_timeout_s=1.5,
    )
    defaults.update(kwargs)
    return DaemonConfig(**defaults)


def test_two_station_ping_pong_over_48khz_awgn() -> None:
    """Two Fireball daemons exchange 500 Hz PING/PONG over 48 kHz real passband audio at -6 dB."""
    hub = make_passband_channel_hub(-6.0, seed=101)
    with (
        FireballDaemon(hub.station_a, NullPTTController(), _fast_cfg("K6PGV")) as st_a,
        FireballDaemon(hub.station_b, NullPTTController(), _fast_cfg("N6DIV")) as st_b,
    ):
        pong = st_a.ping("N6DIV", wait=True, timeout_s=10.0)
        assert pong is not None
        src, snr_db = pong
        assert src == "N6DIV"
        assert -14.0 < snr_db < 4.0


def test_two_station_connected_arq_with_rigctld_ptt_and_l4() -> None:
    """Full connect -> L4 compressed multi-subframe transfer -> disconnect + CWID with real TCP rigctld."""
    l4 = load_default_l4_codec()
    hub = make_passband_channel_hub(12.0, seed=202)
    payload = (
        b"From: K6PGV@winlink.org\nTo: N6DIV@winlink.org\nSubject: Live Rigctld ARQ Test\n\n"
        b"Testing two-station Fireball connected-mode ARQ over 48 kHz passband audio with real "
        b"Hamlib rigctld TCP PTT control, adaptive MCS selection, pure-integer HF-RWKV-INT8 L4 "
        b"semantic compression, and FCC 97.119 CW ID on close.\n"
    ) * 6

    with MockRigctldServer() as rig_a, MockRigctldServer() as rig_b:
        ptt_a = RigctldClient(host=rig_a.host, port=rig_a.port, tx_watchdog_s=15.0)
        ptt_b = RigctldClient(host=rig_b.host, port=rig_b.port, tx_watchdog_s=15.0)
        cfg_a = _fast_cfg("K6PGV", burst_subframes=3, use_l4=(l4 is not None), enable_cwid=True)
        cfg_b = _fast_cfg("N6DIV", burst_subframes=3, use_l4=(l4 is not None), enable_cwid=True)

        with (
            FireballDaemon(hub.station_a, ptt_a, cfg_a, l4_codec=l4) as st_a,
            FireballDaemon(hub.station_b, ptt_b, cfg_b, l4_codec=l4) as st_b,
        ):
            assert st_a.connect("N6DIV", wait=True, timeout_s=15.0)
            assert st_a.state is ARQState.CONNECTED
            assert st_b.state is ARQState.CONNECTED
            # Adaptive MCS should step well above MCS 0 at +12 dB SNR
            assert st_a.tx_mcs >= 5

            wire_len = st_a.send_data(payload)
            if l4 is not None:
                assert wire_len < len(payload) // 2

            assert st_a.wait_tx_drained(timeout_s=30.0)
            rx = st_b.recv_data(timeout_s=30.0)
            assert rx == payload

            assert st_a.disconnect(wait=True, timeout_s=10.0)
            assert st_a.state is ARQState.IDLE
            # Give peer a moment to finish DISC_ACK + CWID
            deadline = time.monotonic() + 5.0
            while st_b.state is not ARQState.IDLE and time.monotonic() < deadline:
                time.sleep(0.05)
            assert st_b.state is ARQState.IDLE

        # Failsafe verification: both radios MUST be unkeyed after session
        assert rig_a.ptt is False
        assert rig_b.ptt is False


def test_two_station_watterson_moderate_cfo_sfo_blind_rx() -> None:
    """Two stations transfer binary payload reliably over Watterson Moderate + 20 Hz CFO + 50 ppm SFO."""
    hub = make_passband_channel_hub(8.0, hf_profile="moderate", cfo_hz=20.0, sfo_ppm=50.0, seed=303)
    payload = np.random.default_rng(303).bytes(420)

    cfg_a = _fast_cfg("K6PGV", burst_subframes=2, use_l4=False, fixed_mcs=3)
    cfg_b = _fast_cfg("N6DIV", burst_subframes=2, use_l4=False, fixed_mcs=3)

    with (
        FireballDaemon(hub.station_a, NullPTTController(), cfg_a) as st_a,
        FireballDaemon(hub.station_b, NullPTTController(), cfg_b) as st_b,
    ):
        assert st_a.connect("N6DIV", wait=True, timeout_s=20.0)
        st_a.send_data(payload)
        assert st_a.wait_tx_drained(timeout_s=45.0)
        rx = st_b.recv_data(timeout_s=5.0)
        assert rx == payload
        assert st_a.disconnect(wait=True, timeout_s=15.0)


def test_tcp_tnc_server_command_and_data_transfer() -> None:
    """Drive a live two-station ARQ session entirely through localhost TCP TNC command & data ports."""
    hub = make_passband_channel_hub(10.0, seed=404)
    msg = b"Hello over Fireball TCP TNC data socket! 73 de K6PGV\n"

    with (
        FireballDaemon(hub.station_a, NullPTTController(), _fast_cfg("K6PGV", burst_subframes=1)) as st_a,
        FireballDaemon(hub.station_b, NullPTTController(), _fast_cfg("N6DIV", burst_subframes=1)) as st_b,
        FireballTNCServer(st_a, cmd_port=0, data_port=0) as tnc_a,
        FireballTNCServer(st_b, cmd_port=0, data_port=0) as tnc_b,
    ):
        with (
            socket.create_connection((tnc_a.host, tnc_a.cmd_port), timeout=5.0) as cmd_a,
            socket.create_connection((tnc_a.host, tnc_a.data_port), timeout=5.0) as data_a,
            socket.create_connection((tnc_b.host, tnc_b.data_port), timeout=5.0) as data_b,
        ):
            cmd_a.settimeout(5.0)
            data_b.settimeout(15.0)

            banner = cmd_a.recv(256).decode("ascii")
            assert "OK FIREBALL" in banner and "K6PGV" in banner

            cmd_a.sendall(b"STATUS\r\n")
            resp = cmd_a.recv(1024).decode("ascii")
            status_line = next(line for line in resp.splitlines() if line.startswith("STATUS "))
            st_json = json.loads(status_line[len("STATUS ") :])
            assert st_json["callsign"] == "K6PGV"
            assert st_json["state"] == "IDLE"

            cmd_a.sendall(b"CONNECT N6DIV\r\n")
            # Wait for CONNECTED event on command socket
            seen = ""
            deadline = time.monotonic() + 15.0
            while "CONNECTED N6DIV" not in seen and time.monotonic() < deadline:
                seen += cmd_a.recv(1024).decode("ascii", errors="replace")
            assert "CONNECTED N6DIV" in seen

            data_a.sendall(msg)
            got = bytearray()
            deadline = time.monotonic() + 20.0
            while len(got) < len(msg) and time.monotonic() < deadline:
                got.extend(data_b.recv(1024))
            assert bytes(got) == msg

            cmd_a.sendall(b"DISCONNECT\r\n")
            deadline = time.monotonic() + 10.0
            while "DISCONNECTED" not in seen and time.monotonic() < deadline:
                seen += cmd_a.recv(1024).decode("ascii", errors="replace")
            assert "DISCONNECTED" in seen
