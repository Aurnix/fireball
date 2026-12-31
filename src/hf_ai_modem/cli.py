"""Fireball HF AI Modem CLI (`fireball devices | daemon | loopback | ping`)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
import math
from pathlib import Path
import signal
import sys
import time

import numpy as np

from hf_ai_modem.arq import packet
from hf_ai_modem.arq.frames import COMPACT_RECEIPT_SECONDS, FAST_CONTROL_BLOCKS, FAST_CONTROL_PROFILE
from hf_ai_modem.arq.session import (
    DaemonConfig,
    FireballDaemon,
    SessionMetrics,
    _burst_seconds,
    load_default_l4_codec,
    load_default_neural_rx,
)
from hf_ai_modem.constants import PASSBAND_CENTER_HZ, SCFDE_PROFILES, SNR_REF_BW_HZ
from hf_ai_modem.io.audio_dsp import baseband_to_passband, passband_to_baseband
from hf_ai_modem.io.rigctld import NullPTTController, RigctldClient
from hf_ai_modem.io.soundcard import (
    LoopbackAudioHub,
    SoundcardAudioBackend,
    list_audio_devices,
)
from hf_ai_modem.io.tnc_server import FireballTNCServer
from hf_ai_modem.io.x6100_ardop_sock import X6100ArdopSocketBridge, X6100RadioConfig
from hf_ai_modem.l1_sim import apply_hf_channel


def _parse_device_spec(val: str | None) -> int | str | None:
    if val is None or val == "":
        return None
    try:
        return int(val)
    except ValueError:
        return val


def make_passband_channel_hub(
    snr_2500_db: float,
    *,
    fs_audio: int = 48000,
    center_hz: float = PASSBAND_CENTER_HZ,
    tx_gain: float = 0.35,
    hf_profile: str | None = None,
    cfo_hz: float = 0.0,
    sfo_ppm: float = 0.0,
    seed: int = 42,
    realtime: bool = False,
) -> LoopbackAudioHub:
    """Create a 48 kHz real-audio `LoopbackAudioHub` calibrated to exact `SNR_2500` (dB).

    For real passband audio of active RMS power `P_s` at `fs_audio` (Nyquist BW `fs_audio / 2`),
    white Gaussian noise of variance `sigma^2` has noise power `sigma^2 * (2500 / (fs_audio / 2))`
    in a 2500 Hz reference bandwidth.
    """
    # Calibrate reference active passband power for unit-variance complex IQ at `tx_gain`:
    # Re(iq * exp(j*2*pi*fc*t)) has variance 0.5 * E|iq|^2 = 0.5; scaled by tx_gain -> 0.5 * tx_gain^2.
    ref_sig_power = 0.5 * (tx_gain ** 2)
    snr_lin = 10.0 ** (snr_2500_db / 10.0)
    nyq_hz = 0.5 * float(fs_audio)
    noise_var_audio = (ref_sig_power / snr_lin) * (nyq_hz / SNR_REF_BW_HZ)
    noise_std = float(np.sqrt(max(noise_var_audio, 1e-12)))

    rng = np.random.default_rng(seed)
    burst_counter = [0]

    def _channel(audio_48k: np.ndarray) -> np.ndarray:
        burst_counter[0] += 1
        arr = np.asarray(audio_48k, dtype=np.float32)
        if hf_profile is not None or abs(cfo_hz) > 1e-6 or abs(sfo_ppm) > 1e-6:
            iq = passband_to_baseband(arr, fs_audio=fs_audio, center_hz=center_hz)
            if hf_profile is not None:
                iq_faded = apply_hf_channel(
                    iq,
                    profile=hf_profile,
                    ssb_filter=True,
                    cfo_hz=cfo_hz,
                    sfo_ppm=sfo_ppm,
                    rng=np.random.default_rng(seed + burst_counter[0] * 97),
                )
            else:
                from hf_ai_modem.l1_sim import apply_cfo_sfo

                iq_faded = apply_cfo_sfo(iq, cfo_hz=cfo_hz, sfo_ppm=sfo_ppm)
            # Re-upconvert without re-scaling (gain already baked into iq)
            arr = baseband_to_passband(
                iq_faded,
                fs_audio=fs_audio,
                center_hz=center_hz,
                tx_gain=1.0,
                ramp_ms=0.0,
            )
        # Measure active burst power via a 10 ms moving-average envelope so carrier
        # zero-crossings and low-amplitude symbols never bias `sig_p` upward.
        pwr = arr.astype(np.float64) ** 2
        win = max(16, int(round(fs_audio * 0.010)))
        if pwr.size > win:
            cs = np.concatenate([np.zeros(1, dtype=np.float64), np.cumsum(pwr)])
            env = (cs[win:] - cs[:-win]) / float(win)
            e_max = float(np.max(env))
            if e_max > 1e-12:
                act = env > (0.10 * e_max)
                sig_p = float(np.mean(env[act])) if np.any(act) else ref_sig_power
            else:
                sig_p = ref_sig_power
        else:
            sig_p = ref_sig_power
        b_std = float(np.sqrt(max((sig_p / snr_lin) * (nyq_hz / SNR_REF_BW_HZ), 1e-12)))
        noise = rng.normal(0.0, b_std, size=arr.size).astype(np.float32)
        return (arr + noise).astype(np.float32)

    return LoopbackAudioHub(
        fs_audio=fs_audio,
        channel_fn=_channel,
        noise_std=noise_std,
        seed=seed + 1000,
        realtime=realtime,
    )


def _cmd_devices(_args: argparse.Namespace) -> int:
    devs = list_audio_devices()
    if not devs:
        print("No audio devices found (is sounddevice installed?).")
        return 1
    print(f"{'Idx':>4} | {'In':>3} | {'Out':>3} | {'Rate':>7} | Name")
    print("-" * 72)
    for d in devs:
        print(
            f"{int(d.get('index', -1)):>4} | "
            f"{int(d.get('max_input_channels', 0)):>3} | "
            f"{int(d.get('max_output_channels', 0)):>3} | "
            f"{int(round(float(d.get('default_samplerate', 0)))):>7} | "
            f"{d.get('name', '')}"
        )
    return 0


def _cmd_daemon(args: argparse.Namespace) -> int:
    l4 = None if args.no_l4 else load_default_l4_codec()
    if not args.no_l4 and l4 is None:
        print("[fireball] Warning: L4 weights not found in models/; running without L4 semantic codec.", file=sys.stderr)
    dn, eq = load_default_neural_rx() if args.neural_rx else (None, None)

    if args.rigctld:
        host, _, port_s = args.rigctld.partition(":")
        ptt = RigctldClient(
            host=host or "127.0.0.1",
            port=int(port_s) if port_s else 4532,
            tx_watchdog_s=args.tx_watchdog,
        )
    else:
        ptt = NullPTTController()

    if args.x6100_sock:
        rcfg = X6100RadioConfig(
            ardop_sock_path=args.x6100_sock,
            callsign=args.call.upper(),
            enable_cwid_on_close=args.cwid,
        )
        audio = X6100ArdopSocketBridge(rcfg, ptt=ptt, fs_audio=args.fs)
    else:
        audio = SoundcardAudioBackend(
            input_device=_parse_device_spec(args.in_dev),
            output_device=_parse_device_spec(args.out_dev),
            fs_audio=args.fs,
        )

    cfg = DaemonConfig(
        callsign=args.call.upper(),
        max_bw_hz=args.bw,
        center_hz=args.center_hz,
        tx_gain=args.tx_gain,
        burst_subframes=args.burst,
        fast_control=args.fast_control,
        use_l4=not args.no_l4,
        use_neural_rx=args.neural_rx,
        enable_cwid=args.cwid,
        fixed_mcs=args.fixed_mcs,
    )

    def _log_event(ev: str, payload: dict) -> None:
        print(f"[fireball {args.call.upper()}] {ev} {payload}", flush=True)

    daemon = FireballDaemon(
        audio,
        ptt,
        cfg,
        l4_codec=l4,
        denoiser=dn,
        equalizer=eq,
        on_event=_log_event,
    )
    server = FireballTNCServer(
        daemon,
        host=args.tnc_host,
        cmd_port=args.cmd_port,
        data_port=args.data_port,
    )

    stop_flag = [False]

    def _on_sig(_signum, _frame):
        stop_flag[0] = True

    signal.signal(signal.SIGINT, _on_sig)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _on_sig)

    try:
        daemon.start()
        server.start()
        print(
            f"[fireball] Live daemon running for {cfg.callsign} | "
            f"CMD {server.host}:{server.cmd_port} | DATA {server.host}:{server.data_port} | "
            f"BW {cfg.max_bw_hz} Hz | L4={'ON' if l4 else 'OFF'} | PTT={type(ptt).__name__}",
            flush=True,
        )
        while not stop_flag[0]:
            time.sleep(0.2)
    finally:
        print("[fireball] Shutting down safely (unkeying PTT)...", flush=True)
        server.stop()
        daemon.stop()
    return 0


def _loopback_payload(args: argparse.Namespace) -> bytes:
    if args.payload_file:
        return Path(args.payload_file).read_bytes()
    if args.payload_bytes <= 0:
        raise ValueError("Payload size must be positive")
    base = (
        b"From: K6PGV@winlink.org\nTo: N6DIV@winlink.org\nSubject: Fireball Live Loopback Report\n\n"
        b"Operating portable on 40 meters from Pacific Grove with Xiegu X6100 at 5 watts internal battery. "
        b"Marine layer clearing, visibility 25 feet at Breakwater Cove, light northwest breeze 8 knots. "
        b"Testing Fireball v0.2 connected-mode ARQ daemon over 48 kHz passband audio with pure-integer "
        b"HF-RWKV-INT8 L4 semantic compression, LMMSE UW smoothing, and selective IR-HARQ.\n"
    )
    reps = (args.payload_bytes + len(base) - 1) // len(base)
    return (base * reps)[: args.payload_bytes]


def run_loopback(args: argparse.Namespace, payload: bytes) -> dict:
    """Measure one in-memory passband session. Only verified sessions produce metrics."""
    return run_session(args, [payload])


def _packet_slots(args: argparse.Namespace, messages: Sequence[bytes]) -> int:
    if not args.no_l4:
        raise ValueError("--packet requires --no-l4 for raw bytes")
    if args.bw != 2400:
        raise ValueError("--packet requires --bw 2400")
    if args.fixed_mcs not in range(3, 11):
        raise ValueError("--packet requires --fixed-mcs from 3 to 10")
    if len(messages) != 1:
        raise ValueError("--packet accepts exactly one message")

    capacity = packet.packet_capacity(args.fixed_mcs)
    size = len(messages[0])
    if size > 5 * capacity:
        raise ValueError(
            f"--packet payload is {size} bytes. MCS {args.fixed_mcs} allows at most "
            f"{5 * capacity} bytes in five slots. Reduce --payload-bytes or use connected mode."
        )
    return (size + capacity - 1) // capacity


def _packet_block_report(args: argparse.Namespace, m: SessionMetrics) -> dict:
    """Verify the waveform history before crediting any saved data airtime."""
    profile = SCFDE_PROFILES["scfde_2400"]
    per_slot = profile.blocks_per_subframe
    blocks = m.packet_block_history
    attempts = m.packet_attempts
    combined = m.packet_combined_attempts
    if type(combined) is not int or combined != (min(attempts, 2) if args.combined_burst else 0):
        raise RuntimeError("Inconsistent combined packet attempt count")
    if not (1 <= attempts <= 3 and attempts == len(blocks) == len(m.mcs_history)
            == m.tx_data_bursts == m.tx_control_bursts + combined):
        raise RuntimeError("Inconsistent packet attempt counters")
    slots = []
    for index, (mcs, count) in enumerate(zip(m.mcs_history, blocks)):
        rate = args.retry_mcs if index and args.retry_mcs is not None else args.fixed_mcs
        if mcs != rate or type(count) is not int:
            raise RuntimeError("Inconsistent packet rate or block history")
        required = 1 + (m.tx_wire_bytes - 1) // packet.packet_capacity(mcs)
        # The third and final attempt uses full slots for compatibility.
        expected = (packet.plan_blocks(mcs, m.tx_wire_bytes)
                    if args.variable_burst and index < 2 else required * per_slot)
        if not 1 <= required <= 5 or count != expected or math.ceil(count / per_slot) != required:
            raise RuntimeError("Inconsistent packet block history")
        slots.append(required)
    # A late receipt may acknowledge an earlier attempt at a different MCS.
    if sum(slots) != m.tx_subframes_sent or m.tx_subframes_acked not in slots:
        raise RuntimeError("Inconsistent packet slot counters")
    full = sum(slots) * per_slot
    header_saved = combined * (packet.HEADER_SECONDS - packet.COMBINED_HEADER_SECONDS)
    # A combined header adds only its incremental waveform duration. The
    # shared preamble remains in the data portion for both formats.
    header_s = m.air_tx_s - m.air_tx_data_s
    if not math.isclose(header_s, attempts * packet.HEADER_SECONDS - header_saved, abs_tol=1e-9):
        raise RuntimeError("Inconsistent packet header airtime")
    report = {
        "variable_burst": args.variable_burst,
        "combined_burst": args.combined_burst,
        "packet_combined_attempts": combined,
        "packet_header_saved_s": header_saved,
        "packet_block_history": blocks,
        "packet_full_blocks": full,
        "packet_saved_s": (full - sum(blocks)) * profile.block_syms / profile.fs_sym,
    }
    if args.retry_mcs is not None:
        report.update(retry_mcs=args.retry_mcs, packet_slot_history=slots)
    return report


def run_session(args: argparse.Namespace, messages: Sequence[bytes]) -> dict:
    """Send a queue of distinct messages in order, retaining each message boundary."""
    if not messages or not all(messages):
        raise ValueError("Cannot transfer an empty payload")
    app_bytes = sum(map(len, messages))
    if not all(map(math.isfinite, (args.snr, args.cfo, args.sfo))):
        raise ValueError("Channel parameters must be finite")
    if args.retry_mcs is not None and not args.packet:
        raise ValueError("--retry-mcs requires --packet")
    if args.compact_receipt and not args.combined_burst:
        raise ValueError("--compact-receipt requires --combined-burst")
    if args.turnaround_ms is not None and (not args.packet or type(args.turnaround_ms) is not int
                                           or not 0 <= args.turnaround_ms <= 5000):
        raise ValueError("--turnaround-ms requires --packet and an integer from 0 to 5000")
    if args.combined_burst and not (args.packet and args.variable_burst):
        raise ValueError("--combined-burst requires --packet and --variable-burst")
    if args.variable_burst and not args.packet:
        raise ValueError("--variable-burst requires --packet")
    burst = _packet_slots(args, messages) if args.packet else args.burst
    l4 = None if args.no_l4 else load_default_l4_codec()
    if not args.no_l4 and l4 is None:
        print("[fireball] L4 weights unavailable. Sending raw bytes.", file=sys.stderr)

    hf_prof = None if args.channel == "awgn" else args.channel
    hub = make_passband_channel_hub(
        args.snr,
        fs_audio=48000,
        hf_profile=hf_prof,
        cfo_hz=args.cfo,
        sfo_ppm=args.sfo,
        seed=args.seed,
        realtime=False,
    )

    settings = dict(
        max_bw_hz=args.bw,
        burst_subframes=burst,
        fast_control=args.fast_control or args.packet,
        use_l4=l4 is not None,
        fixed_mcs=args.fixed_mcs,
        realtime_pacing=False,
        connect_timeout_s=4.0,
        ack_timeout_s=8.0,
        disc_timeout_s=4.0,
    )
    if args.packet:
        settings.update(packet_mode=True, variable_burst=args.variable_burst, combined_burst=args.combined_burst,
                        compact_receipt=args.compact_receipt,
                        packet_token_start=args.seed & 0xFFFF, packet_retry_mcs=args.retry_mcs, ack_timeout_s=2.5)
        if args.turnaround_ms is not None:
            settings["turnaround_s"] = args.turnaround_ms / 1000
    cfg_a = DaemonConfig(callsign=args.call_a, **settings)
    cfg_b = DaemonConfig(callsign=args.call_b, **settings)

    with (
        FireballDaemon(hub.station_a, NullPTTController(), cfg_a, l4_codec=l4) as st_a,
        FireballDaemon(hub.station_b, NullPTTController(), cfg_b, l4_codec=l4) as st_b,
    ):
        if args.packet:
            sent = st_a.send_packet(cfg_b.callsign, messages[0], mcs=args.fixed_mcs)
            if not sent or not st_a.metrics.packet_acked:
                raise RuntimeError(f"Packet was not acknowledged after {st_a.metrics.packet_attempts} attempts")
            wire_n = app_bytes
            received = st_b.recv_data(timeout_s=2.5) == messages[0]
        else:
            # Enqueue a train while CALLING so its first window can fit multiple messages.
            if not st_a.connect(cfg_b.callsign, wait=len(messages) == 1, timeout_s=30.0):
                raise RuntimeError("Connect handshake timed out")
            wire_n = sum(st_a.send_data(payload) for payload in messages)
            if not st_a.wait_tx_drained(timeout_s=120.0):
                raise RuntimeError("Transfer timed out")
            if not st_a.metrics.connected_mono:
                raise RuntimeError("Connect handshake timed out")
            received = all(st_b.recv_data(timeout_s=60.0) == payload for payload in messages)
            if not st_a.disconnect(wait=True, timeout_s=15.0) or not st_a.metrics.disconnect_acked:
                raise RuntimeError("Disconnect was not acknowledged")
        if not received or st_b.recv_data(timeout_s=0.0) is not None:
            raise RuntimeError("Received bytes differ from the transmitted payload")
        m = st_a.metrics
        if m.tx_app_bytes != app_bytes or m.tx_wire_bytes != wire_n:
            raise RuntimeError("Incomplete byte accounting")
        data_s = m.air_tx_data_s + m.air_rx_data_s
        result = {
            "pass": True,
            "channel": args.channel,
            "snr_db": args.snr,
            "bw_hz": args.bw,
            "burst": burst,
            "use_l4": l4 is not None,
            "fast_control": cfg_a.fast_control,
            "app_bytes": app_bytes,
            "wire_bytes": wire_n,
            "seconds": m.total_air_s,
            "mcs": m.mcs_history,
            "bursts": m.tx_data_bursts,
            "controls": m.tx_control_bursts,
            "raw_bps": m.tx_raw_air_bps,
            "effective_bps": m.tx_effective_air_bps,
            "data_s": data_s,
            "control_s": m.air_tx_s + m.air_rx_s - data_s,
            "turnaround_s": m.air_turnaround_s,
            "fast_controls": m.fast_controls,
            "ack_polls": m.ack_polls,
            "disconnect_acked": m.disconnect_acked,
            "rx_controls": m.rx_control_bursts,
        }
        if args.packet:
            result.update(packet_mode=True, packet_acked=m.packet_acked, packet_attempts=m.packet_attempts)
    if args.packet:
        # Both stations are stopped. Count every receipt that actually went
        # on air, even when the sender could not decode an earlier reply.
        peer = st_b.metrics
        receipts = peer.tx_control_bursts
        # Count actual peer transmissions. A missed compact reply and the
        # legacy fallback reply have different lengths, even for identical bytes.
        compact = peer.packet_compact_receipts
        requested = m.packet_combined_attempts if args.compact_receipt else 0
        ordinary_s = _burst_seconds(FAST_CONTROL_PROFILE, FAST_CONTROL_BLOCKS)
        receipt_saved = compact * (ordinary_s - COMPACT_RECEIPT_SECONDS)
        accepted_s = COMPACT_RECEIPT_SECONDS if m.packet_compact_acked else ordinary_s
        if not (1 <= receipts <= m.packet_attempts and m.rx_control_bursts == 1
                and int(m.packet_compact_acked) <= compact <= requested
                and int(not m.packet_compact_acked) <= receipts - compact <= m.packet_attempts - requested
                and m.fast_controls == m.tx_control_bursts + int(not m.packet_compact_acked)
                and math.isclose(m.air_rx_s, accepted_s, abs_tol=1e-9)
                and math.isclose(peer.air_tx_s, receipts * ordinary_s - receipt_saved, abs_tol=1e-9)):
            raise RuntimeError("Inconsistent packet receipt accounting")
        control_s = m.air_tx_s - data_s + peer.air_tx_s
        turns = (m.packet_attempts + receipts) * cfg_a.turnaround_s / 2
        seconds = data_s + control_s + turns
        result.update(packet_receipts_sent=receipts, packet_duplicates=peer.packet_duplicates,
                      compact_receipt=args.compact_receipt, packet_compact_receipts=compact,
                      packet_compact_acked=m.packet_compact_acked, packet_receipt_saved_s=receipt_saved,
                      turnaround_ms=round(cfg_a.turnaround_s * 1000),
                      control_s=control_s, turnaround_s=turns, seconds=seconds,
                      raw_bps=8 * wire_n / seconds, effective_bps=8 * app_bytes / seconds)
        result.update(_packet_block_report(args, m))
    return result


def _cmd_loopback(args: argparse.Namespace) -> int:
    try:
        result = run_loopback(args, _loopback_payload(args))
    except (ValueError, RuntimeError, OSError, OverflowError) as exc:
        if args.json:
            print(json.dumps({"pass": False, "error": str(exc)}))
        else:
            print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(result, allow_nan=False))
        return 0
    if args.packet:
        print(f"Packet PASS | {args.channel.upper()} SNR={args.snr:+.1f} dB | MCS path {result['mcs']}")
        print(f"  Payload: {result['app_bytes']} B raw | Initial slots: {result['burst']} | "
              f"Attempts: {result['packet_attempts']} | Receipt verified")
        mode = "variable" if result["variable_burst"] else "full"
        print(f"  Data blocks per attempt ({mode}): {result['packet_block_history']} | "
              f"Full slots: {result['packet_full_blocks']} blocks | Saved: {result['packet_saved_s']:.3f} s")
        if result["combined_burst"]:
            print(f"  Combined attempts: {result['packet_combined_attempts']} | "
                  f"Header airtime saved: {result['packet_header_saved_s']:.3f} s")
        print(f"  Receipts: {result['packet_compact_receipts']} compact of {result['packet_receipts_sent']} | "
              f"Receipt airtime saved: {result['packet_receipt_saved_s']:.3f} s")
        print(f"  Modeled turnaround per exchange: {result['turnaround_ms']} ms | "
              f"Total turns: {result['turnaround_s']:.3f} s")
        print(f"  Simulated airtime including receipt and turnaround: {result['seconds']:.3f} s")
        print(f"  Packet net: {result['raw_bps']:,.1f} bps RAW")
        return 0
    # Keep the four-line report compatible with existing Skywave imports.
    ratio = result["app_bytes"] / result["wire_bytes"]
    print(
        f"Loopback PASS | {args.channel.upper()} SNR={args.snr:+.1f} dB "
        f"(CFO={args.cfo:+.1f} Hz, SFO={args.sfo:+.0f} ppm)"
    )
    print(
        f"  Payload: {result['app_bytes']} B app -> {result['wire_bytes']} B wire ({ratio:.2f}x L4) | "
        f"MCS path: {result['mcs']} | Bursts TX={result['bursts']} (ctrl={result['controls']})"
    )
    print(
        f"  Simulated on-air session time (incl. connect/ACK/disc/turnaround): {result['seconds']:.2f} s"
    )
    print(
        f"  Whole-session net: {result['raw_bps']:,.1f} bps RAW | "
        f"{result['effective_bps']:,.1f} bps EFFECTIVE (L4)"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="fireball",
        description="Fireball HF AI Modem — live soundcard/rigctld connected-mode ARQ daemon",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("devices", help="List available host audio input/output devices")

    p_d = sub.add_parser("daemon", help="Start live soundcard/X6100 + rigctld ARQ daemon & TCP TNC")
    p_d.add_argument("--call", required=True, help="Station callsign (e.g. K6PGV)")
    p_d.add_argument("--in-dev", default=None, help="Input soundcard index or name substring")
    p_d.add_argument("--out-dev", default=None, help="Output soundcard index or name substring")
    p_d.add_argument("--x6100-sock", default=None, help="Use OpenX6X00 SOCK_SEQPACKET socket (e.g. /run/ardop.sock)")
    p_d.add_argument("--fs", type=int, default=48000, help="Audio sample rate Hz (default 48000)")
    p_d.add_argument("--center-hz", type=float, default=PASSBAND_CENTER_HZ, help="SSB passband center Hz")
    p_d.add_argument("--tx-gain", type=float, default=0.35, help="TX audio drive gain 0..0.9 (default 0.35)")
    p_d.add_argument("--rigctld", default=None, help="Hamlib rigctld host:port (e.g. 127.0.0.1:4532)")
    p_d.add_argument("--tx-watchdog", type=float, default=20.0, help="Failsafe PTT max TX seconds")
    p_d.add_argument("--bw", type=int, default=2400, choices=(500, 1200, 2400, 2700), help="Max passband Hz")
    p_d.add_argument("--burst", type=int, default=5, choices=(1, 2, 3, 4, 5), help="Subframes per burst (1..5)")
    p_d.add_argument("--fast-control", action="store_true", help="Offer fast control to compatible peers")
    p_d.add_argument("--fixed-mcs", type=int, default=None, help="Pin MCS ID (default adaptive)")
    p_d.add_argument("--no-l4", action="store_true", help="Disable L4 pure-integer semantic codec")
    p_d.add_argument("--neural-rx", action="store_true", help="Enable Phase 4 INT8 CNN RX")
    p_d.add_argument("--cwid", action="store_true", help="Enable FCC § 97.119 CW ID on close/10 min")
    p_d.add_argument("--tnc-host", default="127.0.0.1", help="TCP TNC bind address")
    p_d.add_argument("--cmd-port", type=int, default=8300, help="TCP TNC command port")
    p_d.add_argument("--data-port", type=int, default=8301, help="TCP TNC data port")

    p_l = sub.add_parser("loopback", help="Run a two-station 48 kHz real-audio ARQ session benchmark")
    p_l.add_argument("--snr", type=float, default=10.0, help="AWGN SNR_2500 in dB")
    p_l.add_argument("--channel", default="awgn", choices=("awgn", "good", "moderate", "poor"))
    p_l.add_argument("--cfo", type=float, default=0.0, help="Carrier frequency offset Hz")
    p_l.add_argument("--sfo", type=float, default=0.0, help="Sample clock offset ppm")
    p_l.add_argument("--bw", type=int, default=2400, choices=(500, 1200, 2400, 2700))
    p_l.add_argument("--burst", type=int, default=5, choices=(1, 2, 3, 4, 5))
    p_l.add_argument("--fast-control", action="store_true", help="Enable fast control on both loopback peers")
    p_l.add_argument("--packet", action="store_true",
                     help="Direct packet with receipt. Requires --no-l4, --fixed-mcs 3..10 and --bw 2400. "
                          "Uses fast control and chooses 1..5 slots automatically, ignoring --burst.")
    p_l.add_argument("--retry-mcs", type=int, choices=range(3, 10),
                     help="With --packet, repeat at this lower MCS if the first receipt is missing")
    p_l.add_argument("--variable-burst", action="store_true",
                     help="With --packet, shorten the final slot to fit the data. The third attempt uses "
                          "full slots at the retry MCS if configured, otherwise at the initial MCS.")
    p_l.add_argument("--compact-receipt", action="store_true",
                     help="With --combined-burst request a one-block verified receipt. "
                          "The final full-slot retry uses the original receipt.")
    p_l.add_argument("--turnaround-ms", type=int, metavar="MS",
                     help="Model 0..5000 ms total switching time per Direct exchange (default 550). "
                          "Simulation accounting only. Does not change PTT timing.")
    p_l.add_argument("--combined-burst", action="store_true",
                     help="With --packet --variable-burst, combine header and data under one preamble. "
                          "A third attempt uses a separate header and full slots.")
    p_l.add_argument("--json", action="store_true", help="Emit one JSON result with unrounded simulated airtime")
    p_l.add_argument("--fixed-mcs", type=int, default=None)
    p_l.add_argument("--payload-bytes", type=int, default=5120, help="Synthetic email payload size (B)")
    p_l.add_argument("--payload-file", default=None, help="Optional file to transfer")
    p_l.add_argument("--no-l4", action="store_true")
    p_l.add_argument("--call-a", default="K6PGV")
    p_l.add_argument("--call-b", default="N6DIV")
    p_l.add_argument("--seed", type=int, default=42)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "devices":
        return _cmd_devices(args)
    if args.cmd == "daemon":
        return _cmd_daemon(args)
    if args.cmd == "loopback":
        return _cmd_loopback(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
