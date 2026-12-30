"""Whole-session (connect -> transfer -> disconnect) 48 kHz live-audio ARQ benchmark.

Measures true Winlink-style whole-session net throughput (including 500 Hz CON_REQ/CON_ACK
handshake, 48 kHz real passband up/down-conversion, streaming preamble detection, pure blind RX
with known_noise_var=None, selective IR-HARQ ACKs, T/R turnaround, and DISC_REQ/DISC_ACK)
so Fireball's live daemon numbers can be compared directly against Winlink hf-modem-bench.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hf_ai_modem.arq.session import DaemonConfig, FireballDaemon, load_default_l4_codec
from hf_ai_modem.cli import make_passband_channel_hub
from hf_ai_modem.io.rigctld import NullPTTController


def _make_realistic_text_payload(size_bytes: int) -> bytes:
    """Slice real non-repeating prose/docs from SPEC.md + README.md + HILLCLIMB.md."""
    chunks: list[bytes] = []
    for rel in ("SPEC.md", "README.md", "HILLCLIMB.md"):
        p = ROOT / rel
        if p.exists():
            chunks.append(p.read_bytes())
    corpus = b"\n\n".join(chunks)
    if len(corpus) < size_bytes:
        reps = (size_bytes + len(corpus) - 1) // max(len(corpus), 1)
        corpus = corpus * reps
    return corpus[:size_bytes]


def run_point(
    snr_db: float,
    payload: bytes,
    l4_codec,
    *,
    channel: str = "awgn",
    burst_sf: int = 5,
    fixed_mcs: int | None = None,
):
    hf_prof = None if channel == "awgn" else channel
    hub = make_passband_channel_hub(snr_db, hf_profile=hf_prof, seed=1000 + int((snr_db + 30) * 10))

    def _cfg(call: str) -> DaemonConfig:
        return DaemonConfig(
            callsign=call,
            max_bw_hz=2400,
            burst_subframes=burst_sf,
            use_l4=l4_codec is not None,
            fixed_mcs=fixed_mcs,
            realtime_pacing=False,
            connect_timeout_s=5.0,
            ack_timeout_s=10.0,
            disc_timeout_s=5.0,
        )

    with (
        FireballDaemon(hub.station_a, NullPTTController(), _cfg("K6PGV"), l4_codec=l4_codec) as st_a,
        FireballDaemon(hub.station_b, NullPTTController(), _cfg("N6DIV"), l4_codec=l4_codec) as st_b,
    ):
        ok_con = st_a.connect("N6DIV", wait=True, timeout_s=30.0)
        if not ok_con:
            return None
        wire_n = st_a.send_data(payload)
        ok_tx = st_a.wait_tx_drained(timeout_s=120.0)
        rx = st_b.recv_data(timeout_s=90.0)
        st_a.disconnect(wait=True, timeout_s=15.0)
        if not (ok_tx and rx == payload):
            return None
        return st_a.metrics, wire_n


def main() -> None:
    l4 = load_default_l4_codec(ROOT / "models")
    rng = np.random.default_rng(2026)

    print("=" * 116)
    print("FIREBALL LIVE DAEMON WHOLE-SESSION BENCHMARK (48 kHz Real Passband Audio, Blind RX, Connect -> Disc)")
    print("=" * 116)
    print(
        f"{'Mode':<16} | {'SNR2500':>7} | {'Payload':>7} | {'Wire':>7} | {'L4':>5} | {'MCS':>7} | "
        f"{'AirTime':>7} | {'Raw Net':>11} | {'Eff Net':>11}"
    )
    print("-" * 116)

    # 1. Raw binary whole-session sweep (direct apples-to-apples vs Winlink wgn-report raw/incompressible)
    raw_cases = [
        ("awgn/raw", "awgn", -5.0, rng.bytes(512), None, 2, None),
        ("awgn/raw", "awgn", 0.0, rng.bytes(3072), None, 5, None),
        ("awgn/raw", "awgn", 5.0, rng.bytes(8192), None, 5, None),
        ("awgn/raw", "awgn", 10.0, rng.bytes(15360), None, 5, None),
        ("awgn/raw", "awgn", 15.0, rng.bytes(20480), None, 5, None),
        ("awgn/raw", "awgn", 20.0, rng.bytes(24576), None, 5, None),
        ("moderate/raw", "moderate", 8.0, rng.bytes(5120), None, 5, 3),
        # 2. Full 4-layer pure-INT8 HF-RWKV L4 end-to-end over 48 kHz real audio
        ("awgn/L4-RWKV", "awgn", 5.0, _make_realistic_text_payload(1024), l4, 1, None),
        ("awgn/L4-RWKV", "awgn", 15.0, _make_realistic_text_payload(1536), l4, 1, None),
    ]
    for label, ch, snr, pay, codec, bsf, fmcs in raw_cases:
        res = run_point(snr, pay, codec, channel=ch, burst_sf=bsf, fixed_mcs=fmcs)
        if res is None:
            print(f"{label:<16} | {snr:>+5.1f}dB | {len(pay):>6}B | FAILED")
            continue
        m, wire_n = res
        mcs_str = ",".join(str(x) for x in sorted(set(m.mcs_history)))
        ratio = len(pay) / max(wire_n, 1)
        print(
            f"{label:<16} | {snr:>+5.1f}dB | {len(pay):>6}B | {wire_n:>6}B | {ratio:>4.2f}x | {mcs_str:>7} | "
            f"{m.total_air_s:>6.1f}s | {m.tx_raw_air_bps:>8.0f} bps | {m.tx_effective_air_bps:>8.0f} bps"
        )
    print("=" * 116)


if __name__ == "__main__":
    main()
