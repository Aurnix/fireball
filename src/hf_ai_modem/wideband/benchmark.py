"""Deterministic complex-baseband trials. No radio, sockets, or wall-time rate estimates."""

from __future__ import annotations

from math import isfinite
import zlib

import numpy as np

from .modem import (
    CP, DATA, FFT, MAX_PAYLOAD, MODES, PILOTS, PREFIX_SYMBOLS, PROFILES, SYMBOL,
    Profile, receive, transmit,
)


SCHEMA = "fireball.wideband.v1"
MAX_ROWS = 48


def _select_mode(snr_db: float, channel: str) -> str:
    # Benchmark policy uses the requested channel setting, never RX outcomes.
    high, medium = (24, 16) if channel == "multipath" else (22, 15)
    return "64qam" if snr_db >= high else "16qam" if snr_db >= medium else "qpsk"


def _channel(
    tx: np.ndarray, profile: Profile, snr_db: float, channel: str, cfo_hz: float, seed: int
) -> tuple[np.ndarray, float]:
    # Keep channel draws independent of the generated payload sequence.
    rng = np.random.Generator(np.random.PCG64([seed, 0x574243]))
    if channel == "multipath":
        impulse = np.zeros(9, dtype=np.complex64)
        impulse[[0, 3, 8]] = [1, 0.35 * np.exp(0.5j), 0.20 * np.exp(-1j)]
        signal = np.convolve(tx, impulse)
    else:
        signal = tx
    power = float(np.mean(np.abs(signal) ** 2))
    # Reference SNR to the nominal active-tone bandwidth. Complex white
    # noise spans the full sample rate, including the unused guard tones.
    ratio = profile.sample_rate_hz / profile.occupied_hz
    variance = power * ratio * 10 ** (-snr_db / 10)
    iq = np.pad(signal, (rng.integers(48, 3 * SYMBOL), 64))
    phase = rng.uniform(-np.pi, np.pi)
    omega = 2 * np.pi * cfo_hz / profile.sample_rate_hz
    iq *= np.exp(1j * (phase + omega * np.arange(len(iq))))
    noise = (rng.normal(size=len(iq)) + 1j * rng.normal(size=len(iq))) * np.sqrt(variance / 2)
    iq += noise
    measured = 10 * np.log10(power * ratio / np.mean(np.abs(noise) ** 2))
    return iq, float(measured)


def _occupied_99(tx: np.ndarray, sample_rate: int) -> int:
    """Approximate symmetric 99%-power width from a bounded baseband periodogram."""
    n = 16384
    power = np.abs(np.fft.fft(tx, n=n)) ** 2
    radial = power[:n // 2 + 1].copy()
    radial[1:-1] += power[:n // 2:-1]
    edge = int(np.searchsorted(np.cumsum(radial), 0.99 * power.sum()))
    return round(2 * edge * sample_rate / n)


def _validate(
    payload: bytes, profiles: tuple[str, ...], snrs: tuple[float, ...], mode: str,
    channel: str, cfo_hz: float, seed: int,
) -> None:
    if not isinstance(payload, bytes) or not 1 <= len(payload) <= MAX_PAYLOAD:
        raise ValueError(f"Expected 1..{MAX_PAYLOAD} payload bytes")
    if not profiles or any(p not in PROFILES for p in profiles):
        raise ValueError("Choose profiles from " + ", ".join(PROFILES))
    if not snrs or any(not isfinite(s) or not -60 <= s <= 80 for s in snrs):
        raise ValueError("Choose finite SNR values in -60..80 dB")
    if len(profiles) * len(snrs) > MAX_ROWS:
        raise ValueError(f"At most {MAX_ROWS} profile/SNR pairs per run")
    if mode != "auto" and mode not in MODES:
        raise ValueError("Choose auto, qpsk, 16qam or 64qam")
    if channel not in ("awgn", "multipath"):
        raise ValueError("Choose awgn or multipath")
    if type(seed) is not int or not 0 <= seed <= 0xFFFFFFFF:
        raise ValueError("Choose a 32-bit unsigned seed")
    if not isfinite(cfo_hz) or any(abs(cfo_hz) >= PROFILES[p].sample_rate_hz / 2 for p in profiles):
        raise ValueError("Carrier offset must be below half the sample rate for every profile")


def _trial(payload: bytes, name: str, snr_db: float, mode: str, channel: str, cfo_hz: float, seed: int):
    profile = PROFILES[name]
    fs = profile.sample_rate_hz
    chosen = _select_mode(snr_db, channel) if mode == "auto" else mode
    spec = MODES[chosen]
    tx = transmit(payload, name, chosen)
    rx, measured = _channel(tx, profile, snr_db, channel, cfo_hz, seed)
    received = receive(rx, name)
    verified = received.crc_ok and received.payload == payload
    duration = len(tx) / fs
    bits = len(payload) * 8
    gross_bps = profile.occupied_hz * spec.bits
    net = bits / duration if verified else 0.0
    numerator, denominator = spec.rate.split("/")
    power = np.abs(tx) ** 2
    return received, {
        "papr_db": float(10 * np.log10(power.max() / power.mean())),
        "profile": name, "sample_rate_hz": fs, "occupied_hz": profile.occupied_hz,
        "occupied_99_hz": _occupied_99(tx, fs), "snr_db": snr_db, "measured_snr_db": measured,
        "channel": channel, "cfo_hz": cfo_hz, "estimated_cfo_hz": received.estimated_cfo_hz,
        "mcs": chosen, "modulation": spec.modulation, "code_rate": int(numerator) / int(denominator),
        "fft": FFT, "cp_samples": CP, "pilot_tones": PILOTS, "data_tones": DATA,
        "preamble_symbols": PREFIX_SYMBOLS - 1, "header_symbols": 1,
        "payload_symbols": len(tx) // SYMBOL - PREFIX_SYMBOLS, "samples": len(tx),
        "payload_bytes": len(payload), "seconds": duration, "gross_bps": gross_bps,
        "net_bps": net, "bytes_per_second": net / 8,
        "overhead_pct": 100 * (1 - bits / (gross_bps * duration)),
        "sync_ok": received.sync_ok, "header_ok": received.header_ok,
        "crc_ok": received.crc_ok, "verified": verified,
        "error": "" if verified else received.error or "mismatch",
    }


def benchmark(
    payload: bytes, *, profiles: tuple[str, ...] = tuple(PROFILES),
    snrs: tuple[float, ...] = (10, 20, 30), mode: str = "auto", channel: str = "awgn",
    cfo_hz: float = 0.0, seed: int = 42,
) -> dict:
    """Run one complete independent TX/RX trial for each profile and SNR pair."""
    _validate(payload, profiles, snrs, mode, channel, cfo_hz, seed)
    rows = []
    for name in profiles:
        for snr_db in snrs:
            _, stats = _trial(payload, name, snr_db, mode, channel, cfo_hz, seed)
            rows.append(stats)
    return {
        "schema": SCHEMA, "seed": seed, "payload_bytes": len(payload),
        "payload_crc32": f"{zlib.crc32(payload):08x}", "rows": rows,
    }


def loopback(
    data: bytes, sender: str, peer: str, *, profile: str = "1m", snr_db: float = 20,
    channel: str = "awgn", seed: int = 42, mode: str = "auto", cfo_hz: float = 0.0,
) -> tuple[bytes, dict]:
    """Send one simulated packet. The network layer handles addressing and return receipts."""
    from ..network.wire import callsign

    sender, peer = callsign(sender), callsign(peer)
    if sender == peer:
        raise ValueError("Wideband loopback requires two distinct stations")
    _validate(data, (profile,), (snr_db,), mode, channel, cfo_hz, seed)
    received, stats = _trial(data, profile, snr_db, mode, channel, cfo_hz, seed)
    if not stats["verified"] or received.payload is None:
        raise RuntimeError(f"Wideband packet failed verification ({stats['error']})")
    stats.update(
        sender=sender, peer=peer, wire_bytes=len(data), transport_bytes=len(data),
        seed=seed, attempts=1, chunks=1, raw_bps=stats["net_bps"],
    )
    return received.payload, stats
