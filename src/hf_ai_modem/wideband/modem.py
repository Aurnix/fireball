"""Experimental complex-baseband OFDM packet format for simulated wider channels."""

from __future__ import annotations

from binascii import crc_hqx
from dataclasses import dataclass
from functools import lru_cache
import struct
import zlib

import numpy as np

from . import coding


@dataclass(frozen=True)
class Profile:
    name: str
    occupied_hz: int

    @property
    def sample_rate_hz(self) -> int:
        return self.occupied_hz * FFT // ACTIVE


@dataclass(frozen=True)
class Mode:
    modulation: str
    bits: int
    rate: str


@dataclass(frozen=True)
class Reception:
    payload: bytes | None = None
    sync_ok: bool = False
    header_ok: bool = False
    estimated_cfo_hz: float | None = None
    mode: str | None = None
    error: str = ""

    @property
    def crc_ok(self) -> bool:
        return self.payload is not None


FFT = 256
CP = 16
SYMBOL = FFT + CP
ACTIVE = 200
PILOTS = 8
DATA = ACTIVE - PILOTS
PREFIX_SYMBOLS = 4
MAX_PAYLOAD = 65536
PROFILES = {name: Profile(name, hz) for name, hz in (
    ("25k", 25000), ("100k", 100000), ("250k", 250000), ("500k", 500000),
    ("1m", 1000000), ("2m", 2000000),
)}
MODES = {
    "qpsk": Mode("QPSK", 2, "1/2"),
    "16qam": Mode("16-QAM", 4, "3/4"),
    "64qam": Mode("64-QAM", 6, "5/6"),
}
_HEADER = struct.Struct("!2sBBI")
_HEADER_BITS = (_HEADER.size + 2) * 8
_BINS = np.r_[np.arange(-100, 0), np.arange(1, 101)]
_PILOT = np.isin(np.abs(_BINS), [12, 37, 62, 87])
_PILOT_SIGNS = np.array([1, -1, 1, 1, -1, 1, -1, -1], dtype=np.float32)
_LAG = 32


def _ofdm(carriers: np.ndarray) -> np.ndarray:
    """Map active tones to bins, transform and prepend a cyclic prefix to each symbol."""
    spectrum = np.zeros((len(carriers), FFT), dtype=np.complex64)
    spectrum[:, _BINS] = carriers
    time = np.fft.ifft(spectrum, axis=1, norm="ortho").astype(np.complex64)
    return np.concatenate((time[:, -CP:], time), axis=1)


def _make_training() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.Generator(np.random.PCG64(0x574231))
    # Only every eighth bin is populated in the acquisition symbol. Its
    # waveform repeats after 32 samples even with an unknown channel.
    short = np.zeros(ACTIVE, dtype=np.complex64)
    mask = _BINS % (FFT // _LAG) == 0
    short[mask] = rng.choice([-1, 1], mask.sum()) * np.sqrt(ACTIVE / mask.sum())
    long = rng.choice([-1, 1], ACTIVE).astype(np.complex64)
    return _ofdm(np.stack((short, long, long))), long


_TRAINING, _TRAIN_TONES = _make_training()
# Least-squares channel model with delay spread constrained by the cyclic prefix.
_BASIS = np.exp(-2j * np.pi * _BINS[:, None] * np.arange(CP) / FFT)
_FIT = np.linalg.pinv(_BASIS)


@lru_cache(maxsize=3)
def _alphabet(bits: int) -> tuple[np.ndarray, np.ndarray]:
    axis = bits // 2
    n = 1 << axis
    positions = np.arange(n)
    gray = positions ^ (positions >> 1)
    levels = ((2 * positions - n + 1) / np.sqrt(2 * (n * n - 1) / 3)).astype(np.float32)
    labels = ((positions[:, None] >> np.arange(axis - 1, -1, -1)) & 1).astype(bool)
    return levels[np.argsort(gray)], labels


def _map(bits: np.ndarray, mode: Mode) -> np.ndarray:
    levels, _ = _alphabet(mode.bits)
    axis = mode.bits // 2
    indices = bits.reshape(-1, 2, axis) @ (1 << np.arange(axis - 1, -1, -1))
    return (levels[indices[:, 0]] + 1j * levels[indices[:, 1]]).astype(np.complex64)


def _soft(symbols: np.ndarray, reliability: np.ndarray, mode: Mode) -> np.ndarray:
    """Max-log bit metrics on Gray I and Q axes weighted by channel gain."""
    levels, labels = _alphabet(mode.bits)
    axes = np.stack((symbols.real, symbols.imag), axis=1).astype(np.float32)
    distance = (axes[:, :, None] - levels) ** 2
    soft = np.empty((len(symbols), 2, mode.bits // 2), dtype=np.float32)
    for j, ones in enumerate(labels.T):
        delta = distance[:, :, ones].min(axis=2) - distance[:, :, ~ones].min(axis=2)
        soft[:, :, j] = delta * reliability[:, None]
    return soft.ravel()


def _order(n: int) -> np.ndarray:
    """Deterministically spread coded bits across tones and OFDM symbols."""
    return np.random.Generator(np.random.PCG64(0x5742 ^ n)).permutation(n)


def _mask(n: int) -> np.ndarray:
    """Whiten coded bits and filler alike so repeated bytes do not align every carrier."""
    rng = np.random.Generator(np.random.PCG64(0x57424D ^ n))
    return rng.integers(0, 2, n, dtype=np.uint8)


def _bits(raw: bytes) -> np.ndarray:
    return np.unpackbits(np.frombuffer(raw, dtype=np.uint8))


def _header(profile: str, mode: str, size: int) -> bytes:
    body = _HEADER.pack(b"W1", tuple(PROFILES).index(profile), tuple(MODES).index(mode), size)
    return body + struct.pack("!H", crc_hqx(body, 0xFFFF))


def transmit(payload: bytes, profile: str, mode: str) -> np.ndarray:
    """Return the complete one-way packet, including synchronization and protected header."""
    if not isinstance(payload, bytes) or not 1 <= len(payload) <= MAX_PAYLOAD:
        raise ValueError(f"Expected 1..{MAX_PAYLOAD} payload bytes")
    if profile not in PROFILES or mode not in MODES:
        raise ValueError("Unknown profile or modulation")
    spec = MODES[mode]
    header = _header(profile, mode, len(payload))
    header_code = coding.encode(_bits(header), "1/2")
    protected = payload + struct.pack("!I", zlib.crc32(header + payload))
    coded = coding.encode(_bits(protected), spec.rate)
    filler = (-len(coded)) % (DATA * spec.bits)
    bits = np.pad(coded[_order(len(coded))], (0, filler)) ^ _mask(len(coded) + filler)
    mapped = _map(bits, spec).reshape(-1, DATA)
    grid = np.empty((len(mapped) + 1, ACTIVE), dtype=np.complex64)
    grid[:, _PILOT] = _PILOT_SIGNS
    header_field = np.pad(header_code, (0, DATA - len(header_code))) ^ _mask(DATA)
    grid[0, ~_PILOT] = 1.0 - 2.0 * header_field
    grid[1:, ~_PILOT] = mapped
    return np.concatenate((_TRAINING, _ofdm(grid))).ravel()


def _sync(iq: np.ndarray) -> tuple[int, float] | None:
    """Estimate FFT origin and radians per sample without the injected offset or delay."""
    search = iq[:6 * SYMBOL].astype(np.complex128)
    if len(search) < 3 * SYMBOL:
        return None

    def moving_sum(x):
        cum = np.r_[0, np.cumsum(x)]
        width = FFT - _LAG
        return cum[width:] - cum[:-width]

    a, b = search[:-_LAG], search[_LAG:]
    cross = moving_sum(a.conj() * b)
    energy = moving_sum((np.abs(a) ** 2 + np.abs(b) ** 2) / 2)
    metric = np.abs(cross) / np.maximum(energy, 1e-15)
    detection = int(metric.argmax())
    if metric[detection] < 0.30:
        return None
    coarse = float(np.angle(cross[detection]) / _LAG)
    # Find the first long training symbol after the periodic acquisition field.
    guess = detection + SYMBOL
    lo, hi = max(0, guess - 64), min(len(iq), guess + 64 + FFT)
    if hi - lo < FFT:
        return None
    rx = iq[lo:hi] * np.exp(-1j * coarse * np.arange(lo, hi))
    match = np.abs(np.correlate(rx, _TRAINING[1, CP:], mode="valid"))
    start = lo + int(match.argmax()) - 2  # leave two samples of timing margin inside the CP
    if start < 0 or start + 2 * SYMBOL + FFT > len(iq):
        return None
    pair = np.vdot(iq[start:start + FFT], iq[start + SYMBOL:start + SYMBOL + FFT])
    residual = np.angle(pair * np.exp(-1j * coarse * SYMBOL)) / SYMBOL
    return start, float(coarse + residual)


def _fft(iq: np.ndarray, offset: int, count: int) -> np.ndarray:
    windows = np.lib.stride_tricks.sliding_window_view(iq[offset:], FFT)[::SYMBOL][:count]
    return np.fft.fft(windows, axis=1, norm="ortho")[:, _BINS]


def _equalize(freq: np.ndarray, channel: np.ndarray) -> np.ndarray:
    # Per-symbol common phase from pilots tracks accumulated residual carrier error.
    expected = channel[_PILOT] * _PILOT_SIGNS
    phase = np.angle((freq[:, _PILOT] * expected.conj()).sum(axis=1))
    h = channel[~_PILOT]
    weights = h.conj() / np.maximum(np.abs(h) ** 2, 1e-10)
    return freq[:, ~_PILOT] * weights * np.exp(-1j * phase[:, None])


def receive(iq: np.ndarray, profile: str) -> Reception:
    """Blind receiver. Only the tuned sample-rate profile is supplied by the caller."""
    if profile not in PROFILES:
        raise ValueError("Unknown profile")
    if iq.ndim != 1 or not np.isfinite(iq).all():
        return Reception(error="invalid_iq")
    sync = _sync(iq)
    if sync is None:
        return Reception(error="sync")
    start, omega = sync
    cfo = omega * PROFILES[profile].sample_rate_hz / (2 * np.pi)
    corrected = iq * np.exp(-1j * omega * np.arange(len(iq)))
    training = _fft(corrected, start, 3)
    response = training[:2].mean(axis=0) / _TRAIN_TONES
    channel = _BASIS @ (_FIT @ response)
    gains = np.abs(channel[~_PILOT]) ** 2
    obs = _equalize(training[2:], channel)[0].real * gains * (1.0 - 2.0 * _mask(DATA))
    header_llrs = obs[:coding.coded_size(_HEADER_BITS, "1/2")]
    header = np.packbits(coding.decode(header_llrs, _HEADER_BITS, "1/2")).tobytes()
    magic, profile_id, mode_id, size = _HEADER.unpack_from(header)
    if (magic != b"W1" or profile_id != tuple(PROFILES).index(profile)
            or mode_id >= len(MODES) or not 1 <= size <= MAX_PAYLOAD
            or crc_hqx(header[:-2], 0xFFFF) != int.from_bytes(header[-2:], "big")):
        return Reception(sync_ok=True, estimated_cfo_hz=cfo, error="header")

    mode = tuple(MODES)[mode_id]
    spec = MODES[mode]
    bits = (size + 4) * 8
    coded = coding.coded_size(bits, spec.rate)
    count = (coded + DATA * spec.bits - 1) // (DATA * spec.bits)
    offset = start + 3 * SYMBOL
    if offset + (count - 1) * SYMBOL + FFT > len(iq):
        return Reception(None, True, True, cfo, mode, "truncated")
    syms = _equalize(_fft(corrected, offset, count), channel)
    metrics = _soft(syms.ravel(), np.tile(gains, count), spec)
    metrics *= 1.0 - 2.0 * _mask(len(metrics))
    llrs = np.empty(coded, dtype=np.float32)
    llrs[_order(coded)] = metrics[:coded]
    recovered = np.packbits(coding.decode(llrs, bits, spec.rate)).tobytes()
    data, checksum = recovered[:-4], int.from_bytes(recovered[-4:], "big")
    if zlib.crc32(header + data) != checksum:
        return Reception(None, True, True, cfo, mode, "crc")
    return Reception(data, True, True, cfo, mode)
