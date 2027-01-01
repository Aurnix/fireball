"""Bench path: 9.6 ksps complex baseband ↔ signed PCM16 voice-band audio."""
from __future__ import annotations

from functools import lru_cache
import io
import math
import wave

import numpy as np
from scipy import signal

from . import AUDIO_FS, CENTER, FS

MAX_WAV = 16 * 1024 * 1024
DRIVE = .16
# Preserve the 300–3000 Hz channel and suppress the negative-frequency image.
_LPF = signal.firwin(601, 1560, fs=AUDIO_FS, window=("kaiser", 8.0))
_NFFT = 8192


@lru_cache(maxsize=1)
def _oscillator() -> np.ndarray:
    return np.exp(2j*np.pi*CENTER*np.arange(AUDIO_FS)/AUDIO_FS).astype(np.complex64)


def _carrier(length: int) -> np.ndarray:
    return np.tile(_oscillator(), (length + AUDIO_FS - 1)//AUDIO_FS)[:length]


def to_pcm(iq: np.ndarray, gain: float = DRIVE) -> np.ndarray:
    """Single fixed drive for all frames in a burst. No per-frame leveling."""
    up = signal.resample_poly(iq, AUDIO_FS//FS, 1, window=_LPF)
    audio = (up * _carrier(len(up))).real * gain
    return np.rint(np.clip(audio * 32768, -32768, 32767)).astype("<i2")


def from_pcm(pcm: np.ndarray, rate: int = AUDIO_FS) -> np.ndarray:
    """Zero-delay FIR conversion. Neither time nor gain information is needed."""
    x = pcm.astype(np.float32) / 32768
    if rate == 44100:
        x = signal.resample_poly(x, 160, 147)
    elif rate != AUDIO_FS:
        raise ValueError("Expected 44.1 or 48 kHz audio")
    mixed = x * (2 * _carrier(len(x)).conj())
    return signal.resample_poly(mixed, 1, AUDIO_FS//FS, window=_LPF).astype(np.complex64)


def wav_bytes(pcm: np.ndarray) -> bytes:
    if pcm.ndim != 1:
        raise ValueError("Expected mono PCM output")
    b = io.BytesIO()
    with wave.open(b, "wb") as f:
        f.setparams((1, 2, AUDIO_FS, 0, "NONE", "not compressed"))
        f.writeframes(pcm.astype("<i2", copy=False).tobytes())
    return b.getvalue()


def parse_wav(raw: bytes) -> tuple[np.ndarray, int]:
    """Accept only bounded PCM captures. Keep stereo channels independent."""
    if not 44 <= len(raw) <= MAX_WAV or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError("Expected a PCM WAV file up to 16 MiB")
    if int.from_bytes(raw[4:8], "little") + 8 > len(raw):
        raise ValueError("Truncated WAV")
    try:
        with wave.open(io.BytesIO(raw), "rb") as f:
            rate, count, width = f.getframerate(), f.getnframes(), f.getnchannels()
            if (width not in (1, 2) or f.getsampwidth() != 2 or rate not in (44100, AUDIO_FS)
                    or f.getcomptype() != "NONE" or not rate <= count <= 120 * rate):
                raise ValueError("Use 1–120 s of mono or stereo PCM16 at 44.1 or 48 kHz")
            data = f.readframes(count + 1)
            if len(data) != count * width * 2:
                raise ValueError("Incomplete audio samples")
    except (EOFError, wave.Error, OverflowError, RuntimeError) as exc:
        raise ValueError("Invalid PCM WAV file") from exc
    return np.frombuffer(data, dtype="<i2").reshape(-1, width), rate


def _db(amplitude: float) -> float:
    return 20*math.log10(max(1e-6, amplitude))


class Levels:
    """Sample-weighted drive levels and equal-tail 99% audio power bandwidth."""

    def __init__(self, rate: int = AUDIO_FS):
        self.rate = rate
        self.energy = 0.
        self.samples = self.clipped = 0
        self.peak = 0.
        self.psd = np.zeros(_NFFT//2 + 1)

    def add(self, pcm: np.ndarray) -> None:
        if pcm.ndim != 1 or not pcm.size:
            raise ValueError("Expected nonempty mono PCM")
        x = pcm.astype(np.float64) / 32768
        self.samples += len(x)
        self.clipped += int(np.count_nonzero((pcm == 32767) | (pcm == -32768)))
        self.peak = max(self.peak, float(np.max(np.abs(x))))
        self.energy += float(np.sum(x*x))
        # Batch the periodograms so 120 s stereo WAVs have bounded scratch space.
        for start in range(0, len(x), _NFFT * 32):
            part = x[start:start+_NFFT*32]
            if len(part) < _NFFT:
                part = np.pad(part, (0, _NFFT - len(part)))
            _, p = signal.welch(part, self.rate, window="hann", nperseg=_NFFT, detrend=False)
            self.psd += p * len(part)

    def report(self) -> dict:
        if not self.samples:
            raise ValueError("No audio was measured")
        power = np.cumsum(self.psd)
        lo, hi = np.searchsorted(power, power[-1]*np.array([.005, .995]))
        rms = math.sqrt(self.energy / self.samples)
        freq = np.fft.rfftfreq(_NFFT, 1/self.rate)
        outside = self.psd[np.abs(freq - CENTER) > 1350].sum()
        leakage = 10*math.log10(max(1e-15, outside/power[-1])) if power[-1] else None
        return dict(peak_dbfs=_db(self.peak), rms_dbfs=_db(rms),
                    papr_db=_db(self.peak)-_db(rms), clip_pct=100*self.clipped/self.samples,
                    occupied_low_hz=float(freq[lo]), occupied_high_hz=float(freq[hi]),
                    outside_db=leakage,
                    occupied_99_hz=float(hi-lo) * self.rate / _NFFT)
