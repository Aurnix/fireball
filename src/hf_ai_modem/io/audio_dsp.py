"""Real-audio passband DSP utilities for live soundcard and radio I/O.

Converts between Fireball's fixed 9600 Hz complex baseband IQ and mono float32
transceiver voice-passband audio (nominally 300-2700 Hz centered at 1500 Hz),
plus stateful streaming DDC and FCC 47 CFR 97.119 shaped CW ID generation.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.signal import firwin, lfilter, lfilter_zi, resample_poly

from hf_ai_modem.constants import BASEBAND_FS_HZ, PASSBAND_CENTER_HZ

MAX_TX_PEAK: float = 0.90

# Standard ITU Morse table (A-Z, 0-9, and common amateur prosigns/punctuation)
_MORSE_TABLE: dict[str, str] = {
    "A": ".-",
    "B": "-...",
    "C": "-.-.",
    "D": "-..",
    "E": ".",
    "F": "..-.",
    "G": "--.",
    "H": "....",
    "I": "..",
    "J": ".---",
    "K": "-.-",
    "L": ".-..",
    "M": "--",
    "N": "-.",
    "O": "---",
    "P": ".--.",
    "Q": "--.-",
    "R": ".-.",
    "S": "...",
    "T": "-",
    "U": "..-",
    "V": "...-",
    "W": ".--",
    "X": "-..-",
    "Y": "-.--",
    "Z": "--..",
    "0": "-----",
    "1": ".----",
    "2": "..---",
    "3": "...--",
    "4": "....-",
    "5": ".....",
    "6": "-....",
    "7": "--...",
    "8": "---..",
    "9": "----.",
    "/": "-..-.",
    "?": "..--..",
    ".": ".-.-.-",
    ",": "--..--",
    "-": "-....-",
    "=": "-...-",
}


def _design_ddc_lpf(fs_audio: int, out_fs_hz: int = BASEBAND_FS_HZ) -> np.ndarray:
    """Design a linear-phase Kaiser-window lowpass FIR to reject the -2*fc image.

    At 48 kHz -> 9.6 kHz with 1500 Hz SSB center, 601 taps (6.25 ms group delay)
    stays flat past +/-1335 Hz (covering both 2.4 kHz and 2.7 kHz profiles) while
    attenuating the -2*fc image above 1665 Hz by >63 dB.
    """
    if fs_audio <= 0 or out_fs_hz <= 0:
        raise ValueError(f"Sample rates must be positive (got fs_audio={fs_audio}, out_fs_hz={out_fs_hz})")
    cutoff_hz = min(1500.0, 0.45 * float(out_fs_hz), 0.45 * float(fs_audio))
    # ~12.5 ms FIR span (odd length) scaled with fs_audio, floored at 65 taps
    numtaps = max(65, int(round(0.0125 * float(fs_audio))) | 1)
    # Keep odd tap count safely usable for low sample rates
    if numtaps % 2 == 0:
        numtaps += 1
    return firwin(numtaps, cutoff_hz, window=("kaiser", 6.0), fs=float(fs_audio)).astype(np.float64)


def _raised_cosine_ramp(length: int) -> np.ndarray:
    """Rising half-period raised-cosine window from 0.0 to 1.0."""
    if length <= 0:
        return np.zeros(0, dtype=np.float64)
    if length == 1:
        return np.array([1.0], dtype=np.float64)
    idx = np.arange(length, dtype=np.float64)
    return 0.5 * (1.0 - np.cos(np.pi * idx / float(length - 1)))


def baseband_to_passband(
    iq_9600: np.ndarray,
    *,
    fs_audio: int = 48000,
    center_hz: float = PASSBAND_CENTER_HZ,
    tx_gain: float = 0.35,
    ramp_ms: float = 5.0,
) -> np.ndarray:
    """Upsample 9600 Hz complex IQ to real float32 mono passband audio.

    Steps:
      1. Polyphase upsample from BASEBAND_FS_HZ (9600 Hz) to fs_audio.
      2. Mix to center_hz via Re(iq * exp(+j*2*pi*fc*t)).
      3. Apply raised-cosine edge ramps (ramp_ms on each edge).
      4. Scale by tx_gain with peak-safe linear normalization (never > 0.90).
    """
    iq = np.asarray(iq_9600, dtype=np.complex128).ravel()
    if iq.size == 0:
        return np.zeros(0, dtype=np.float32)
    if fs_audio <= 0:
        raise ValueError(f"fs_audio must be positive, got {fs_audio}")
    if tx_gain <= 0.0:
        return np.zeros(int(round(iq.size * fs_audio / BASEBAND_FS_HZ)), dtype=np.float32)

    g = math.gcd(int(fs_audio), BASEBAND_FS_HZ)
    up = int(fs_audio) // g
    down = BASEBAND_FS_HZ // g
    if up == 1 and down == 1:
        iq_up = iq
    else:
        iq_up = resample_poly(iq, up, down)

    t = np.arange(iq_up.size, dtype=np.float64) / float(fs_audio)
    carrier = np.exp(1j * 2.0 * np.pi * float(center_hz) * t)
    audio = np.real(iq_up * carrier)

    if ramp_ms > 0.0 and audio.size >= 2:
        n_ramp = min(audio.size // 2, int(round(float(fs_audio) * float(ramp_ms) / 1000.0)))
        if n_ramp > 0:
            win = _raised_cosine_ramp(n_ramp)
            audio[:n_ramp] *= win
            audio[-n_ramp:] *= win[::-1]

    audio *= float(tx_gain)
    peak = float(np.max(np.abs(audio)))
    if peak > MAX_TX_PEAK:
        audio *= MAX_TX_PEAK / peak

    return audio.astype(np.float32)


def passband_to_baseband(
    audio: np.ndarray,
    *,
    fs_audio: int = 48000,
    center_hz: float = PASSBAND_CENTER_HZ,
) -> np.ndarray:
    """Downconvert real passband audio at fs_audio to 9600 Hz complex64 IQ.

    Uses the exact same causal linear-phase FIR lowpass and decimation path as
    `StreamingPassbandDDC` so chunked streaming matches one-shot conversion.
    """
    x = np.asarray(audio, dtype=np.float64).ravel()
    if x.size == 0:
        return np.zeros(0, dtype=np.complex64)
    ddc = StreamingPassbandDDC(fs_audio=fs_audio, center_hz=center_hz)
    return ddc.process(x)


class StreamingPassbandDDC:
    """Stateful chunk-by-chunk passband-to-9600 Hz-IQ digital downconverter.

    Maintains exact NCO phase continuity and causal FIR filter state across
    arbitrary chunk sizes. Uses exact integer decimation for integer multiples
    of 9600 Hz (e.g. 48000 -> 9600 [factor 5], 19200 -> 9600 [factor 2]), and
    falls back to polyphase resampling (`resample_poly`) for non-integer rates.
    """

    def __init__(
        self,
        fs_audio: int = 48000,
        center_hz: float = PASSBAND_CENTER_HZ,
        *,
        out_fs_hz: int = BASEBAND_FS_HZ,
    ) -> None:
        if fs_audio <= 0 or out_fs_hz <= 0:
            raise ValueError(f"Sample rates must be positive (got fs_audio={fs_audio}, out_fs_hz={out_fs_hz})")
        self.fs_audio = int(fs_audio)
        self.center_hz = float(center_hz)
        self.out_fs_hz = int(out_fs_hz)

        self._taps = _design_ddc_lpf(self.fs_audio, self.out_fs_hz)
        self._zi_template = np.zeros(len(self._taps) - 1, dtype=np.complex128)
        self._zi = self._zi_template.copy()
        self._phase_rad: float = 0.0
        self._phase_step: float = -2.0 * np.pi * self.center_hz / float(self.fs_audio)

        if self.fs_audio % self.out_fs_hz == 0:
            self._decim: int | None = self.fs_audio // self.out_fs_hz
            self._up = 1
            self._down = self._decim
        else:
            self._decim = None
            g = math.gcd(self.out_fs_hz, self.fs_audio)
            self._up = self.out_fs_hz // g
            self._down = self.fs_audio // g

        self._decim_phase: int = 0
        self._resample_tail = np.zeros(0, dtype=np.complex128)

    @property
    def group_delay_samples(self) -> int:
        """FIR group delay in input audio samples."""
        return (len(self._taps) - 1) // 2

    def reset(self) -> None:
        """Reset NCO phase, FIR filter state, and decimation alignment."""
        self._zi = self._zi_template.copy()
        self._phase_rad = 0.0
        self._decim_phase = 0
        self._resample_tail = np.zeros(0, dtype=np.complex128)

    def process(self, audio_chunk: np.ndarray) -> np.ndarray:
        """Process one chunk of real passband audio into 9600 Hz complex64 IQ."""
        x = np.asarray(audio_chunk, dtype=np.float64).ravel()
        if x.size == 0:
            return np.zeros(0, dtype=np.complex64)

        idx = np.arange(x.size, dtype=np.float64)
        phases = self._phase_rad + self._phase_step * idx
        lo = 2.0 * np.exp(1j * phases)
        self._phase_rad = float((self._phase_rad + self._phase_step * float(x.size)) % (2.0 * np.pi))

        mixed = x * lo
        filtered, self._zi = lfilter(self._taps, 1.0, mixed, zi=self._zi)

        if self._decim is not None:
            if self._decim == 1:
                out = filtered
            else:
                out = filtered[self._decim_phase :: self._decim]
                self._decim_phase = (self._decim_phase - filtered.size) % self._decim
            return out.astype(np.complex64)

        # Non-integer rate fallback: process exact multiples of `down` with overlap
        if self._resample_tail.size > 0:
            work = np.concatenate([self._resample_tail, filtered])
        else:
            work = filtered
        n_blocks = work.size // self._down
        if n_blocks == 0:
            self._resample_tail = work.copy()
            return np.zeros(0, dtype=np.complex64)
        consume = n_blocks * self._down
        self._resample_tail = work[consume:].copy()
        out = resample_poly(work[:consume], self._up, self._down)
        return out.astype(np.complex64)

    def flush(self) -> np.ndarray:
        """Drain remaining buffered samples for non-integer resampling fallback."""
        if self._decim is not None or self._resample_tail.size == 0:
            return np.zeros(0, dtype=np.complex64)
        out = resample_poly(self._resample_tail, self._up, self._down)
        self._resample_tail = np.zeros(0, dtype=np.complex128)
        return out.astype(np.complex64)


def generate_cwid_audio(
    callsign: str,
    *,
    wpm: float = 20.0,
    tone_hz: float = 750.0,
    fs_audio: int = 48000,
    gain: float = 0.25,
) -> np.ndarray:
    """Generate standard ITU Morse CW ID audio with 5 ms raised-cosine ramps.

    Compliant with FCC 47 CFR 97.119 key-click shaping requirements. Uses PARIS
    timing (dit = 1.2 / wpm seconds, dah = 3 dits, intra-element gap = 1 dit,
    inter-character gap = 3 dits, word space = 7 dits).
    """
    text = callsign.upper().strip()
    if not text or gain <= 0.0:
        return np.zeros(0, dtype=np.float32)
    if wpm <= 0.0:
        raise ValueError(f"wpm must be positive, got {wpm}")
    if fs_audio <= 0:
        raise ValueError(f"fs_audio must be positive, got {fs_audio}")

    dit_n = max(1, int(round(float(fs_audio) * (1.2 / float(wpm)))))
    ramp_n = max(1, int(round(float(fs_audio) * 0.005)))

    # Build envelope as sequence of shaped ON pulses and silent gaps
    segments: list[np.ndarray] = []
    words = text.split()
    for w_idx, word in enumerate(words):
        valid_chars = [ch for ch in word if ch in _MORSE_TABLE]
        if not valid_chars:
            continue
        if w_idx > 0 and segments:
            segments.append(np.zeros(7 * dit_n, dtype=np.float64))
        for c_idx, ch in enumerate(valid_chars):
            if c_idx > 0:
                segments.append(np.zeros(3 * dit_n, dtype=np.float64))
            pattern = _MORSE_TABLE[ch]
            for e_idx, sym in enumerate(pattern):
                if e_idx > 0:
                    segments.append(np.zeros(dit_n, dtype=np.float64))
                on_n = dit_n if sym == "." else 3 * dit_n
                env = np.ones(on_n, dtype=np.float64)
                eff_ramp = min(ramp_n, on_n // 2)
                if eff_ramp > 0:
                    win = _raised_cosine_ramp(eff_ramp)
                    env[:eff_ramp] *= win
                    env[-eff_ramp:] *= win[::-1]
                segments.append(env)

    if not segments:
        return np.zeros(0, dtype=np.float32)

    envelope = np.concatenate(segments)
    t = np.arange(envelope.size, dtype=np.float64) / float(fs_audio)
    tone = np.sin(2.0 * np.pi * float(tone_hz) * t)
    eff_gain = min(float(gain), 1.0)
    audio = eff_gain * envelope * tone
    return audio.astype(np.float32)
