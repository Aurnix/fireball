"""Generate or measure a six-second calibration WAV without opening audio devices."""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage, signal

from . import AUDIO_FS, FS, audio


SCHEMA = "fireball.hfbench.calibration.v1"
_FREQ = np.arange(300, 3001, 100)
_AMPLITUDE = .026
_DURATION = 6
_RATIO_CAP = 90.


def _marker(rate: int, up: bool) -> np.ndarray:
    # 250 ms linear sweeps with 10 ms raised-cosine edges.
    t = np.arange(rate // 4) / rate
    f0, slope = (450, 9600) if up else (2850, -9600)
    return np.exp(2j*np.pi*t*(f0 + slope*t/2)) * signal.windows.tukey(len(t), .08)


def generate() -> bytes:
    """Two opposing chirps bracket a four-second equal-amplitude tone comb."""
    x = np.zeros(_DURATION * AUDIO_FS)
    for start, up in ((AUDIO_FS//2, True), (21*AUDIO_FS//4, False)):
        x[start:start + AUDIO_FS//4] = .135 * _marker(AUDIO_FS, up).real
    # Quadratic phases reduce coincident peaks. Synthesize one 10 ms period.
    t = np.arange(AUDIO_FS//100) / AUDIO_FS
    k = np.arange(len(_FREQ))
    phase = -np.pi*k*(k-1)/len(k)
    period = np.cos(2*np.pi*t[:, None]*_FREQ + phase).sum(axis=1)
    x[AUDIO_FS:-AUDIO_FS] = _AMPLITUDE * np.tile(period, 400) * signal.windows.tukey(4*AUDIO_FS, .01)
    return audio.wav_bytes(np.rint(32768*x).astype("<i2"))


def _locate(x: np.ndarray) -> tuple[int, float, float] | None:
    """Find a chirp pair. Their opposite timing shifts give a coarse carrier error."""
    n, gap, slack = FS//4, 19*FS//4, round(.015*FS)
    if len(x) < n + gap - slack:
        return None
    energy = np.concatenate(([0.], np.cumsum(x*x)))
    norm = np.sqrt(np.maximum(energy[n:] - energy[:-n], 1e-12))

    def scores(up):
        ref = _marker(FS, up)
        z = signal.oaconvolve(x, ref[::-1].conj(), mode="valid")
        return np.sqrt(2) * np.abs(z) / (np.linalg.norm(ref)*norm)

    up, down = scores(True), scores(False)
    best = ndimage.maximum_filter1d(np.pad(down, (0, slack)), 2*slack+1, mode="constant")[gap:]
    first = int(np.argmax(np.minimum(up[:len(best)], best)))
    lo = first + gap - slack
    last = lo + int(np.argmax(down[lo:lo+2*slack+1]))
    lock = float(min(up[first], down[last]))
    if lock < .18:
        return None
    center = (first + last + n)//2
    return center, lock, (last - first - gap) * 9600 / (2*FS)


def _offsets(x: np.ndarray, coarse: float) -> tuple[float, float, int] | None:
    """Fit frequency error versus tone frequency using successive 40 ms spectra."""
    n = FS//25
    blocks = (x * np.exp(-2j*np.pi*coarse*np.arange(len(x))/FS)).reshape(-1, n)
    win = np.hanning(n)
    tones = np.fft.fft(blocks * win, axis=1)[:, _FREQ//25]
    time = np.arange(len(tones)) / 25
    time -= time.mean()
    residual = time @ np.unwrap(np.angle(tones), axis=0) / (2*np.pi*(time @ time))
    corrected = tones * np.exp(-2j*np.pi*time[:, None]*residual)
    power = (np.abs(tones)**2).mean(axis=0)
    coherence = np.abs(corrected.mean(axis=0))**2 / np.maximum(power, 1e-20)
    # Even the sidelobes of a lone carrier can have nearly perfect coherence.
    # Require appreciable tone power relative to the whole capture interval.
    keep = (coherence > .3) & (4*power/win.sum()**2 > .001*np.mean(x*x))
    # A failed phase unwrap or an unrelated tone should not steer the clock.
    for tolerance in (.3, .08, .04, None):
        if keep.sum() < 8 or np.ptp(_FREQ[keep]) < 900:
            return None
        slope, intercept = np.polyfit(_FREQ[keep], residual[keep], 1)
        if tolerance is None:
            break
        keep &= np.abs(residual - (intercept + slope*_FREQ)) <= tolerance
    if abs(slope) > .0005 or abs(intercept + coarse) > 45:
        return None
    return float(intercept + coarse), float(slope), int(keep.sum())


def _response(x: np.ndarray, cfo: float, skew: float) -> tuple[np.ndarray, float]:
    """Coherent detection at corrected frequencies, then measure in-band residual."""
    hz = (1+skew)*_FREQ + cfo
    basis = np.exp(2j*np.pi*np.arange(len(x))[:, None]/FS*hz)
    window = np.hanning(len(x))
    weights = (x*window) @ basis * (2/window.sum())
    gain = 20*np.log10(np.maximum(np.abs(weights)/_AMPLITUDE, 1e-6))
    fitted = (basis @ weights.conj()).real
    freq = np.fft.rfftfreq(len(x), 1/FS)

    def power(samples):
        bins = np.fft.rfft(samples*window)
        return np.sum(np.abs(bins[(freq >= 250) & (freq <= 3050)])**2)

    ratio = power(fitted) / max(power(x - fitted), 1e-20)
    # A digitally repeated period can yield a vanishing in-band residual.
    # Do not imply that this measures an arbitrarily high analog SNR.
    return gain, min(_RATIO_CAP, float(10*np.log10(max(ratio, 1e-12))))


def _measure(pcm: np.ndarray, rate: int) -> dict | None:
    x = signal.resample_poly(pcm.astype(float)/32768, FS, rate, window=("kaiser", 9.))
    pair = _locate(x)
    if pair is None:
        return None
    center, lock, coarse = pair
    steady = x[center-18*FS//10:center+18*FS//10]
    offsets = _offsets(steady, coarse)
    if offsets is None:
        return None
    cfo, skew, tracked = offsets
    gain, ratio = _response(steady, cfo, skew)
    reference = float(np.median(gain[6:-6]))  # 900–2400 Hz
    delta = gain - reference
    start = center/FS - 2.5/(1+skew)
    active = pcm[max(0, round(start*rate)):round((center/FS + 2.5/(1+skew))*rate)]
    clips = int(np.count_nonzero((active == -32768) | (active == 32767)))
    peak = audio._db(float(np.max(np.abs(active.astype(float))))/32768)
    rms = audio._db(float(np.sqrt(np.mean(steady**2))))
    notes = []
    if clips:
        notes.append("Samples reached full scale. Reduce gain and repeat.")
    elif peak > -6:
        notes.append("Less than 6 dB of headroom. Data bursts may clip. Reduce gain.")
    if rms < -40:
        notes.append("Low receive level. Check input selection and recording gain.")
    if abs(cfo) > 15:
        notes.append("Large common frequency error. Check tuning and frequency references.")
    if abs(skew) > 50e-6:
        notes.append("Large sample-rate error. Check audio rates and resampling.")
    if np.ptp(delta) > 6:
        notes.append("Passband varies by more than 6 dB. Check audio filters or repeat on a stable path.")
    if tracked < 24 or ratio < 25 or lock < .35:
        notes.append("Weak or unstable fit. Noise, fading or distortion may bias the estimates.")
    return dict(
        first_marker_s=start, marker_score=lock, carrier_hz=cfo, clock_ppm=skew*1e6,
        tracked_tones=tracked, tone_to_residual_db=ratio, peak_dbfs=peak, rms_dbfs=rms,
        clipped_samples=clips, midband_gain_db=reference, ripple_db=float(np.ptp(delta)),
        weakest_hz=int(_FREQ[delta.argmin()]), guidance=notes,
        response=[dict(hz=int(hz), relative_db=float(db)) for hz, db in zip(_FREQ, delta)],
    )


def analyze(raw: bytes) -> dict:
    """Measure each channel independently. Prefer a clean fit without rail hits."""
    channels, rate = audio.parse_wav(raw)
    reports = []
    for i, pcm in enumerate(channels.T):
        result = _measure(pcm, rate)
        if result is not None:
            reports.append(dict(input_channel=i+1, **result))
    if not reports:
        raise ValueError("Calibration not found. Capture both chirps and the full tone interval. "
                         "Check tuning, input level and sideband.")
    best = max(reports, key=lambda r: (
        not r["clipped_samples"], r["tracked_tones"] >= 24, r["tone_to_residual_db"],
    ))
    return dict(schema=SCHEMA, operation="analyze", input_rate_hz=rate, **best)


def _text(r):
    cap = ">=" if r["tone_to_residual_db"] == _RATIO_CAP else ""
    rows = [
        f"Calibration on channel {r['input_channel']} | first marker at {r['first_marker_s']:.3f} s",
        f"Common offset {r['carrier_hz']:+.2f} Hz | clock {r['clock_ppm']:+.1f} ppm",
        f"Peak {r['peak_dbfs']:.1f} dBFS | RMS {r['rms_dbfs']:.1f} dBFS | {r['clipped_samples']} rail samples",
        f"Tracked {r['tracked_tones']}/28 tones | tones over residual {cap}{r['tone_to_residual_db']:.1f} dB",
        f"Midband gain {r['midband_gain_db']:+.1f} dB | ripple {r['ripple_db']:.1f} dB | "
        f"weakest at {r['weakest_hz']} Hz",
        "Audio response in dB relative to the 900-2400 Hz median",
    ]
    for start in range(0, len(_FREQ), 7):
        rows.append("   ".join(f"{v['hz']:4d} {v['relative_db']:+5.1f}" for v in r["response"][start:start+7]))
    rows.extend("- " + msg for msg in r["guidance"])
    return "\n".join(rows)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    gen = sub.add_parser("generate")
    gen.add_argument("--output", type=Path, help="New WAV. Omit with --json for inline wav_b64.")
    read = sub.add_parser("analyze")
    read.add_argument("--input", type=Path, help="Received WAV. Omit with --json to read WAV on stdin.")
    for cmd in (gen, read):
        cmd.add_argument("--json", action="store_true")
    opts = parser.parse_args(argv)
    try:
        if opts.operation == "generate":
            raw = generate()
            result = dict(schema=SCHEMA, operation="generate", seconds=_DURATION, sample_rate_hz=AUDIO_FS)
            if opts.output is not None:
                if opts.output.suffix.lower() != ".wav":
                    raise ValueError("Choose a new .wav output file.")
                with opts.output.open("xb") as f:
                    f.write(raw)
                result["output"] = str(opts.output)
            elif opts.json:
                result["wav_b64"] = base64.b64encode(raw).decode("ascii")
            else:
                raise ValueError("Choose --output calibration.wav or --json.")
            message = f"Created {opts.output} (6 s, 48 kHz, mono PCM16)."
        else:
            if opts.input is not None:
                with opts.input.open("rb") as f:
                    raw = f.read(audio.MAX_WAV + 1)
            elif opts.json:
                raw = sys.stdin.buffer.read(audio.MAX_WAV + 1)
            else:
                raise ValueError("Choose --input received.wav or --json with WAV data on stdin.")
            result = analyze(raw)
            message = _text(result)
        print(json.dumps(result, allow_nan=False) if opts.json else message)
        return 0
    except (OSError, ValueError) as error:
        if opts.json:
            print(json.dumps(dict(error=str(error))))
        else:
            print(f"Fireball calibration: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
