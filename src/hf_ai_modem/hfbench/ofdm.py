"""A narrow CP-OFDM test waveform, including a BPSK return bitmap.

Each frame begins with a repeated symbol for coarse frequency and timing
acquisition, then one full training symbol. No injected state, amplitude,
noise variance, sample index or frame count is passed to the receiver.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy import ndimage, signal

from . import FS, fec
from ..wideband.modem import Mode, _map, _soft

MODES = ("ofdm256", "ofdm64")
_N, _CP, _W = 392, 28, 8
_STEP = _N + _CP
_BINS = np.r_[np.arange(-52, 0), np.arange(1, 53)]
_PILOT = np.isin(np.abs(_BINS), (7, 20, 33, 46))
_QAM = {"ofdm256": Mode("256-QAM", 8, "3/4"),
        "ofdm64": Mode("64-QAM", 6, "3/4"),
        "ack": Mode("BPSK", 1, "1/2")}
_SCALE = _N / np.sqrt(len(_BINS))
_ADVANCE = 10
_COMP = np.exp(2j * np.pi * _BINS * _ADVANCE / _N)
_RAMP = np.sin((np.arange(_W) + 0.5) * np.pi / (2 * _W)) ** 2
_MASK = signal.firwin(705, 1323, fs=FS, window=("kaiser", 8.0))


def shape(iq: np.ndarray) -> np.ndarray:
    """Control envelope peaks and band-limit the entire padded burst.

    Filtering through the reserved guard preserves the tails between frames.
    No receiver or propagation model is involved in this operation.
    """
    y = iq
    for _ in range(2):
        limited = y / np.maximum(1., np.abs(y) / 2.68)
        y = signal.fftconvolve(limited, _MASK, mode="same")
    return y.astype(np.complex64)


def _rows(mode: str) -> int:
    if mode not in _QAM:
        raise ValueError("Unknown HF mode")
    return 4 if mode == "ack" else 27


def _code(mode: str) -> fec.Code:
    return fec.build(_rows(mode) * 96 * _QAM[mode].bits, ack=mode == "ack")


def capacity(mode: str) -> int:
    return _code(mode).capacity


def samples(mode: str) -> int:
    return (_rows(mode) + 2) * _STEP + _W


def _symbols(grid: np.ndarray) -> np.ndarray:
    freq = np.zeros((len(grid), _N), np.complex128)
    freq[:, _BINS] = grid
    return np.fft.ifft(freq, axis=1) * _SCALE


@lru_cache(maxsize=3)
def _known(mode: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Separate acquisition words for each format prevent cross-mode locks.
    rng = np.random.Generator(np.random.PCG64(0xF270 + _QAM[mode].bits))
    training = rng.choice([-1., 1.], (2, len(_BINS)))
    training[0, _BINS % 2 != 0] = 0
    training[0] *= np.sqrt(2)
    pilots = rng.choice([-1., 1.], (_rows(mode), 8))
    template = _symbols(training[:1])[0, :_N//2]
    return training, pilots, template


def encode(payload: bytes, mode: str) -> np.ndarray:
    """One exact-size frame, at 9600 complex samples per second."""
    bits = _code(mode).encode(payload)
    training, pilots, _ = _known(mode)
    grid = np.empty((_rows(mode) + 2, len(_BINS)), dtype=np.complex128)
    grid[:2] = training
    grid[2:, _PILOT] = pilots
    values = 1.0 - 2.0 * bits if mode == "ack" else _map(bits, _QAM[mode])
    grid[2:, ~_PILOT] = values.reshape(-1, 96)
    # Cyclic suffix overlaps the next prefix. The last 20 samples of the
    # prefix are unaffected by the taper.
    body = _symbols(grid)
    frames = np.concatenate((body[:, -_CP:], body), axis=1)
    frames[:, :_W] *= _RAMP
    tails = body[:, :_W] * (1.0 - _RAMP)
    frames[1:, :_W] += tails[:-1]
    return np.r_[frames.ravel(), tails[-1]].astype(np.complex64)


@lru_cache(maxsize=3)
def _references(mode: str) -> tuple[tuple[int, np.ndarray], ...]:
    ref = _known(mode)[2]
    t = np.arange(len(ref)) / FS
    return tuple((f, ref * np.exp(2j*np.pi*f*t)) for f in (0, -32, 32, -64, 64))


def _acquire(x: np.ndarray, mode: str, *, partials: bool = False) -> list[tuple[int, float]]:
    """Use parallel carrier hypotheses to unwrap the 49 Hz repetition ambiguity."""
    half = _N // 2
    if len(x) < (_N + _CP if partials else samples(mode) - _CP):
        return []
    ref = _known(mode)[2]
    power = np.r_[0., np.cumsum(np.abs(x)**2, dtype=np.float64)]
    energy = (power[_N:] - power[:-_N]) * np.vdot(ref, ref).real
    energy = np.maximum(energy, max(1e-12, energy.max()*1e-8))
    metric = np.zeros_like(energy)
    freq = np.zeros_like(energy)
    step = 2*np.pi*half/FS
    for center, template in _references(mode):
        corr = signal.correlate(x, template, mode="valid", method="fft")
        a, b = corr[:-half], corr[half:]
        score = (np.abs(a)**2 + np.abs(b)**2) / energy
        better = (score >= .19) & (score > metric)
        metric[better] = score[better]
        delta = b[better]*a[better].conj()*np.exp(-1j*step*center)
        freq[better] = center + np.angle(delta)/step
    loc, _ = signal.find_peaks(metric, height=0.19, distance=samples(mode)*0.84)
    return [(int(i) - _CP, float(freq[i])) for i in loc]


def _basis(delays: np.ndarray) -> np.ndarray:
    return np.exp(-2j * np.pi * _BINS[:, None] * delays / _N)


def _project(delays: np.ndarray) -> np.ndarray:
    """Regularized fit of a short band-limited impulse response."""
    basis = _basis(delays)
    u, s, vh = np.linalg.svd(basis, full_matrices=False)
    return (basis @ vh.conj().T) @ ((s / (s**2 + 0.03))[:, None] * u.conj().T)


_TRAIN_FIT = _project(np.arange(-21, 22))
_DELAYS = np.arange(-24, 24.25, .25)
_TAPS = _basis(_DELAYS)
_CORR = _TAPS.conj().T.copy()
_PILOT_CORR = _CORR[:, _PILOT].copy()


def _interpolator(first: np.ndarray) -> np.ndarray:
    """Learn where to interpolate from the full training symbol.

    Two projections and a subtraction resolve a possible precursor or
    delayed echo. Put most of the weight near those delay peaks, preserving
    a low floor for unmodelled paths, channel tilt and clock drift.
    """
    corr = first @ _CORR.T
    def remove(index: int) -> np.ndarray:
        return corr - (corr[index] / len(first)) * (_TAPS[:, index] @ _CORR.T)
    rem = remove(int(np.argmax(np.abs(corr))))
    second = int(np.argmax(np.abs(rem)))
    main = int(np.argmax(np.abs(remove(second))))
    ratio = np.abs(rem[second]) / max(1e-12, np.abs(corr[main]))
    def peak(i: int) -> np.ndarray:
        return np.exp(-((_DELAYS-_DELAYS[i])/1.5)**2)
    weight = peak(main) + max(.05, ratio)*peak(second) + .004*(np.abs(_DELAYS) < 12)
    kernel = _TAPS @ (_PILOT_CORR * weight[:, None])
    return kernel @ np.linalg.inv(kernel[_PILOT] + .2*np.eye(8))


def _spectrum(raw: np.ndarray, hz: float) -> np.ndarray:
    rot = np.exp(-2j * np.pi * hz / FS * np.arange(len(raw)))
    blocks = (raw * rot).reshape(-1, _STEP)
    part = blocks[:, _CP-_ADVANCE:_STEP-_ADVANCE]
    return np.fft.fft(part, axis=1)


def _fft(raw: np.ndarray, hz: float) -> np.ndarray:
    return _spectrum(raw, hz)[:, _BINS] * _COMP / _SCALE


@lru_cache(maxsize=1)
def _impulse_tables():
    """Cache fractional-delay responses of a short broadband transient."""
    # DC and the three unused carriers beyond each occupied edge are
    # observed alongside the eight data pilots. The nulls distinguish
    # delays with nearly identical phases on the regularly spaced pilots.
    nulls = np.array([-55, -54, -53, 0, 53, 54, 55])
    tones = np.r_[_BINS[_PILOT], nulls]
    # Allow for falling sensitivity near the edge of a voice filter.
    taper = np.r_[np.ones(8), .75, .90, .95, 1., .95, .90, .75]
    delay = np.arange(0, _N, .25)
    probes = np.exp(2j*np.pi*tones[:, None]*delay/_N)
    response = np.exp(-2j*np.pi*delay[:, None]*_BINS/_N)
    training, pilots, _ = _known("ofdm256")
    known = np.vstack((training[1, _PILOT], pilots))
    neighbors = np.array([
        sorted((j for j in range(len(known)) if j != i), key=lambda j: abs(i-j))[:4]
        for i in range(len(known))
    ])
    # Both training symbols are known. Project away the smooth channel in
    # each and apply the same projection to every hypothetical transient.
    train = []
    for ref in training:
        fit = np.eye(len(ref)) - ref[:, None]*_TRAIN_FIT*ref[None, :]
        atoms = fit @ response.T
        train.append((fit, atoms.conj(), np.sum(np.abs(atoms)**2, axis=0)))
    return nulls, taper, probes, response, known, neighbors, train


def _impulse_fft(raw: np.ndarray, hz: float, *, require_evidence: bool) -> np.ndarray | None:
    """Estimate sparse impulsive interference from received samples only."""
    nulls, taper, probes, response, known, neighbors, train = _impulse_tables()
    spectrum = _spectrum(raw, hz) / _SCALE
    grid = spectrum[:, _BINS]*_COMP
    quiet = spectrum[:, nulls]*np.exp(2j*np.pi*nulls*_ADVANCE/_N)

    # Compare each de-spread pilot with a robust local estimate excluding
    # that symbol. A residual carrier slope is removed before interpolation.
    p = grid[1:, _PILOT]*known
    angle = np.angle(np.vdot(p[:-1], p[1:]))
    phase = np.exp(-1j*angle*np.arange(len(p)))[:, None]
    vals = (p*phase)[neighbors]
    predicted = (np.median(vals.real, axis=1) + 1j*np.median(vals.imag, axis=1))*phase.conj()
    error = np.column_stack(((p-predicted)*known, quiet[1:]))
    noise = np.median(np.abs(error))/np.sqrt(np.log(2.)) + 1e-9
    corr = (error*taper) @ probes
    index = np.argmax(np.abs(corr), axis=1)
    amplitude = corr[np.arange(len(index)), index] / (taper @ taper)
    energy = np.sum(np.abs(error)**2, axis=1)
    coherence = np.abs(amplitude)**2*(taper @ taper)/(energy+1e-15)
    # Gate the expensive retry on at least one compelling detection. After
    # lock, allow weaker candidates. The full training row uses its own fit.
    detected = (np.abs(amplitude) > 1.90*noise) & (coherence > .58)
    use = (np.abs(amplitude) > 1.35*noise) & (coherence > .51)
    use[0] = detected[0] = False
    active = bool(np.any(detected))
    for i, (fit, atoms, power) in enumerate(train):
        residual = fit @ grid[i]
        z = residual @ atoms
        score = np.abs(z)**2 / power
        best = int(np.argmax(score))
        if score[best] > .34*(np.vdot(residual, residual).real + 1e-16):
            grid[i] -= z[best]/power[best]*response[best]
            active = True
    if require_evidence and not active:
        return None
    corrected_rows = 1 + np.flatnonzero(use)
    grid[corrected_rows] -= amplitude[use, None]*response[index[use]]
    return grid


_KERNEL = np.exp(-((_BINS[:, None] - _BINS) / 11.)**2)


def _refine(obs, h, pilots, belief, residual, norm, spec):
    """Use reliable coded symbols as additional, softly weighted pilots."""
    bits = belief.reshape(-1, spec.bits)
    ref = np.empty_like(h)
    ref[:, _PILOT] = pilots
    ref[:, ~_PILOT] = _map((belief < 0).astype(np.uint8), spec).reshape(-1, 96)
    weight = np.ones(h.shape)
    certainty = np.clip(np.min(np.abs(bits), axis=1) / 5., 0., 1.)
    weight[:, ~_PILOT] = .05 + certainty.reshape(-1, 96)

    def smooth(x):
        return ndimage.gaussian_filter1d(x @ _KERNEL, 1.4, axis=0, mode="nearest")

    err = obs - ref*h
    delta = smooth(weight*err*ref.conj()) / np.maximum(smooth(weight*np.abs(ref)**2), 1e-16)
    # A small extrapolation compensates for shrinkage towards the tentative
    # decisions. Estimate local noise again to de-weight deep spectral holes.
    adj = h + 1.8*delta
    gain = adj[:, ~_PILOT].ravel()
    power = np.abs(gain)**2
    eq = obs[:, ~_PILOT].ravel()*gain.conj() / np.maximum(power, norm*1e-6)
    local = smooth(weight*np.abs(obs-ref*adj)**2) / np.maximum(smooth(weight), 1e-16)
    noise = .25*residual + .75*local[:, ~_PILOT].ravel()
    return adj, _soft(eq, power / np.maximum(noise, norm*1e-6), spec)


def _decode(x: np.ndarray, start: int, coarse: float, mode: str, *,
            repaired_grid: np.ndarray | None = None) -> dict:
    training, pilots, _ = _known(mode)
    grid = _fft(x, coarse) if repaired_grid is None else repaired_grid
    # Average the frequency error measured across adjacent pilot vectors
    # before taking a second FFT to suppress inter-carrier interference.
    p = grid[2:, _PILOT] * pilots
    delta = np.angle(np.vdot(p[:-1], p[1:])) * FS / (2*np.pi*_STEP)
    hz = coarse + delta
    grid = (_fft(x, hz) if repaired_grid is None else
            _impulse_fft(x, hz, require_evidence=False))
    # Track carrier wander before smoothing the pilot observations.
    p = grid[2:, _PILOT] * pilots
    first = grid[1] * training[1]
    chain = np.vstack((first[_PILOT], p))
    jumps = np.angle(np.sum(chain[1:] * chain[:-1].conj(), axis=1))
    phase = np.exp(-1j * np.cumsum(jumps))[:, None]
    obs = grid[2:] * phase
    # Blend the repeated half-symbol tones after phase alignment.
    even = grid[0]*training[0]*.5
    even *= np.exp(1j*np.angle(np.vdot(even, first)))
    first += .55*(even - (_TRAIN_FIT @ first)*(training[0] != 0))
    base = _TRAIN_FIT @ first
    resid = p * phase - base[_PILOT]
    slow = ndimage.gaussian_filter1d(resid, 1.2, axis=0, mode="nearest")
    h = base + slow @ _interpolator(first).T
    y = obs[:, ~_PILOT].ravel()
    gain = h[:, ~_PILOT].ravel()
    power = np.abs(gain)**2
    norm = max(float(np.mean(power)), 1e-15)
    eq = y * gain.conj() / np.maximum(power, norm*1e-6)
    if mode == "ack":
        nearest = np.where(eq.real >= 0, 1., -1.)
        soft = 4 * eq.real * power
    else:
        spec = _QAM[mode]
        side = 1 << (spec.bits // 2)
        scale = np.sqrt(2 * (side**2 - 1) / 3)
        def quant(v: np.ndarray) -> np.ndarray:
            level = 2*np.rint((v * scale + side - 1)/2) - side + 1
            return np.clip(level, 1 - side, side - 1)/scale
        nearest = quant(eq.real) + 1j*quant(eq.imag)
        soft = _soft(eq, power, spec)
    residual = float(np.mean(np.abs(y - nearest * gain)**2))
    llr = soft / max(residual, 1e-6 * norm)
    code = _code(mode)
    if mode == "ack":
        decoded = code.decode(llr)
    else:
        decoded, belief = code.decode_soft(llr, 24)
        for budget in (16, 22):
            if belief is None:
                break
            h, soft = _refine(obs, h, pilots, belief, residual, norm, spec)
            gain = h[:, ~_PILOT].ravel()
            decoded, belief = code.decode_soft(soft, budget)
    evm = None
    if decoded is not None:
        bits = _code(mode).encode(decoded)
        ref = 1.0 - 2.0*bits if mode == "ack" else _map(bits, _QAM[mode])
        # Report fitted, power-weighted RMS error against the recovered
        # constellation. Failed decodes have no known reference.
        evm = float(100*np.linalg.norm(y - ref*gain)/max(np.linalg.norm(ref*gain), 1e-15))
    return dict(start=max(0, start), payload=decoded, cfo_hz=float(hz),
                evm_pct=evm)


def scan(iq: np.ndarray, mode: str, *, partials: bool = False,
         impulse_repair: bool = False) -> list[dict]:
    """Acquire frames with optional CRC-gated impulse cancellation on OFDM256."""
    x = np.asarray(iq, dtype=np.complex128)
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        raise ValueError("Expected finite complex baseband samples")
    length = samples(mode) - _W
    detected = []
    for start, hz in _acquire(x, mode, partials=partials):
        end = start + length
        if partials and start >= 0 and end > len(x):
            # Give a live scanner the timing hint, never a data frame.
            detected.append(dict(start=start, payload=None, cfo_hz=hz, evm_pct=None))
            continue
        if start < -_CP + _ADVANCE or end > len(x) + _ADVANCE:
            continue
        raw = x[max(0, start):end]
        if len(raw) != length:
            raw = np.pad(raw, (max(0, -start), max(0, end - len(x))))
        result = _decode(raw, start, hz, mode)
        if impulse_repair and mode == "ofdm256" and result["payload"] is None:
            # Retry only after a failed normal decode and strong evidence of
            # a broadband transient. Preserve the original result on failure.
            refined = result["cfo_hz"]
            grid = _impulse_fft(raw, refined, require_evidence=True)
            if grid is not None:
                retry = _decode(raw, start, refined, mode, repaired_grid=grid)
                if retry["payload"] is not None:
                    result = dict(retry, impulse_repaired=True)
        detected.append(result)
    return detected
