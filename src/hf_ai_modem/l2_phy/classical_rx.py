"""Phase 3: Strong classical UW-SC-FDE RX baseline.

Chain:
  1. Cauchy heavy-tail QRN impulse blanker (MAD-scaled, matches `turbo_deep.c`).
  2. RRC matched filter (`alpha=0.20`, `sps=5`).
  3. Schmidl-Cox coarse timing + CFO estimation (±15 Hz/half-sym -> ±50 Hz+ capture)
     followed by exact matched-filter fine timing on the dual Chu-64 preamble.
  4. Continuous UW SFO (±100 ppm crystal drift) & residual CFO tracking across blocks.
  5. Exact zero-ISI 8-tap sparse channel impulse response estimation per 50 ms block
     from the clean 8-symbol Chu tail of each 12-symbol CP-Chu Unique Word, linearly
     interpolated between leading & trailing UWs to track 1 Hz Watterson Doppler.
  6. Per-bin noise+QRM PSD estimation + Noise-Whitened MMSE FDE (automatic surgical
     notching of narrowband in-band CW/FT8/RTTY QRM!).
  7. Calibrated max-log soft LLR extraction for `NRBG2LDPC`.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.interpolate import CubicSpline

from hf_ai_modem.constants import (
    BASEBAND_FS_HZ,
    SCFDE_2400_FS_SYM,
    SCFDE_BLOCK_SYMS,
    SCFDE_DATA_SYMS,
    SCFDE_PROFILES,
    SCFDE_RRC_ALPHA,
    SCFDE_UW_GUARD_SYMS,
    SCFDE_UW_PILOT_SYMS,
    SCFDE_UW_SYMS,
    SCFDEProfile,
)
from hf_ai_modem.l2_phy.sc_fde_tx import (
    _preamble_half_seq,
    chu_unique_word,
    cp_chu_unique_word,
    demap_symbols_to_llrs,
    resolve_scfde_profile,
    rrc_taps,
)


@dataclass
class RXDiagnostics:
    cfo_est_hz: float
    sfo_est_ppm: float
    payload_start_sample: float
    est_eff_noise_var: float
    eq_symbols: np.ndarray
    # Cached per-block state enabling zero-re-sync Soft-IC Turbo Equalization & 2D-CNN Stage 2
    rx_blocks: np.ndarray | None = None        # (n_blocks, 96) complex64
    rx_data_syms: np.ndarray | None = None     # (n_blocks * 84,) complex64
    h_freqs: np.ndarray | None = None          # (n_blocks, 96) complex64
    h_time_grid: np.ndarray | None = None      # (n_blocks, 8) complex64
    noise_psd_96: np.ndarray | None = None     # (96,) float64
    eff_nv_blocks: np.ndarray | None = None    # (n_blocks,) float32
    uw_channel_wiener: dict | None = None      # LMMSE UW-smoother stats (see lmmse_smooth_uw_channels)


def cauchy_qrn_blanker(
    iq: np.ndarray,
    *,
    thresh_sigma: float = 4.2,
    return_weights: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Middleton Class-A / Cauchy heavy-tail impulse blanker (MAD-scaled)."""
    mag = np.abs(iq).astype(np.float64)
    med = float(np.median(mag))
    sigma = max(med / 1.1774100225154747, 1e-9)
    limit = thresh_sigma * sigma

    weights = np.ones_like(mag, dtype=np.float32)
    over = mag > limit
    if np.any(over):
        ratio = mag[over] / limit
        weights[over] = (1.0 / (1.0 + ratio * ratio)).astype(np.float32)

    cleaned = (iq * weights).astype(np.complex64)
    if return_weights:
        return cleaned, weights
    return cleaned


def noise_whitened_mmse_fde(
    rx_block: np.ndarray,
    h_freq: np.ndarray,
    noise_psd_freq: np.ndarray,
) -> np.ndarray:
    """Per-bin noise-whitened MMSE frequency-domain equalizer."""
    y_f = np.fft.fft(rx_block)
    denom = (np.abs(h_freq) ** 2) + np.maximum(noise_psd_freq, 1e-9)
    w_f = np.conj(h_freq) / denom
    return np.fft.ifft(y_f * w_f).astype(np.complex64)


def _notch_cw_for_sync(
    iq: np.ndarray,
    *,
    fs_hz: int = BASEBAND_FS_HZ,
    inband_half_hz: float = 1150.0,
) -> np.ndarray:
    """Clip narrowband CW/carrier QRM spikes in frequency domain on the sync branch only.

    Computes median magnitude strictly over IN-BAND bins so oversampled out-of-band zeros
    never bias the threshold.
    """
    n = len(iq)
    nfft = 1 << int(np.ceil(np.log2(n)))
    X = np.fft.fft(iq.astype(np.complex128), n=nfft)
    freqs = np.abs(np.fft.fftfreq(nfft, d=1.0 / fs_hz))
    inband = freqs <= inband_half_hz
    mag = np.abs(X)
    med = float(np.median(mag[inband]))
    if med <= 1e-12:
        return iq.astype(np.complex64, copy=False)
    # Periodic Unique Words form a coherent comb whose FFT ratio grows as sqrt(T),
    # just like a CW carrier's ratio against white data. Scaling the threshold by
    # sqrt(T) for multi-subframe (>1.1 s) bursts keeps constant CW-SIR sensitivity
    # while preventing the notch from clipping our own UW comb on 5-second bursts!
    dur_s = float(n) / float(fs_hz)
    mult = 4.5 if dur_s <= 1.1 else max(4.5, 5.5 * float(np.sqrt(dur_s / 1.1)))
    lim = med * mult
    over = inband & (mag > lim)
    if np.any(over):
        X[over] *= (lim * lim) / (mag[over] * mag[over])
    return np.fft.ifft(X)[:n].astype(np.complex64)


def _sync_preamble_sc(
    mf_iq: np.ndarray,
    *,
    sps: int = 5,
    fs_hz: int = BASEBAND_FS_HZ,
    half_len: int = 64,
    inband_half_hz: float = 1150.0,
    max_search_samples: int | None = None,
) -> tuple[float, float]:
    """Schmidl-Cox coarse timing + CFO followed by PN-Chu matched-filter fine timing.

    Returns `(payload_start_sample, cfo_hz)` where `payload_start_sample` is the
    fractional sample index of the FIRST symbol of Block 0's Unique Word.
    """
    sync_iq = _notch_cw_for_sync(mf_iq, fs_hz=fs_hz, inband_half_hz=inband_half_hz)
    L = half_len * sps
    n_avail = len(sync_iq)
    # Preamble lives near the start of the burst; search first 200*sps samples max
    search_end = min(n_avail - 2 * L - 1, max_search_samples or min(n_avail - 2 * L - 1, 200 * sps))
    if search_end <= 0:
        raise ValueError("RX buffer too short for preamble sync")

    # Vectorized sliding Schmidl-Cox correlation P(d) = sum_{k=0}^{L-1} conj(r[d+k]) * r[d+k+L]
    prod = np.conj(sync_iq[: search_end + L]) * sync_iq[L : search_end + 2 * L]
    cs_p = np.concatenate([np.zeros(1, dtype=np.complex128), np.cumsum(prod.astype(np.complex128))])
    P = cs_p[L : L + search_end] - cs_p[:search_end]

    pwr = (np.abs(sync_iq[: search_end + 2 * L]) ** 2).astype(np.float64)
    cs_r = np.concatenate([np.zeros(1, dtype=np.float64), np.cumsum(pwr)])
    R = 0.5 * (
        (cs_r[L : L + search_end] - cs_r[:search_end])
        + (cs_r[2 * L : 2 * L + search_end] - cs_r[L : L + search_end])
    )

    metric = (np.abs(P) ** 2) / np.maximum(R * R, 1e-12)
    energy_gate = R > (0.15 * float(np.max(R)))
    d_coarse = int(np.argmax(np.where(energy_gate, metric, -1.0)))

    # Coarse fractional CFO from angle of P(d_coarse)
    cfo_sc = float(np.angle(P[d_coarse]) * fs_hz / (2.0 * np.pi * L))
    cfo_period = fs_hz / L  # 30.0 Hz (2400), 37.5 Hz (2700), 12.5 Hz (500)

    # Fine timing + wide unambiguous CFO refinement (+/- 75 Hz) against PN-Chu
    pn_chu = _preamble_half_seq(half_len)
    ref = np.zeros(2 * L, dtype=np.complex128)
    ref[0:L:sps] = pn_chu
    ref[L : 2 * L : sps] = pn_chu

    win_lo = max(0, d_coarse - 40 * sps)
    win_hi = min(n_avail - 2 * L, d_coarse + 40 * sps)
    seg = sync_iq[win_lo : win_hi + 2 * L].astype(np.complex128)
    t_seg = np.arange(len(seg), dtype=np.float64) / fs_hz

    best_score = -1.0
    best_cfo = cfo_sc
    best_off = d_coarse - win_lo

    max_k = max(3, int(np.ceil(75.0 / max(cfo_period, 1.0))))
    for k_alias in range(-max_k, max_k + 1):
        cand_cfo = cfo_sc + k_alias * cfo_period
        derot = seg * np.exp(-1j * 2.0 * np.pi * cand_cfo * t_seg)
        corr = np.abs(np.correlate(derot, ref, mode="valid"))
        idx = int(np.argmax(corr))
        sc = float(corr[idx])
        if sc > best_score:
            best_score = sc
            best_cfo = cand_cfo
            best_off = idx

    # Fine 0.5 Hz CFO polish around best_cfo + parabolic sub-sample timing refinement
    fine_best_cfo = best_cfo
    fine_best_sc = best_score
    fine_best_off = best_off
    for dc in (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0):
        cand = best_cfo + dc
        derot = seg * np.exp(-1j * 2.0 * np.pi * cand * t_seg)
        corr = np.abs(np.correlate(derot, ref, mode="valid"))
        idx = int(np.argmax(corr))
        sc = float(corr[idx])
        if sc > fine_best_sc:
            fine_best_sc = sc
            fine_best_cfo = cand
            fine_best_off = idx

    derot_fine = seg * np.exp(-1j * 2.0 * np.pi * fine_best_cfo * t_seg)
    corr_full = np.abs(np.correlate(derot_fine, ref, mode="valid"))

    # First-Arriving-Path (FAP) lock for HF multipath (e.g. Watterson Poor 2.0 ms = 19.2 samples):
    # If the global peak locked onto a delayed Path 1, step back to the earliest strong peak
    # (> 38% of global max within 2.6 ms = 25 samples) so ALL multipath echoes stay strictly causal
    # and the CP-Chu Unique Word guard absorbs 100% of preceding-block ISI!
    pk_val = float(corr_full[fine_best_off])
    fap_thresh = 0.38 * pk_val
    scan_lo = max(1, fine_best_off - int(round(0.0026 * fs_hz)))
    fap_off = fine_best_off
    for idx in range(scan_lo, fine_best_off - 2):
        if (
            corr_full[idx] >= fap_thresh
            and corr_full[idx] >= corr_full[idx - 1]
            and corr_full[idx] >= corr_full[idx + 1]
        ):
            fap_off = idx
            break
    fine_best_off = fap_off

    frac = 0.0
    if 0 < fine_best_off < len(corr_full) - 1:
        y0, y1, y2 = corr_full[fine_best_off - 1], corr_full[fine_best_off], corr_full[fine_best_off + 1]
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            frac = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))

    fine_idx = win_lo + fine_best_off
    payload_start = float(fine_idx + frac + 2 * L)
    return payload_start, fine_best_cfo


def _estimate_uw_channel_ntap(
    rx_uw: np.ndarray,
    chu_fft: np.ndarray,
    *,
    guard_syms: int = SCFDE_UW_GUARD_SYMS,
    pilot_syms: int = SCFDE_UW_PILOT_SYMS,
) -> np.ndarray:
    """Exact zero-ISI N-tap channel impulse response from the clean tail of a CP-Chu UW."""
    clean_pilot = rx_uw[guard_syms : guard_syms + pilot_syms]
    Hn = np.fft.fft(clean_pilot) / chu_fft
    hn = np.fft.ifft(Hn)
    return hn.astype(np.complex64)


def lmmse_smooth_uw_channels(
    h_list: np.ndarray,
    *,
    return_stats: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict | None]:
    """Empirical-Bayes LMMSE (Wiener) temporal smoothing of the per-UW channel estimates.

    Every block's CP-Chu Unique Word yields one noisy channel snapshot ``h_list[b]``
    (an LS estimate over only ``uw_pilot_syms`` symbols: 4 at 500 Hz, 5 at 1.2 kHz,
    8 at 2.4 kHz).  Rather than a fixed 3/5-tap FIR, estimate the three second-order
    statistics directly from the snapshots and apply the exact LMMSE filter:

      * ``sigma2``  pilot-noise variance per tap, from the 2nd temporal difference
        (``E|h[t+1] - 2h[t] + h[t-1]|^2 = 6 sigma2`` for white pilot noise; smooth
        fading adds a negligible curvature term),
      * ``R0 = E|h|^2 - sigma2``  channel tap variance,
      * ``rho``  lag-1 temporal correlation of the fading channel (AR(1) prior),
        ``rho = Re E[h*[t] h[t+1]] / R0``.

    With ``R_ij = rho^|i-j|`` the Wiener smoother is
    ``h_s = R (R + lambda I)^-1 h = h - lambda (R + lambda I)^-1 h``, ``lambda = sigma2/R0``.

    Behaviour: ``rho`` sets the effective temporal window (``rho -> 1``: coherent
    average over the whole subframe; ``rho -> 0``: no smoothing) and
    ``lambda = sigma2/R0`` sets the MMSE shrinkage (``lambda -> 0``: unbiased
    average, ``lambda`` large: shrinkage toward zero in proportion to the pilot
    noise).  On a static / slow-fading channel with noisy pilots (e.g. the 4-symbol
    500 Hz UW at -12 dB) the filter collapses to a coherent average over all
    ``n_blocks + 1`` snapshots, cutting channel-estimation noise power by
    ~``n_blocks``; on a fast-fading channel ``rho`` drops and the window shortens.
    Parameter-free, estimated per burst from the snapshots themselves.
    """
    T = len(h_list)
    if T < 5:
        return (h_list, None) if return_stats else h_list
    v0 = float(np.mean(np.abs(h_list) ** 2))
    if not np.isfinite(v0) or v0 <= 1e-12:
        return (h_list, None) if return_stats else h_list

    d2 = h_list[2:] - 2.0 * h_list[1:-1] + h_list[:-2]
    sigma2 = float(np.mean(np.abs(d2) ** 2)) / 6.0
    sigma2 = float(np.clip(sigma2, 1e-5 * v0, 0.9 * v0))
    r0 = max(v0 - sigma2, 1e-6 * v0)
    c1 = np.mean(np.conj(h_list[:-1]) * h_list[1:])
    rho = float(np.clip(np.real(c1) / r0, 0.0, 0.999))
    lam = sigma2 / r0

    idx = np.arange(T)
    R = (rho ** np.abs(idx[:, None] - idx[None, :])).astype(np.float64)
    A = R + lam * np.eye(T, dtype=np.float64)
    try:
        A_inv = np.linalg.inv(A)
    except np.linalg.LinAlgError:
        return (h_list, None) if return_stats else h_list
    u = A_inv @ h_list.astype(np.complex128)
    out = (h_list.astype(np.complex128) - lam * u).astype(np.complex64)
    if not return_stats:
        return out
    # Exact smoother matrix W = I - lam * A^-1 = R (R + lam I)^-1.
    I_minus_W = lam * A_inv
    W = np.eye(T, dtype=np.float64) - I_minus_W
    # Effective number of UW snapshots averaged (participation ratio of row 0).
    w_row = W[0]
    denom = float(np.sum(w_row * w_row))
    eff_win = float((np.sum(w_row) ** 2) / denom) if denom > 1e-12 else 1.0
    # Unbiased residual noise-variance scaling: E|| (I - W) n ||^2 / T = sigma2 * resid_df.
    resid_df = float(np.sum(I_minus_W * I_minus_W)) / float(T)
    # Exact posterior tap-error variance factor for midpoint h_mid[b] = 0.5*(h[b] + h[b+1]).
    w_diag = np.diag(W)
    w_sub = np.diag(W, k=1)
    mid_post_factor = np.clip(0.25 * (w_diag[:-1] + w_diag[1:] + 2.0 * w_sub), 1.0 / T, 1.0)
    return out, {
        "n_snapshots": T,
        "pilot_noise_var": sigma2,
        "channel_var": r0,
        "rho": rho,
        "lambda": lam,
        "eff_avg_snapshots": eff_win,
        "resid_df": resid_df,
        "mid_post_factor": mid_post_factor,
    }


def _estimate_sfo_and_residual_cfo(
    mf_derot: np.ndarray,
    payload_start: float,
    n_blocks: int,
    *,
    sps: int = 5,
    fs_hz: int = BASEBAND_FS_HZ,
    block_syms: int = SCFDE_BLOCK_SYMS,
    uw_guard_syms: int = SCFDE_UW_GUARD_SYMS,
    uw_pilot_syms: int = SCFDE_UW_PILOT_SYMS,
) -> tuple[float, float]:
    """Track sample-clock offset (ppm) and residual CFO (Hz) from UW correlation.

    Uses a tight multipath-safe search window (+/- 3 samples around nominal) and
    linearity R^2 gating so Watterson 2-path fading switches (1-2 symbol jumps)
    never falsely trigger large SFO resampling errors.
    """
    if n_blocks < 4:
        return 0.0, 0.0

    chu_p = chu_unique_word(uw_pilot_syms)
    ref = np.zeros(uw_pilot_syms * sps, dtype=np.complex128)
    ref[::sps] = chu_p
    block_samp = block_syms * sps
    pilot_off = uw_guard_syms * sps

    # Use every UW boundary (not a sparse subsample) for maximum SFO precision
    sample_indices = np.arange(0, n_blocks + 1, dtype=int)
    times_samp: list[float] = []
    dt_meas: list[float] = []
    uw_peaks: list[complex] = []

    # Tight search radius: max +/- 150 ppm drift over burst + 2 samples margin
    # (prevents locking onto a secondary multipath echo 5-10 samples away!)
    search_rad = max(3, int(round(n_blocks * block_samp * 160e-6)) + 2)
    for b in sample_indices:
        nom = payload_start + b * block_samp + pilot_off
        c0 = int(round(nom))
        lo = max(0, c0 - search_rad)
        hi = min(len(mf_derot) - len(ref), c0 + search_rad)
        if hi <= lo:
            continue
        seg = mf_derot[lo : hi + len(ref)].astype(np.complex128)
        corr = np.correlate(seg, ref, mode="valid")
        mags = np.abs(corr)
        pk = int(np.argmax(mags))
        frac = 0.0
        if 0 < pk < len(mags) - 1:
            y0, y1, y2 = mags[pk - 1], mags[pk], mags[pk + 1]
            den = y0 - 2.0 * y1 + y2
            if abs(den) > 1e-12:
                frac = float(np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5))
        actual = lo + pk + frac
        times_samp.append(float(b * block_samp))
        dt_meas.append(actual - nom)
        uw_peaks.append(corr[pk])

    if len(times_samp) < 3:
        return 0.0, 0.0

    t_arr = np.array(times_samp, dtype=np.float64)
    dt_arr = np.array(dt_meas, dtype=np.float64)
    slope, intercept = np.polyfit(t_arr, dt_arr, 1)
    fit_err = dt_arr - (slope * t_arr + intercept)
    rms_err = float(np.sqrt(np.mean(fit_err * fit_err)))
    # Require BOTH tight linearity (not multipath jumping) AND statistically significant drift
    # (|t-stat| > 3.5 and > 0.25 samples end-to-end) so short-UW jitter never injects fake SFO into 256-QAM!
    t_var = float(np.sum((t_arr - np.mean(t_arr)) ** 2))
    se_slope = rms_err / max(np.sqrt(t_var), 1e-12)
    end_to_end_drift = abs(float(slope)) * float(t_arr[-1] - t_arr[0])
    sig_sfo = (rms_err < 0.85) and (abs(float(slope)) > 3.5 * se_slope) and (end_to_end_drift > 0.25)
    sfo_ppm = (-float(slope) * 1e6) if sig_sfo else 0.0

    # Residual CFO from lag-1 differential autocorrelation + coherent DFT refinement.
    # Avoids np.unwrap() entirely so isolated low-SNR UW phase glitches can NEVER inject
    # a 2*pi cycle-slip CFO bias across a 5-second burst!
    uw_arr = np.asarray(uw_peaks, dtype=np.complex128)
    dt_blk_s = float(block_samp) / float(fs_hz)
    lag1 = uw_arr[1:] * np.conj(uw_arr[:-1])
    mean_lag1 = np.mean(lag1)
    mean_pwr = float(np.mean(np.abs(uw_arr[:-1]) * np.abs(uw_arr[1:])))
    coherence = float(np.abs(mean_lag1)) / max(mean_pwr, 1e-12)
    if coherence > 0.65 and dt_blk_s > 0.0:
        coarse_res = float(np.angle(mean_lag1) / (2.0 * np.pi * dt_blk_s))
        # Fine coherent periodogram polish (+/- 0.5 Hz around lag-1 estimate)
        t_sec = t_arr / float(fs_hz)
        f_grid = coarse_res + np.linspace(-0.5, 0.5, 101, dtype=np.float64)
        basis = np.exp(-1j * 2.0 * np.pi * f_grid[:, None] * t_sec[None, :])
        scores = np.abs(basis @ uw_arr)
        best_i = int(np.argmax(scores))
        # Only adopt refined estimate if coherent sum beats DC/noise cleanly
        norm_coh = float(scores[best_i]) / max(float(np.sum(np.abs(uw_arr))), 1e-12)
        res_cfo_hz = float(f_grid[best_i]) if norm_coh > 0.55 else 0.0
    else:
        res_cfo_hz = 0.0
    if abs(res_cfo_hz) > 6.0:
        res_cfo_hz = 0.0
    return float(np.clip(sfo_ppm, -200.0, 200.0)), float(res_cfo_hz)


def _should_bypass_stage1_denoiser(
    rx_iq: np.ndarray,
    *,
    fs_hz: int = BASEBAND_FS_HZ,
    known_noise_var: float | None = None,
    snr_thresh_db: float = 13.5,
) -> bool:
    """Bypass Stage 1 1D-CNN on clean high-SNR Gaussian channels (avoids ~16 dB neural floor on 64-QAM/APSK).

    Checks THREE blind criteria:
      1. High SNR (> 13.5 dB in 2500 Hz) via known noise_var or quiet lead-vs-active energy.
      2. Non-impulsive Gaussian envelope (complex kurtosis < 2.25 on active burst).
      3. No dominant narrowband CW/FT8 QRM spike (in-band FFT peak/median < 13.5 dB).
    """
    pwr = (np.abs(rx_iq) ** 2).astype(np.float64)
    if len(pwr) < 512:
        return False
    p_max = float(np.max(pwr))
    if p_max <= 1e-12:
        return False

    # Active burst slice (exclude quiet lead/tail)
    active_mask = pwr > (0.05 * p_max)
    active_p = float(np.mean(pwr[active_mask])) if np.any(active_mask) else float(np.mean(pwr))

    # 1) SNR estimate (known or blind from quiet lead vs active burst)
    if known_noise_var is not None and known_noise_var > 0.0:
        inband_np = known_noise_var * (2500.0 / fs_hz)
        est_snr_db = 10.0 * np.log10(max(active_p - known_noise_var, 1e-12) / max(inband_np, 1e-12))
    else:
        lead_n = min(120, len(rx_iq) // 12)
        lead_p = float(np.mean(pwr[:lead_n]))
        inband_np = lead_p * (2500.0 / fs_hz)
        est_snr_db = 10.0 * np.log10(max(active_p - lead_p, 1e-12) / max(inband_np, 1e-12))

    if est_snr_db < snr_thresh_db:
        return False

    # 2) Impulsive QRN check (complex kurtosis on active region)
    act_iq = rx_iq[active_mask] if int(np.sum(active_mask)) >= 256 else rx_iq
    m2 = float(np.mean(np.abs(act_iq) ** 2)) + 1e-12
    kurt = float(np.mean(np.abs(act_iq) ** 4)) / (m2 * m2)
    if kurt > 2.25:
        return False

    # 3) Narrowband in-band CW/FT8 QRM check
    n_spec = min(len(act_iq), 4096)
    win = np.hanning(n_spec)
    spec = np.abs(np.fft.fft(act_iq[:n_spec] * win)) ** 2
    freqs = np.abs(np.fft.fftfreq(n_spec, d=1.0 / fs_hz))
    inb = spec[freqs <= 1150.0]
    if len(inb) > 16:
        pk_med_db = 10.0 * np.log10(float(np.max(inb)) / max(float(np.median(inb)), 1e-15))
        if pk_med_db > 13.5:
            return False

    return True


def rx_demod_scfde_burst(
    rx_iq: np.ndarray,
    modulation: str,
    *,
    n_blocks: int,
    n_coded_bits: int,
    profile: SCFDEProfile | str | None = None,
    sps: int | None = None,
    fs_hz: int = BASEBAND_FS_HZ,
    enable_cauchy_blanker: bool = True,
    enable_noise_whitening: bool = True,
    known_noise_var: float | None = None,
    denoiser=None,
    equalizer=None,
    auto_bypass_high_snr: bool = True,
    coherent_uw: bool = False,
) -> tuple[np.ndarray, RXDiagnostics]:
    """Full UW-SC-FDE receiver for any `SCFDEProfile` (500/2400/2700 Hz) + Phase 4 Neural RX."""
    prof = resolve_scfde_profile(profile)
    eff_sps = prof.sps if sps is None else sps
    blk_syms = prof.block_syms
    uw_guard = prof.uw_guard_syms
    uw_pilot = prof.uw_pilot_syms
    uw_syms = prof.uw_syms
    data_syms = prof.data_syms
    inband_half = 0.50 * prof.occupied_bw_hz

    # Stage 1 1D-CNN was trained specifically on 2.4 kHz (sps=5); auto-bypass on high-SNR Gaussian or other BWs
    use_nn_s1 = (
        denoiser is not None
        and prof.name == "scfde_2400"
        and not (
            auto_bypass_high_snr
            and _should_bypass_stage1_denoiser(rx_iq, fs_hz=fs_hz, known_noise_var=known_noise_var)
        )
    )
    if use_nn_s1:
        iq = denoiser.denoise(rx_iq)
    elif enable_cauchy_blanker:
        iq = cauchy_qrn_blanker(rx_iq)
    else:
        iq = rx_iq.astype(np.complex64, copy=False)

    # 3. Stage 0b: RRC matched filter (compensate filter group delay cleanly)
    taps = rrc_taps(sps=eff_sps, alpha=prof.rrc_alpha, span_symbols=prof.rrc_span_syms)
    mf_full = np.convolve(iq, taps[::-1], mode="full") / np.float32(np.sqrt(eff_sps))
    mf_delay = len(taps) - 1
    mf = mf_full[mf_delay : mf_delay + len(iq)].astype(np.complex64)

    # Optional narrowband CW/carrier notch when whitening is enabled (protects both sync & UW pilots)
    mf_clean = (
        _notch_cw_for_sync(mf, fs_hz=fs_hz, inband_half_hz=inband_half)
        if enable_noise_whitening
        else mf
    )

    # 4. Coarse + fine preamble sync & CFO recovery
    payload_start, cfo_hz = _sync_preamble_sc(
        mf_clean,
        sps=eff_sps,
        fs_hz=fs_hz,
        half_len=prof.preamble_half_len,
        inband_half_hz=inband_half,
    )

    # Remove coarse CFO from full matched-filtered stream
    t_all = np.arange(len(mf_clean), dtype=np.float64) / fs_hz
    mf_derot = (mf_clean * np.exp(-1j * 2.0 * np.pi * cfo_hz * t_all)).astype(np.complex64)

    # 5. Track continuous SFO (±100 ppm) & residual CFO across the burst's Unique Words
    sfo_ppm, res_cfo_hz = _estimate_sfo_and_residual_cfo(
        mf_derot,
        payload_start,
        n_blocks,
        sps=eff_sps,
        fs_hz=fs_hz,
        block_syms=blk_syms,
        uw_guard_syms=uw_guard,
        uw_pilot_syms=uw_pilot,
    )
    total_cfo_hz = cfo_hz + res_cfo_hz
    if abs(res_cfo_hz) > 1e-4:
        mf_derot = (mf_clean * np.exp(-1j * 2.0 * np.pi * total_cfo_hz * t_all)).astype(np.complex64)

    # Sample the payload symbols at exact SFO-corrected fractional sample positions!
    total_payload_syms = n_blocks * blk_syms + uw_syms
    step_samp = eff_sps / (1.0 + sfo_ppm * 1e-6)
    sym_times = payload_start + np.arange(total_payload_syms, dtype=np.float64) * step_samp
    src_t = np.arange(len(mf_derot), dtype=np.float64)
    cs_re = CubicSpline(src_t, mf_derot.real.astype(np.float64), extrapolate=False)
    cs_im = CubicSpline(src_t, mf_derot.imag.astype(np.float64), extrapolate=False)
    valid = (sym_times >= 0.0) & (sym_times <= len(mf_derot) - 1)
    rx_syms = np.zeros(total_payload_syms, dtype=np.complex64)
    rx_syms[valid] = (cs_re(sym_times[valid]) + 1j * cs_im(sym_times[valid])).astype(np.complex64)

    # 6. Estimate exact zero-ISI N-tap channel impulse response at every UW boundary
    chu_p = chu_unique_word(uw_pilot)
    chu_fft = np.fft.fft(chu_p)
    uw_ref = cp_chu_unique_word(guard_len=uw_guard, pilot_len=uw_pilot)

    h_list = np.zeros((n_blocks + 1, uw_pilot), dtype=np.complex64)
    for b in range(n_blocks + 1):
        off = b * blk_syms
        uw_obs = rx_syms[off : off + uw_syms]
        h_list[b] = _estimate_uw_channel_ntap(
            uw_obs, chu_fft, guard_syms=uw_guard, pilot_syms=uw_pilot
        )

    # Empirical-Bayes LMMSE (Wiener) temporal smoothing of the per-UW channel snapshots:
    # noise-aware, self-tuning to the measured Doppler correlation (no fixed FIR taps).
    chan_wiener_stats: dict | None = None
    if coherent_uw:
        # A short header has too few UW snapshots for the adaptive Wiener
        # smoother. Fit one channel across its pilots. Averaging T snapshots
        # leaves (T-1)/T of the noise in the residual and 1/T in the estimate.
        h_list[:] = np.mean(h_list, axis=0)
        chan_wiener_stats = {
            "resid_df": n_blocks / len(h_list),
            "mid_post_factor": np.full(n_blocks, 1.0 / len(h_list)),
        }
    elif n_blocks >= 4:
        h_list, chan_wiener_stats = lmmse_smooth_uw_channels(h_list, return_stats=True)

    # 7. Estimate per-bin block-length Noise + QRM PSD
    # Back off past the preamble + TX internal lead_silence_syms (16/32) + TX/RX RRC &
    # passband DDC FIR pre-ringing so soft-clip/filter residuals in `lead_silence` never
    # contaminate the quiet-lead noise spectrum.
    tx_lead_syms = 16 if eff_sps >= 20 else 32
    pre_syms = prof.preamble_cp_len + 2 * prof.preamble_half_len + tx_lead_syms + 16
    quiet_end = max(0, int(payload_start - pre_syms * eff_sps))
    if enable_noise_whitening and quiet_end >= 12 * eff_sps:
        q_syms = mf_derot[max(0, quiet_end - blk_syms * eff_sps) : quiet_end : eff_sps]
        if len(q_syms) >= 12:
            q_pad = np.zeros(blk_syms, dtype=np.complex64)
            q_pad[: len(q_syms)] = q_syms * np.hanning(len(q_syms))
            scale = blk_syms / max(float(np.sum(np.hanning(len(q_syms)) ** 2)), 1e-6)
            psd_quiet = (np.abs(np.fft.fft(q_pad)) ** 2).astype(np.float64) * scale / blk_syms
        else:
            psd_quiet = None
    else:
        psd_quiet = None

    # Measure scalar symbol noise variance from UW pilot residual, corrected for
    # W2's exact smoothing leverage tr((I - W)^2)/T (avoiding legacy ~2x inflation at 500 Hz
    # and avoiding residual collapse when W -> I at high SNR).
    if n_blocks >= 1:
        pilot_obs = np.stack(
            [
                rx_syms[b * blk_syms + uw_guard : b * blk_syms + uw_syms]
                for b in range(n_blocks + 1)
            ]
        )
        pred_pilots = np.fft.ifft(np.fft.fft(h_list, axis=1) * chu_fft[None, :], axis=1)
        err = pilot_obs - pred_pilots
        if chan_wiener_stats is not None:
            resid_df = float(chan_wiener_stats["resid_df"])
            if resid_df >= 0.15:
                est_sym_nv = float(np.mean(np.abs(err) ** 2)) / resid_df
            else:
                est_sym_nv = float(chan_wiener_stats["pilot_noise_var"]) * float(uw_pilot)
        else:
            df_corr = uw_pilot / max(uw_pilot - 2.0, 1.0)
            est_sym_nv = float(np.mean(np.abs(err) ** 2)) * df_corr
    else:
        est_sym_nv = 0.05

    # Scale-invariant noise floor so arbitrary soundcard/radio AF gain levels (0.02..1.0)
    # preserve full +30 dB high-SNR dynamic range instead of hitting an absolute 1e-4 ceiling.
    sig_pow_ref = max(float(np.mean(np.abs(h_list) ** 2)) * float(uw_pilot), 1e-6)
    nv_floor = 1e-4 * sig_pow_ref
    if known_noise_var is not None:
        sym_nv_ref = known_noise_var / eff_sps
        scalar_nv = max(0.5 * sym_nv_ref + 0.5 * est_sym_nv, nv_floor)
    else:
        scalar_nv = max(est_sym_nv, nv_floor)

    if enable_noise_whitening and n_blocks >= 4:
        blk_mat = rx_syms[: n_blocks * blk_syms].reshape(n_blocks, blk_syms)
        blk_psd = np.mean(np.abs(np.fft.fft(blk_mat, axis=1)) ** 2, axis=0) / blk_syms
        med_psd = float(np.median(blk_psd))
        # 5x median threshold avoids false QRM notching on clean high-SNR shaped data
        qrm_excess = np.maximum(0.0, blk_psd - 5.0 * med_psd)
        noise_psd_blk = np.full(blk_syms, scalar_nv, dtype=np.float64) + qrm_excess
        if psd_quiet is not None:
            # 5-bin spectral smoothing + 2.5x excess gate eliminates chi-square max bias
            # on AWGN quiet lead-ins while preserving narrowband QRM/colored-noise notching.
            k5 = np.array([0.15, 0.20, 0.30, 0.20, 0.15], dtype=np.float64)
            q_s = np.convolve(
                np.concatenate([psd_quiet[-2:], psd_quiet, psd_quiet[:2]]),
                k5,
                mode="valid",
            )
            gate = max(2.5 * scalar_nv, 2.5 * float(np.median(q_s)))
            excess_q = np.maximum(0.0, q_s - gate)
            noise_psd_blk = np.maximum(noise_psd_blk, scalar_nv + excess_q)
    else:
        noise_psd_blk = np.full(blk_syms, scalar_nv, dtype=np.float64)

    # 8. Block-by-block Noise-Whitened MMSE FDE
    eq_data_list: list[np.ndarray] = []
    rx_data_list: list[np.ndarray] = []
    rx_blk_arr = np.empty((n_blocks, blk_syms), dtype=np.complex64)
    h_freq_arr = np.empty((n_blocks, blk_syms), dtype=np.complex64)
    h_time_arr = np.empty((n_blocks, uw_pilot), dtype=np.complex64)
    eff_nv_list: list[float] = []

    n_causal = 6 if uw_pilot >= 8 else max(1, uw_pilot - 1)
    n_pre = uw_pilot - n_causal
    mid_post_factor = (
        chan_wiener_stats["mid_post_factor"]
        if chan_wiener_stats is not None
        else None
    )

    for b in range(n_blocks):
        off = b * blk_syms
        rx_blk = rx_syms[off + uw_syms : off + uw_syms + blk_syms]
        rx_blk_arr[b] = rx_blk
        rx_data_list.append(rx_blk[:data_syms])

        h_mid = (0.5 * (h_list[b] + h_list[b + 1])).astype(np.complex64)
        post_f = float(mid_post_factor[b]) if mid_post_factor is not None else 0.5
        err_var_b = max((scalar_nv / float(uw_pilot)) * post_f, 1e-9)
        p = (np.abs(h_mid) ** 2).astype(np.float64)
        pk_max = float(np.max(p))
        if pk_max > 0.0:
            # Peak-guarded sparse tap gating driven by W2's exact posterior variance:
            # W2 already applies temporal LMMSE shrinkage, so avoid double-shrinking the
            # surviving taps — zero noise-only taps (< 2.6x posterior variance or
            # < -20 dB of peak) while always retaining taps within 6 dB of the peak.
            keep = (p >= max(2.6 * err_var_b, 0.01 * pk_max)) | (p >= 0.25 * pk_max)
            h_mid = np.where(keep, h_mid, 0.0).astype(np.complex64)
            n_active = max(int(np.sum(keep)), 1)
        else:
            n_active = 1
        h_time_arr[b] = h_mid

        h_pad = np.zeros(blk_syms, dtype=np.complex64)
        h_pad[:n_causal] = h_mid[:n_causal]
        if n_pre > 0:
            h_pad[-n_pre:] = h_mid[n_causal : n_causal + n_pre]
        h_freq = np.fft.fft(h_pad)
        h_freq_arr[b] = h_freq

        # Robust MMSE: include residual CSI-estimation error energy in the FDE noise floor.
        noise_psd_fde = noise_psd_blk + (err_var_b * float(n_active))
        eq_blk = noise_whitened_mmse_fde(rx_blk, h_freq, noise_psd_fde)

        h2 = (np.abs(h_freq) ** 2).astype(np.float64)
        denom = h2 + np.maximum(noise_psd_fde, 1e-9)
        mu_mmse = max(float(np.mean(h2 / denom)), 0.05)
        eq_blk = (eq_blk / np.float32(mu_mmse)).astype(np.complex64)

        eq_uw = eq_blk[data_syms:]
        cpe = np.vdot(uw_ref, eq_uw)
        if abs(cpe) > 1e-6:
            rot_cpe = np.exp(-1j * np.angle(cpe)).astype(np.complex64)
            eq_blk = (eq_blk * rot_cpe).astype(np.complex64)
            h_freq_arr[b] = (h_freq * np.conj(rot_cpe)).astype(np.complex64)

        eq_data_list.append(eq_blk[:data_syms])
        sinr = mu_mmse / max(1.0 - mu_mmse, 1e-4)
        eff_nv_list.append(max(1.0 / max(sinr, 1e-3), 1e-3))

    eq_symbols = np.concatenate(eq_data_list).astype(np.complex64)
    rx_data_syms = np.concatenate(rx_data_list).astype(np.complex64)
    eff_nv_blocks = np.array(eff_nv_list, dtype=np.float32)
    mean_eff_nv = float(np.median(eff_nv_blocks)) if len(eff_nv_blocks) else scalar_nv
    nv_per_sym = np.repeat(eff_nv_blocks, data_syms)
    llrs = demap_symbols_to_llrs(eq_symbols, modulation, nv_per_sym, num_bits=n_coded_bits)

    mod_low = modulation.lower()
    if (
        equalizer is not None
        and prof.name == "scfde_2400"
        and mod_low not in ("pi/2-bpsk-walsh4", "pi/2-bpsk-rep2")
    ):
        from hf_ai_modem.l2_phy.sc_fde_tx import bits_per_constellation_symbol

        m_bits = bits_per_constellation_symbol(modulation)
        if m_bits <= 4:
            llrs = equalizer.refine_llrs(
                eq_symbols,
                rx_data_syms,
                h_time_arr,
                eff_nv_blocks,
                llrs,
                n_blocks=n_blocks,
                m_bits=m_bits,
                n_coded_bits=n_coded_bits,
                prior_llrs=None,
            )

    diag = RXDiagnostics(
        cfo_est_hz=total_cfo_hz,
        sfo_est_ppm=sfo_ppm,
        payload_start_sample=payload_start,
        est_eff_noise_var=mean_eff_nv,
        eq_symbols=eq_symbols,
        rx_blocks=rx_blk_arr,
        rx_data_syms=rx_data_syms,
        h_freqs=h_freq_arr,
        h_time_grid=h_time_arr,
        noise_psd_96=noise_psd_blk,
        eff_nv_blocks=eff_nv_blocks,
        uw_channel_wiener=chan_wiener_stats,
    )
    return llrs, diag
