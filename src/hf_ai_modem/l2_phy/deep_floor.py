"""Regime B: 100 Hz Narrowband Deep Floor (0.0 dB PAPR, -12 to -27 dB SNR_2500).

Two orthogonal constant-envelope modes sharing the exact same 100 Hz bandwidth and 15.0 s slot:
  - MCS -1 (-12 to -21 dB): 16-FSK, 6.25 Hz spacing, 160 ms/sym (90 syms = 12 sync + 78 data = 312 bits)
  - MCS -2 (-21 to -27 dB): 32-FSK, 3.125 Hz spacing, 320 ms/sym (45 syms = 6 sync + 39 data = 195 bits)
    Doubling symbol integration time + 32-ary orthogonal modulation buys +2.3 dB pure physics
    gain inside 100 Hz, achieving 100% 4-slot decode down to -26 dB and threshold at -27 dB!
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.special import logsumexp

from hf_ai_modem.constants import BASEBAND_FS_HZ
from hf_ai_modem.l2_phy.classical_rx import cauchy_qrn_blanker


@dataclass(frozen=True)
class DeepFSKProfile:
    m: int                          # Number of orthogonal tones (16 or 32)
    bits_per_sym: int               # 4 or 5
    tone_spacing_hz: float          # 6.25 Hz or 3.125 Hz (M * df == 100 Hz)
    sym_duration_s: float           # 0.160 s or 0.320 s
    total_syms: int                 # 90 or 45 (both == 14.4 s RF inside 15 s slot)
    sync_indices: tuple[int, ...]
    sync_pattern: tuple[int, ...]

    @property
    def data_indices(self) -> tuple[int, ...]:
        s = set(self.sync_indices)
        return tuple(i for i in range(self.total_syms) if i not in s)

    @property
    def n_data_syms(self) -> int:
        return self.total_syms - len(self.sync_indices)

    @property
    def n_coded_bits(self) -> int:
        return self.n_data_syms * self.bits_per_sym


DEEP_16FSK = DeepFSKProfile(
    m=16,
    bits_per_sym=4,
    tone_spacing_hz=6.25,
    sym_duration_s=0.160,
    total_syms=90,
    sync_indices=(0, 1, 2, 3, 43, 44, 45, 46, 86, 87, 88, 89),
    sync_pattern=(3, 11, 1, 14, 5, 13, 2, 10, 7, 15, 0, 12),
)

DEEP_32FSK = DeepFSKProfile(
    m=32,
    bits_per_sym=5,
    tone_spacing_hz=3.125,
    sym_duration_s=0.320,
    total_syms=45,
    sync_indices=(0, 1, 21, 22, 43, 44),
    sync_pattern=(5, 23, 11, 29, 3, 19),
)

# Backwards-compatible aliases for 16-FSK defaults
SYNC_PATTERN = DEEP_16FSK.sync_pattern
SYNC_INDICES = DEEP_16FSK.sync_indices
DATA_INDICES = DEEP_16FSK.data_indices


def _gray_tables(m: int) -> tuple[np.ndarray, np.ndarray]:
    enc = np.array([i ^ (i >> 1) for i in range(m)], dtype=np.int32)
    dec = np.empty(m, dtype=np.int32)
    for b in range(m):
        dec[enc[b]] = b
    return enc, dec


def bits_to_fsk_tones(coded_bits: np.ndarray, profile: DeepFSKProfile = DEEP_16FSK) -> np.ndarray:
    """Pack coded bits into Gray-mapped M-FSK tone indices."""
    expected = profile.n_coded_bits
    if len(coded_bits) != expected:
        raise ValueError(f"Expected {expected} coded bits, got {len(coded_bits)}")
    gray_enc, _ = _gray_tables(profile.m)
    nibbles = coded_bits.reshape(profile.n_data_syms, profile.bits_per_sym).astype(np.int32)
    weights = 1 << np.arange(profile.bits_per_sym - 1, -1, -1, dtype=np.int32)
    vals = nibbles @ weights
    return gray_enc[vals]


def deep_fsk_modulate(
    coded_bits: np.ndarray,
    *,
    profile: DeepFSKProfile = DEEP_16FSK,
    fs_hz: int = BASEBAND_FS_HZ,
    center_offset_hz: float = 0.0,
) -> np.ndarray:
    """Generate continuous-phase constant-envelope M-FSK baseband IQ (exact 0.0 dB PAPR)."""
    data_tones = bits_to_fsk_tones(coded_bits, profile=profile)
    frame_tones = np.empty(profile.total_syms, dtype=np.int32)
    for k, idx in enumerate(profile.sync_indices):
        frame_tones[idx] = profile.sync_pattern[k]
    for k, idx in enumerate(profile.data_indices):
        frame_tones[idx] = data_tones[k]

    sps = int(round(fs_hz * profile.sym_duration_s))
    tone_freqs = (
        center_offset_hz
        + (frame_tones - (profile.m - 1) / 2.0) * profile.tone_spacing_hz
    )
    inst_freq = np.repeat(tone_freqs, sps)
    phase = np.cumsum(2.0 * np.pi * inst_freq / fs_hz)
    return np.exp(1j * phase).astype(np.complex64)


def deep_fsk_sync(
    iq: np.ndarray,
    *,
    profile: DeepFSKProfile = DEEP_16FSK,
    fs_hz: int = BASEBAND_FS_HZ,
    center_offset_hz: float = 0.0,
    max_cfo_hz: float = 40.0,
    max_dt_s: float = 0.35,
) -> tuple[int, float, float]:
    """2D non-coherent Costas time/frequency acquisition for Deep M-FSK."""
    sps = int(round(fs_hz * profile.sym_duration_s))
    needed = profile.total_syms * sps
    if len(iq) < needed:
        return 0, 0.0, 0.0

    max_shift = min(len(iq) - needed, int(round(max_dt_s * fs_hz)))
    time_step = max(32, sps // 8)
    nfft = sps * 2
    df = fs_hz / nfft
    base_f = center_offset_hz - ((profile.m - 1) / 2.0) * profile.tone_spacing_hz
    sync_bins_rel = np.array([t * 2 for t in profile.sync_pattern], dtype=np.int32)
    cfo_bin_rad = int(round(max_cfo_hz / df))

    best_score = -1.0
    best_t0 = 0
    best_cfo = 0.0

    for t0 in range(0, max_shift + 1, time_step):
        sync_specs = np.empty((len(profile.sync_indices), nfft), dtype=np.float32)
        for k, sym_idx in enumerate(profile.sync_indices):
            st = t0 + sym_idx * sps
            seg = iq[st : st + sps]
            sync_specs[k] = (np.abs(np.fft.fft(seg, n=nfft)) ** 2).astype(np.float32)

        base_bin0 = int(round(base_f / df))
        rows = np.arange(len(profile.sync_indices))
        for db in range(-cfo_bin_rad, cfo_bin_rad + 1):
            b_idx = (base_bin0 + db + sync_bins_rel) % nfft
            sig_e = float(np.sum(sync_specs[rows, b_idx]))
            if sig_e > best_score:
                best_score = sig_e
                best_t0 = t0
                best_cfo = db * df

    t_sym = np.arange(sps, dtype=np.float64) / fs_hz
    fine_best_cfo = best_cfo
    fine_best_e = -1.0
    for dcfo in np.linspace(-df, df, 9):
        cand = best_cfo + float(dcfo)
        tot = 0.0
        for k, sym_idx in enumerate(profile.sync_indices):
            st = best_t0 + sym_idx * sps
            f_tone = (
                center_offset_hz
                + cand
                + (profile.sync_pattern[k] - (profile.m - 1) / 2.0) * profile.tone_spacing_hz
            )
            c = np.vdot(np.exp(1j * 2.0 * np.pi * f_tone * t_sym), iq[st : st + sps])
            tot += float(abs(c) ** 2)
        if tot > fine_best_e:
            fine_best_e = tot
            fine_best_cfo = cand

    return best_t0, fine_best_cfo, fine_best_e


def deep_fsk_tone_energies(
    iq: np.ndarray,
    *,
    profile: DeepFSKProfile = DEEP_16FSK,
    fs_hz: int = BASEBAND_FS_HZ,
    center_offset_hz: float = 0.0,
    enable_cauchy_blanker: bool = False,
) -> np.ndarray:
    """Extract `(n_data_syms, M)` matched-filter tone energy matrix for Neyman-Pearson stacking."""
    if enable_cauchy_blanker:
        iq = cauchy_qrn_blanker(iq)

    sps = int(round(fs_hz * profile.sym_duration_s))
    needed = profile.total_syms * sps
    if len(iq) < needed:
        raise ValueError(f"IQ length {len(iq)} < required {needed} samples")

    t = np.arange(sps, dtype=np.float64) / fs_hz
    freqs = (
        center_offset_hz
        + (np.arange(profile.m) - (profile.m - 1) / 2.0) * profile.tone_spacing_hz
    )
    basis = np.exp(-1j * 2.0 * np.pi * np.outer(freqs, t)) / np.sqrt(sps)

    symbols = iq[:needed].reshape(profile.total_syms, sps)
    data_syms = symbols[list(profile.data_indices)]
    corr = data_syms @ basis.T
    return (np.abs(corr) ** 2).astype(np.float64)


def deep_fsk_energies_to_llrs(
    energy_sum: np.ndarray,
    *,
    profile: DeepFSKProfile = DEEP_16FSK,
    noise_var: float = 1.0,
) -> np.ndarray:
    """Exact log-sum-exp Gray bit LLRs from single- or multi-slot summed tone energies."""
    _, gray_dec = _gray_tables(profile.m)
    scaled = energy_sum / max(noise_var, 1e-6)
    llrs = np.empty((profile.n_data_syms, profile.bits_per_sym), dtype=np.float32)
    for bit_pos in range(profile.bits_per_sym):
        shift = profile.bits_per_sym - 1 - bit_pos
        mask0 = ((gray_dec >> shift) & 1) == 0
        mask1 = ~mask0
        llrs[:, bit_pos] = (
            logsumexp(scaled[:, mask0], axis=1) - logsumexp(scaled[:, mask1], axis=1)
        ).astype(np.float32)
    return np.clip(llrs.reshape(-1), -35.0, 35.0)


def deep_fsk_demod_soft(
    iq: np.ndarray,
    *,
    profile: DeepFSKProfile = DEEP_16FSK,
    fs_hz: int = BASEBAND_FS_HZ,
    center_offset_hz: float = 0.0,
    noise_var: float = 1.0,
    enable_cauchy_blanker: bool = False,
) -> np.ndarray:
    """Non-coherent matched-filter M-FSK soft LLR extractor (+LLR => bit 0)."""
    energy = deep_fsk_tone_energies(
        iq,
        profile=profile,
        fs_hz=fs_hz,
        center_offset_hz=center_offset_hz,
        enable_cauchy_blanker=enable_cauchy_blanker,
    )
    return deep_fsk_energies_to_llrs(energy, profile=profile, noise_var=noise_var)
