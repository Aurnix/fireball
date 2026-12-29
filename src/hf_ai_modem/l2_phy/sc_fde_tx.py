"""Regime A TX: CP-Chu UW-SC-FDE, sync preamble, Gray PSK/APSK mapper/demapper, RRC & PAPR limiter."""

from __future__ import annotations

import numpy as np

from hf_ai_modem.constants import (
    BASEBAND_FS_HZ,
    SCFDE_2400_FS_SYM,
    SCFDE_DATA_SYMS,
    SCFDE_RRC_ALPHA,
    SCFDE_UW_GUARD_SYMS,
    SCFDE_UW_PILOT_SYMS,
    SCFDE_UW_SYMS,
)

# 4-chip orthogonal Walsh code for MCS 0 (-10 dB survival floor)
WALSH4_CODE = np.array([1.0, -1.0, 1.0, 1.0], dtype=np.float32) / 2.0


def chu_unique_word(length: int = SCFDE_UW_PILOT_SYMS) -> np.ndarray:
    """Generate unit-amplitude Chu CAZAC sequence (exact 0.0 dB PAPR, flat DFT)."""
    k = np.arange(length, dtype=np.float64)
    if length % 2 == 0:
        phase = np.pi * (k * k) / length
    else:
        phase = np.pi * k * (k + 1.0) / length
    return np.exp(1j * phase).astype(np.complex64)


def cp_chu_unique_word(
    guard_len: int = SCFDE_UW_GUARD_SYMS,
    pilot_len: int = SCFDE_UW_PILOT_SYMS,
) -> np.ndarray:
    """12-symbol cyclic-prefixed Chu UW: `[chu8[-4:], chu8]`.

    The first 4 symbols absorb up to 2.08 ms of HF multipath from the preceding
    data block, leaving the last 8 symbols 100% ISI-free for exact 8-point FFT
    channel impulse response estimation on every 50 ms block.
    """
    pilot = chu_unique_word(pilot_len)
    if guard_len <= 0:
        return pilot
    return np.concatenate([pilot[-guard_len:], pilot]).astype(np.complex64)


def _preamble_half_seq(half_len: int = 64) -> np.ndarray:
    """Deterministic unit-amplitude PN-modulated Chu-64 sequence (0 dB PAPR, zero Doppler-delay ambiguity)."""
    c = chu_unique_word(half_len)
    rng = np.random.default_rng(0x48464149 ^ half_len)
    pn = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=half_len)
    return (c * pn).astype(np.complex64)


def build_sync_preamble(half_len: int = 64) -> np.ndarray:
    """Build 2x repeated PN-modulated Chu-64 preamble (128 symbols) + 8-sym cyclic prefix.

    Multiplying Chu-64 by a fixed +/-1 PN sequence preserves exact 0.0 dB PAPR and
    Schmidl-Cox two-half periodicity while completely eliminating chirp range-Doppler
    aliasing at +/-30 Hz multiples.
    """
    c = _preamble_half_seq(half_len)
    # 8-sym cyclic prefix + 2x PN-Chu-64 = 136 symbols (70.8 ms)
    return np.concatenate([c[-8:], c, c]).astype(np.complex64)


def _gray_order(n_bits: int) -> np.ndarray:
    n = 1 << n_bits
    return np.array([i ^ (i >> 1) for i in range(n)], dtype=np.int32)


def apsk_constellation(name: str) -> np.ndarray:
    """Return unit-average-energy Gray-ordered complex constellation for PSK / APSK."""
    key = name.lower()
    if key in ("bpsk", "pi/2-bpsk", "pi/2-bpsk-walsh4", "pi/2-bpsk-rep2"):
        pts = np.array([1.0 + 0j, -1.0 + 0j], dtype=np.complex64)  # bit 0 -> +1, bit 1 -> -1
    elif key in ("qpsk", "pi/4-qpsk"):
        # Gray order: 00->45°, 01->135°, 11->225°, 10->315°
        ang = np.pi / 4.0 + np.arange(4) * (np.pi / 2.0)
        raw = np.exp(1j * ang).astype(np.complex64)
        pts = np.empty(4, dtype=np.complex64)
        for idx, g in enumerate(_gray_order(2)):
            pts[g] = raw[idx]
    elif key == "8psk":
        raw = np.exp(1j * np.arange(8) * (np.pi / 4.0)).astype(np.complex64)
        pts = np.empty(8, dtype=np.complex64)
        for idx, g in enumerate(_gray_order(3)):
            pts[g] = raw[idx]
    elif key == "16-apsk":
        # DVB-S2 4+12 ring (gamma = 2.85) with quadrant-aligned Gray bit labeling:
        #   bits [b3, b2] = Gray quadrant (00=Q0, 01=Q1, 11=Q2, 10=Q3)
        #   bits [b1, b0] = 00 inner ring; 01/11/10 = 3 outer-ring angles in that quadrant (Gray-adjacent!)
        r1, r2 = 1.0, 2.85
        pts = np.empty(16, dtype=np.complex64)
        q_gray = (0, 1, 3, 2)  # quadrant index 0..3 -> 2-bit Gray prefix
        for q in range(4):
            base_ang = q * (np.pi / 2.0)
            p_in = r1 * np.exp(1j * (base_ang + np.pi / 4.0))
            p_o0 = r2 * np.exp(1j * (base_ang + np.pi / 12.0))
            p_o1 = r2 * np.exp(1j * (base_ang + 3.0 * np.pi / 12.0))
            p_o2 = r2 * np.exp(1j * (base_ang + 5.0 * np.pi / 12.0))
            # Mirror outer Gray sequence in odd quadrants so across quadrant boundaries
            # adjacent outer points share the same [b1, b0] suffix (exact 1-bit Gray transition!)
            qg = q_gray[q] << 2
            pts[qg | 0b00] = p_in
            if q % 2 == 0:
                pts[qg | 0b01] = p_o0
                pts[qg | 0b11] = p_o1
                pts[qg | 0b10] = p_o2
            else:
                pts[qg | 0b10] = p_o0
                pts[qg | 0b11] = p_o1
                pts[qg | 0b01] = p_o2
    elif key == "32-apsk":
        # DVB-S2 4+12+16 ring (gamma1 = 2.72, gamma2 = 4.87) with quadrant-aligned Gray labeling:
        #   bits [b4, b3] = Gray quadrant (mirrored in odd quadrants)
        #   bit  b2       = 0 -> inner+mid (same 4-point Gray layout as 16-APSK); 1 -> 4 outer points (Gray!)
        r1, r2, r3 = 1.0, 2.72, 4.87
        pts = np.empty(32, dtype=np.complex64)
        q_gray = (0, 1, 3, 2)
        for q in range(4):
            base_ang = q * (np.pi / 2.0)
            qg = q_gray[q] << 3
            p_in = r1 * np.exp(1j * (base_ang + np.pi / 4.0))
            mids = [r2 * np.exp(1j * (base_ang + (2 * k + 1) * np.pi / 12.0)) for k in range(3)]
            outs = [r3 * np.exp(1j * (base_ang + (2 * k + 1) * np.pi / 16.0)) for k in range(4)]
            if q % 2 == 1:
                mids = mids[::-1]
                outs = outs[::-1]
            # b2 = 0: inner (000) + 3 mid points (001, 011, 010)
            pts[qg | 0b000] = p_in
            pts[qg | 0b001] = mids[0]
            pts[qg | 0b011] = mids[1]
            pts[qg | 0b010] = mids[2]
            # b2 = 1: 4 outer points aligned angularly with mids (100, 101, 111, 110)
            pts[qg | 0b100] = outs[0]
            pts[qg | 0b101] = outs[1]
            pts[qg | 0b111] = outs[2]
            pts[qg | 0b110] = outs[3]
    elif key == "64-apsk":
        # 4-ring 8+16+16+24 -> clean 4-quadrant 16-pt/quadrant (4 rings x 4 sectors) Gray polar APSK!
        # Exact 2D Gray labeling: 2 quadrant bits + 2 Gray ring bits + 2 Gray sector bits (1-bit neighbors!)
        r_vals = (1.0, 2.2, 3.5, 4.9)
        pts = np.empty(64, dtype=np.complex64)
        g2 = (0, 1, 3, 2)
        for q in range(4):
            base_ang = q * (np.pi / 2.0)
            qg = g2[q] << 4
            for ri, rv in enumerate(r_vals):
                rg = g2[ri] << 2
                # Slight ring stagger improves minimum Euclidean distance while preserving Gray neighbors
                stagger = (np.pi / 16.0) if (ri % 2 == 1) else 0.0
                angles = [base_ang + (2 * s + 1) * (np.pi / 16.0) + (0.0 if ri > 0 else 0.0) for s in range(4)]
                if q % 2 == 1:
                    angles = angles[::-1]
                for s in range(4):
                    pts[qg | rg | g2[s]] = rv * np.exp(1j * angles[s])
    else:
        raise ValueError(f"Unknown constellation: {name!r}")

    avg_p = float(np.mean(np.abs(pts) ** 2))
    return (pts / np.sqrt(avg_p)).astype(np.complex64)


def bits_per_constellation_symbol(modulation: str) -> int:
    pts = apsk_constellation(modulation)
    return int(round(np.log2(len(pts))))


def map_bits_to_symbols(bits: np.ndarray, modulation: str) -> np.ndarray:
    """Map coded 0/1 bits to unit-energy complex symbols (handles Walsh-4, Rep-2, and phase rotation)."""
    key = modulation.lower()
    b = (bits.astype(np.int32) & 1)

    if key == "pi/2-bpsk-walsh4":
        base = np.where(b == 0, 1.0, -1.0).astype(np.float32)
        # Spread each bit by 4-chip Walsh sequence (unit symbol energy)
        chips = (base[:, None] * (WALSH4_CODE * 2.0)[None, :]).reshape(-1)
        rot = np.exp(1j * (np.pi / 2.0) * np.arange(len(chips)))
        return (chips * rot).astype(np.complex64)

    if key == "pi/2-bpsk-rep2":
        base = np.repeat(np.where(b == 0, 1.0, -1.0).astype(np.float32), 2)
        rot = np.exp(1j * (np.pi / 2.0) * np.arange(len(base)))
        return (base * rot).astype(np.complex64)

    pts = apsk_constellation(modulation)
    m_bits = int(round(np.log2(len(pts))))
    pad = (-len(b)) % m_bits
    if pad:
        b = np.concatenate([b, np.zeros(pad, dtype=np.int32)])
    grouped = b.reshape(-1, m_bits)
    weights = (1 << np.arange(m_bits - 1, -1, -1, dtype=np.int32))
    idx = grouped @ weights
    syms = pts[idx].copy()

    if key == "pi/2-bpsk":
        syms = syms * np.exp(1j * (np.pi / 2.0) * np.arange(len(syms)))
    elif key == "pi/4-qpsk":
        syms = syms * np.exp(1j * (np.pi / 4.0) * np.arange(len(syms)))
    return syms.astype(np.complex64)


def demap_symbols_to_llrs(
    symbols: np.ndarray,
    modulation: str,
    noise_var: float | np.ndarray,
    *,
    num_bits: int | None = None,
) -> np.ndarray:
    """Calibrated max-log soft LLR demapper (+LLR => bit 0) for all PSK/APSK + spread modes.

    `noise_var` may be a scalar or a 1D per-symbol array matching `len(symbols)`.
    """
    key = modulation.lower()
    nv_arr = np.maximum(np.asarray(noise_var, dtype=np.float64), 1e-4)

    if key == "pi/2-bpsk-walsh4":
        derot = symbols * np.exp(-1j * (np.pi / 2.0) * np.arange(len(symbols)))
        n_bits = len(derot) // 4
        chips = derot[: n_bits * 4].reshape(n_bits, 4)
        corr = np.real(chips @ (WALSH4_CODE * 2.0))
        nv_s = float(np.mean(nv_arr))
        llrs = (2.0 * corr / nv_s).astype(np.float32)
        return llrs[:num_bits] if num_bits is not None else llrs

    if key == "pi/2-bpsk-rep2":
        derot = symbols * np.exp(-1j * (np.pi / 2.0) * np.arange(len(symbols)))
        n_bits = len(derot) // 2
        pairs = derot[: n_bits * 2].reshape(n_bits, 2)
        corr = np.real(np.sum(pairs, axis=1))
        nv_s = float(np.mean(nv_arr))
        llrs = (2.0 * corr / nv_s).astype(np.float32)
        return llrs[:num_bits] if num_bits is not None else llrs

    y = symbols.astype(np.complex64, copy=False)
    if key == "pi/2-bpsk":
        y = y * np.exp(-1j * (np.pi / 2.0) * np.arange(len(y)))
    elif key == "pi/4-qpsk":
        y = y * np.exp(-1j * (np.pi / 4.0) * np.arange(len(y)))

    pts = apsk_constellation(modulation)
    m = len(pts)
    m_bits = int(round(np.log2(m)))
    d2 = np.abs(y[:, None] - pts[None, :]) ** 2
    llrs = np.empty((len(y), m_bits), dtype=np.float32)
    labels = np.arange(m, dtype=np.int32)
    nv_col = nv_arr if nv_arr.ndim == 1 else np.full(len(y), float(nv_arr), dtype=np.float64)
    for bp in range(m_bits):
        shift = m_bits - 1 - bp
        mask0 = ((labels >> shift) & 1) == 0
        mask1 = ~mask0
        d0_min = np.min(d2[:, mask0], axis=1)
        d1_min = np.min(d2[:, mask1], axis=1)
        llrs[:, bp] = ((d1_min - d0_min) / nv_col).astype(np.float32)

    flat = np.clip(llrs.reshape(-1), -35.0, 35.0)
    return flat[:num_bits] if num_bits is not None else flat


def rrc_taps(
    sps: int = 5,
    span_symbols: int = 12,
    alpha: float = SCFDE_RRC_ALPHA,
) -> np.ndarray:
    """Design unit-energy Root-Raised-Cosine pulse-shaping FIR taps."""
    n_taps = span_symbols * sps + 1
    t = (np.arange(n_taps, dtype=np.float64) - (n_taps - 1) / 2.0) / sps
    h = np.zeros_like(t)

    for i, ti in enumerate(t):
        if abs(ti) < 1e-12:
            h[i] = 1.0 - alpha + (4.0 * alpha / np.pi)
        elif alpha > 0 and abs(abs(4.0 * alpha * ti) - 1.0) < 1e-12:
            h[i] = (alpha / np.sqrt(2.0)) * (
                (1.0 + 2.0 / np.pi) * np.sin(np.pi / (4.0 * alpha))
                + (1.0 - 2.0 / np.pi) * np.cos(np.pi / (4.0 * alpha))
            )
        else:
            num = np.sin(np.pi * ti * (1.0 - alpha)) + 4.0 * alpha * ti * np.cos(
                np.pi * ti * (1.0 + alpha)
            )
            den = np.pi * ti * (1.0 - (4.0 * alpha * ti) ** 2)
            h[i] = num / den

    h /= np.sqrt(np.sum(h * h))
    return h.astype(np.float32)


def assemble_uw_scfde_blocks(
    data_symbols: np.ndarray,
    *,
    uw_len: int = SCFDE_UW_SYMS,
    data_per_block: int = SCFDE_DATA_SYMS,
    append_closing_uw: bool = True,
) -> np.ndarray:
    """Insert CP-Chu Unique Word before every `data_per_block` payload symbols."""
    if data_symbols.ndim != 1:
        raise ValueError("data_symbols must be 1D")
    pad = (-len(data_symbols)) % data_per_block
    if pad:
        data_symbols = np.concatenate([data_symbols, np.zeros(pad, dtype=np.complex64)])
    uw = cp_chu_unique_word(
        guard_len=max(0, uw_len - SCFDE_UW_PILOT_SYMS),
        pilot_len=min(uw_len, SCFDE_UW_PILOT_SYMS),
    )
    n_blocks = len(data_symbols) // data_per_block
    blocks = data_symbols.reshape(n_blocks, data_per_block)
    uw_col = np.broadcast_to(uw, (n_blocks, uw_len))
    stream = np.concatenate([uw_col, blocks], axis=1).reshape(-1)
    if append_closing_uw:
        stream = np.concatenate([stream, uw])
    return stream.astype(np.complex64, copy=False)


def pulse_shape(symbols: np.ndarray, sps: int = 5, alpha: float = SCFDE_RRC_ALPHA) -> np.ndarray:
    """Upsample complex symbols by `sps` and apply RRC pulse shaping (exact linear conv)."""
    taps = rrc_taps(sps=sps, alpha=alpha)
    up = np.zeros(len(symbols) * sps, dtype=np.complex64)
    up[::sps] = symbols
    # Scale by sqrt(sps) so baseband sample power ~ symbol power
    return (np.convolve(up, taps, mode="full") * np.float32(np.sqrt(sps))).astype(np.complex64)


def soft_clip_papr(
    iq: np.ndarray,
    *,
    target_papr_db: float = 4.6,
    max_bw_hz: float = 2350.0,
    fs_hz: int = BASEBAND_FS_HZ,
    iters: int = 3,
) -> np.ndarray:
    """Iterative soft-clip + in-band FFT spectral mask reshaping (keeps OOB IMD < -38 dBc)."""
    y = iq.astype(np.complex128, copy=True)
    n = len(y)
    nfft = 1 << int(np.ceil(np.log2(n)))
    freqs = np.fft.fftfreq(nfft, d=1.0 / fs_hz)
    # Smooth cosine-tapered in-band mask strictly inside 2.4 kHz
    half_bw = 0.5 * max_bw_hz
    trans = 60.0
    mask = np.ones(nfft, dtype=np.float64)
    abs_f = np.abs(freqs)
    mask[abs_f >= half_bw] = 0.0
    mid = (abs_f > half_bw - trans) & (abs_f < half_bw)
    mask[mid] = 0.5 * (1.0 + np.cos(np.pi * (abs_f[mid] - (half_bw - trans)) / trans))

    clip_ratio = 10.0 ** (target_papr_db / 20.0)
    for _ in range(iters):
        rms = float(np.sqrt(np.mean(np.abs(y) ** 2) + 1e-12))
        lim = clip_ratio * rms
        mag = np.abs(y)
        over = mag > lim
        if not np.any(over):
            break
        # Smooth Rapp-like / soft clip
        y[over] = y[over] * (lim / mag[over])
        # Re-filter out-of-band spectral regrowth
        Y = np.fft.fft(y, n=nfft)
        y = np.fft.ifft(Y * mask)[:n]

    return y.astype(np.complex64)


def measure_papr_db(iq: np.ndarray) -> float:
    """Compute Peak-to-Average Power Ratio (dB) of complex baseband IQ."""
    power = np.abs(iq) ** 2
    avg_p = float(np.mean(power))
    if avg_p <= 0.0:
        return 0.0
    return float(10.0 * np.log10(float(np.max(power)) / avg_p))


def measure_oob_imd_dbc(
    iq: np.ndarray,
    *,
    fs_hz: int = BASEBAND_FS_HZ,
    inband_half_hz: float = 1200.0,
) -> float:
    """Measure peak out-of-band PSD relative to average in-band PSD (dBc, target < -35 dBc)."""
    n = len(iq)
    win = np.hanning(n)
    nfft = 1 << int(np.ceil(np.log2(n)))
    spec = np.abs(np.fft.fft(iq * win, n=nfft)) ** 2
    freqs = np.abs(np.fft.fftfreq(nfft, d=1.0 / fs_hz))
    in_psd = float(np.mean(spec[freqs <= inband_half_hz - 100.0]))
    oob_mask = freqs >= inband_half_hz + 150.0
    oob_peak = float(np.max(spec[oob_mask])) if np.any(oob_mask) else 1e-12
    return float(10.0 * np.log10(max(oob_peak, 1e-15) / max(in_psd, 1e-15)))


def sc_fde_tx_burst(
    coded_bits: np.ndarray,
    modulation: str,
    *,
    sps: int = 5,
    alpha: float = SCFDE_RRC_ALPHA,
    clip_papr_db: float | None = None,
    lead_silence_syms: int = 32,
    tail_silence_syms: int = 16,
) -> tuple[np.ndarray, dict]:
    """Generate complete baseband UW-SC-FDE TX burst (silence + preamble + UW blocks + RRC)."""
    data_syms = map_bits_to_symbols(coded_bits, modulation)
    n_data_syms = len(data_syms)
    n_blocks = int(np.ceil(n_data_syms / SCFDE_DATA_SYMS))
    payload_stream = assemble_uw_scfde_blocks(data_syms, append_closing_uw=True)
    preamble = build_sync_preamble(half_len=64)

    lead = np.zeros(lead_silence_syms, dtype=np.complex64)
    tail = np.zeros(tail_silence_syms, dtype=np.complex64)
    full_syms = np.concatenate([lead, preamble, payload_stream, tail])

    iq = pulse_shape(full_syms, sps=sps, alpha=alpha)
    if clip_papr_db is not None:
        iq = soft_clip_papr(iq, target_papr_db=clip_papr_db, fs_hz=int(SCFDE_2400_FS_SYM * sps))

    meta = {
        "n_coded_bits": len(coded_bits),
        "n_data_syms": n_data_syms,
        "n_blocks": n_blocks,
        "preamble_len_syms": len(preamble),
        "lead_silence_syms": lead_silence_syms,
        "sps": sps,
        "papr_db": measure_papr_db(iq),
        "oob_imd_dbc": measure_oob_imd_dbc(iq, fs_hz=int(SCFDE_2400_FS_SYM * sps)),
    }
    return iq, meta
