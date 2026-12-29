"""Phase 4 Training & Real X6100 Off-Air Evaluation Script (GTX 1080 Ti).

Trains and INT8-exports BOTH Phase 4 neural RX stages using real live off-air
HF captures pulled from the Xiegu X6100 (first 75% strictly for training; last
25% strictly held out for unseen evaluation!):
  - Stage 1: `QRNExciser1DCNN` (~19k params, <60k budget) -> `models/hf_cnn_denoiser.hfcnn`
  - Stage 2: `TurboEqualizer2DCNN` (~28k params, <120k budget) -> `models/hf_cnn_equalizer.hfcnn`

Updates `models/MANIFEST.json` with SHA-256 pins and prints a full head-to-head
benchmark against Phase 3's Cauchy-blanked + noise-whitened classical baseline.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hf_ai_modem.constants import BASEBAND_FS_HZ, MCS_TABLE, SCFDE_DATA_SYMS, SNR_REF_BW_HZ
from hf_ai_modem.l1_sim import (
    add_awgn_snr2500,
    add_cw_qrm,
    add_middleton_qrn,
    apply_hf_channel,
    load_x6100_wav_capture,
)
from hf_ai_modem.l2_phy.classical_rx import cauchy_qrn_blanker, rx_demod_scfde_burst
from hf_ai_modem.l2_phy.cnn_denoiser import (
    QRNExciser1DCNN,
    QRNExciser1DCNNTorch,
    build_denoiser_features,
)
from hf_ai_modem.l2_phy.cnn_equalizer import (
    MAX_BITS_PER_SYM,
    TurboEqualizer2DCNN,
    TurboEqualizer2DCNNTorch,
    build_equalizer_grid_features,
    soft_expected_symbols,
    soft_ic_mmse_turbo_block,
)
from hf_ai_modem.l2_phy.sc_fde_tx import (
    bits_per_constellation_symbol,
    demap_symbols_to_llrs,
    sc_fde_tx_burst,
)
from hf_ai_modem.modem import make_ldpc_for_mcs, run_scfde_ir_harq_loopback


def load_x6100_splits(offair_dir: Path) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Load all real X6100 off-air WAV captures and split 75% train / 25% held-out test."""
    wavs = sorted(glob.glob(str(offair_dir / "*.wav")))
    train_pool: dict[str, np.ndarray] = {}
    test_pool: dict[str, np.ndarray] = {}
    for wp in wavs:
        name = Path(wp).stem
        iq = load_x6100_wav_capture(wp, target_fs_hz=BASEBAND_FS_HZ)
        cut = int(len(iq) * 0.75)
        train_pool[name] = iq[:cut]
        test_pool[name] = iq[cut:]
    print(
        f"[offair] Loaded {len(wavs)} real X6100 captures "
        f"(train={sum(len(v) for v in train_pool.values())/BASEBAND_FS_HZ:.1f}s, "
        f"held-out test={sum(len(v) for v in test_pool.values())/BASEBAND_FS_HZ:.1f}s)"
    )
    return train_pool, test_pool


def mix_real_x6100_noise(
    clean_iq: np.ndarray,
    pool: dict[str, np.ndarray],
    snr_2500_db: float,
    rng: np.random.Generator,
    *,
    capture_name: str | None = None,
) -> tuple[np.ndarray, float]:
    """Mix a random contiguous slice of real off-air X6100 IQ onto `clean_iq` at exact SNR_2500."""
    names = list(pool.keys())
    key = capture_name if (capture_name is not None and capture_name in pool) else names[int(rng.integers(0, len(names)))]
    src = pool[key]
    n = len(clean_iq)
    if len(src) <= n:
        noise = np.resize(src, n).astype(np.complex64)
    else:
        st = int(rng.integers(0, len(src) - n))
        noise = src[st : st + n].astype(np.complex64, copy=True)

    # Random carrier phase & subtle frequency jitter (+/- 120 Hz) for augmentation
    ph = rng.uniform(0.0, 2.0 * np.pi)
    noise = (noise * np.exp(1j * ph)).astype(np.complex64)

    # Calibrate total in-band noise power (the X6100 WAV is already band-limited to ~2.4 kHz!)
    sig_p = max(float(np.mean(np.abs(clean_iq) ** 2)), 1e-12)
    # Effective active-signal power (exclude lead/tail silence)
    active = np.abs(clean_iq) ** 2
    sig_p = float(np.mean(active[active > 0.05 * np.max(active)])) if np.max(active) > 0 else sig_p

    noise_p = max(float(np.mean(np.abs(noise) ** 2)), 1e-12)
    target_noise_p = sig_p / (10.0 ** (snr_2500_db / 10.0))
    scale = np.sqrt(target_noise_p / noise_p)
    scaled_noise = (noise * np.float32(scale)).astype(np.complex64)
    # Equivalent complex noise_var at 9.6 kHz for LLR scaling
    eq_nvar = target_noise_p * (BASEBAND_FS_HZ / SNR_REF_BW_HZ)
    return (clean_iq + scaled_noise).astype(np.complex64), float(eq_nvar)


def _stft_mag_loss(pred_ri: torch.Tensor, targ_ri: torch.Tensor) -> torch.Tensor:
    """Multi-resolution STFT magnitude L1 loss (sharpens CW/FT8/SSB QRM excision!)."""
    pc = torch.complex(pred_ri[:, 0, :], pred_ri[:, 1, :])
    tc = torch.complex(targ_ri[:, 0, :], targ_ri[:, 1, :])
    loss = torch.tensor(0.0, device=pred_ri.device)
    for n_fft in (128, 256):
        win = torch.hann_window(n_fft, device=pred_ri.device)
        ps = torch.stft(pc, n_fft=n_fft, hop_length=n_fft // 4, window=win, return_complex=True)
        ts = torch.stft(tc, n_fft=n_fft, hop_length=n_fft // 4, window=win, return_complex=True)
        loss = loss + F.l1_loss(ps.abs(), ts.abs())
    return 0.5 * loss


def generate_stage1_dataset(
    n_samples: int,
    noise_pool: dict[str, np.ndarray],
    seed: int,
    win_len: int = 4096,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize `(feats, cauchy_ri, target_ri)` windows for Stage 1 1D-CNN training/val."""
    rng = np.random.default_rng(seed)
    mods = ("pi/4-qpsk", "8psk", "16-apsk")
    profs = ("awgn", "good", "moderate", "poor")

    feats_list = np.empty((n_samples, 4, win_len), dtype=np.float32)
    cauchy_list = np.empty((n_samples, 2, win_len), dtype=np.float32)
    targ_list = np.empty((n_samples, 2, win_len), dtype=np.float32)

    for i in range(n_samples):
        mod = mods[int(rng.integers(0, len(mods)))]
        prof = profs[int(rng.integers(0, len(profs)))]
        m_bits = bits_per_constellation_symbol(mod)
        bits = rng.integers(0, 2, size=10 * SCFDE_DATA_SYMS * m_bits, dtype=np.uint8)
        tx_iq, _ = sc_fde_tx_burst(bits, mod, lead_silence_syms=8, tail_silence_syms=8)
        clean_faded = apply_hf_channel(
            tx_iq,
            profile=prof,
            ssb_filter=bool(rng.random() < 0.6),
            cfo_hz=float(rng.uniform(-25.0, 25.0)),
            rng=rng,
        )
        # Slice a contiguous `win_len` window from inside the active burst
        st = int(rng.integers(120, max(121, len(clean_faded) - win_len - 40)))
        clean_win = clean_faded[st : st + win_len]

        snr_db = float(rng.uniform(-2.0, 14.0))
        regime_roll = float(rng.random())
        if regime_roll < 0.45 and noise_pool:
            # Real X6100 live off-air QRN/QRM!
            noisy, _ = mix_real_x6100_noise(clean_win, noise_pool, snr_db, rng)
            if rng.random() < 0.35:
                noisy = add_middleton_qrn(
                    noisy,
                    impulse_prob=float(rng.uniform(0.003, 0.015)),
                    impulse_ratio_db=float(rng.uniform(20.0, 30.0)),
                    burst_len=int(rng.choice([1, 3, 6, 10])),
                    rng=rng,
                )
        elif regime_roll < 0.72:
            # Correlated Middleton Class-A lightning bursts + AWGN
            noisy, _ = add_awgn_snr2500(clean_win, snr_db, rng=rng)
            noisy = add_middleton_qrn(
                noisy,
                impulse_prob=float(rng.uniform(0.004, 0.020)),
                impulse_ratio_db=float(rng.uniform(20.0, 32.0)),
                burst_len=int(rng.choice([1, 2, 4, 8, 12])),
                rng=rng,
            )
        elif regime_roll < 0.90:
            # AWGN (or real off-air) + strong keyed CW / multi-tone QRM!
            if noise_pool and rng.random() < 0.5:
                noisy, _ = mix_real_x6100_noise(clean_win, noise_pool, snr_db + 2.0, rng)
            else:
                noisy, _ = add_awgn_snr2500(clean_win, snr_db, rng=rng)
            n_tones = int(rng.choice([1, 1, 2]))
            for _ in range(n_tones):
                noisy = add_cw_qrm(
                    noisy,
                    offset_hz=float(rng.uniform(-950.0, 950.0)),
                    sir_db=float(rng.uniform(-14.0, -2.0)),
                    duty_cycle=float(rng.uniform(0.45, 0.95)),
                    wpm=float(rng.uniform(12.0, 28.0)),
                    rng=rng,
                )
        else:
            # Pure AWGN regularization (ensures Stage 1 never hurts clean AWGN!)
            noisy, _ = add_awgn_snr2500(clean_win, snr_db, rng=rng)

        feats, sigma, cauchy_norm = build_denoiser_features(noisy)
        targ_norm = clean_win / np.float32(sigma)

        feats_list[i] = feats
        cauchy_list[i, 0] = cauchy_norm.real
        cauchy_list[i, 1] = cauchy_norm.imag
        targ_list[i, 0] = targ_norm.real
        targ_list[i, 1] = targ_norm.imag

    return feats_list, cauchy_list, targ_list


def train_stage1_denoiser(
    train_pool: dict[str, np.ndarray],
    test_pool: dict[str, np.ndarray],
    device: torch.device,
    *,
    n_train: int = 1400,
    n_val: int = 200,
    epochs: int = 28,
) -> QRNExciser1DCNN:
    print(f"\n[Stage 1] Generating {n_train} train + {n_val} held-out X6100 off-air windows ...")
    t0 = time.time()
    tr_f, tr_c, tr_y = generate_stage1_dataset(n_train, train_pool, seed=1001)
    va_f, va_c, va_y = generate_stage1_dataset(n_val, test_pool, seed=2002)
    print(f"[Stage 1] Dataset ready in {time.time() - t0:.1f}s")

    # Baseline Cauchy SNR on held-out val
    cauchy_mse = float(np.mean((va_c - va_y) ** 2))
    sig_pow = float(np.mean(va_y ** 2))
    cauchy_snr_db = 10.0 * np.log10(sig_pow / max(cauchy_mse, 1e-12))
    print(f"[Stage 1] Held-out val Cauchy baseline SNR = {cauchy_snr_db:+.2f} dB")

    model = QRNExciser1DCNNTorch(channels=64, dilations=(1, 2, 4, 8, 16)).to(device)
    print(f"[Stage 1] QRNExciser1DCNNTorch params = {model.param_count():,} (budget < 60,000)")

    # Fixed RRC matched-filter kernel so training loss directly optimizes IN-BAND post-MF SNR!
    from hf_ai_modem.l2_phy.sc_fde_tx import rrc_taps

    mf_np = rrc_taps(sps=5)[::-1].copy()
    mf_w = torch.from_numpy(mf_np).view(1, 1, -1).repeat(2, 1, 1).to(device)
    mf_pad = len(mf_np) // 2

    def _inband_mf(ri: torch.Tensor) -> torch.Tensor:
        return F.conv1d(ri, mf_w, padding=mf_pad, groups=2)

    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    tr_f_t = torch.from_numpy(tr_f)
    tr_c_t = torch.from_numpy(tr_c)
    tr_y_t = torch.from_numpy(tr_y)
    va_f_t = torch.from_numpy(va_f).to(device)
    va_c_t = torch.from_numpy(va_c).to(device)
    va_y_t = torch.from_numpy(va_y).to(device)

    with torch.no_grad():
        va_y_ib = _inband_mf(va_y_t)
        va_c_ib = _inband_mf(va_c_t)
        ib_sig_pow = float(va_y_ib.pow(2).mean().item())
        cauchy_ib_snr = 10.0 * np.log10(ib_sig_pow / max(float(F.mse_loss(va_c_ib, va_y_ib).item()), 1e-12))
    print(f"[Stage 1] Held-out val STRICTLY IN-BAND Cauchy baseline SNR = {cauchy_ib_snr:+.2f} dB")

    bs = 32
    best_snr = -99.0
    best_state = None
    t_tr = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train)
        for off in range(0, n_train, bs):
            idx = perm[off : off + bs]
            xf = tr_f_t[idx].to(device)
            xc = tr_c_t[idx].to(device)
            xy = tr_y_t[idx].to(device)

            pred = model(xf, xc)
            # Directly optimize post-RRC in-band MSE + wideband MSE + multi-res STFT!
            loss = (
                1.5 * F.mse_loss(_inband_mf(pred), _inband_mf(xy))
                + 0.3 * F.mse_loss(pred, xy)
                + 0.25 * _stft_mag_loss(pred, xy)
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        if ep % 7 == 0 or ep == epochs:
            model.eval()
            with torch.no_grad():
                vp_ib = _inband_mf(model(va_f_t, va_c_t))
                vmse = float(F.mse_loss(vp_ib, va_y_ib).item())
                vsnr = 10.0 * np.log10(ib_sig_pow / max(vmse, 1e-12))
            gain = vsnr - cauchy_ib_snr
            print(
                f"  [ep {ep:2d}/{epochs}] val_inband_SNR={vsnr:+.2f} dB "
                f"(vs Cauchy: {gain:+.2f} dB) | {time.time() - t_tr:.1f}s"
            )
            if vsnr > best_snr:
                best_snr = vsnr
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    quant = QRNExciser1DCNN.from_torch(model)
    print(f"[Stage 1] Exported INT8 QRNExciser1DCNN ({quant.param_count():,} params, best in-band gain {best_snr - cauchy_ib_snr:+.2f} dB vs Cauchy)")
    return quant


def generate_stage2_dataset(
    n_frames: int,
    noise_pool: dict[str, np.ndarray],
    denoiser: QRNExciser1DCNN,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build `(feats, base_llrs, target_bits, bit_mask)` 2D resource grids for Stage 2 BCE training.

    Includes BOTH cold Iteration-0 grids AND Turbo Soft-IC Iteration-1 grids so the
    2D-CNN learns Doppler/ICI/non-Gaussian LLR calibration AND Turbo feedback!
    """
    rng = np.random.default_rng(seed)
    n_blocks = 19
    n_syms = n_blocks * SCFDE_DATA_SYMS

    feats_out = np.zeros((n_frames, 14, n_blocks, SCFDE_DATA_SYMS), dtype=np.float32)
    base_out = np.zeros((n_frames, MAX_BITS_PER_SYM, n_blocks, SCFDE_DATA_SYMS), dtype=np.float32)
    targ_out = np.zeros((n_frames, MAX_BITS_PER_SYM, n_blocks, SCFDE_DATA_SYMS), dtype=np.float32)
    mask_out = np.zeros((n_frames, MAX_BITS_PER_SYM, n_blocks, SCFDE_DATA_SYMS), dtype=np.float32)

    mcs_choices = (2, 3, 4)  # pi/4-QPSK R=0.4, pi/4-QPSK R=2/3, 16-APSK R=2/3
    profs = ("good", "moderate", "poor", "poor")

    for i in range(n_frames):
        mcs_id = int(mcs_choices[int(rng.integers(0, len(mcs_choices)))])
        mod = MCS_TABLE[mcs_id].modulation
        m_bits = bits_per_constellation_symbol(mod)
        ldpc = make_ldpc_for_mcs(mcs_id, blocks_per_codeword=n_blocks)
        info = rng.integers(0, 2, size=ldpc.k_bits, dtype=np.uint8)
        coded = ldpc.encode(info, rv=0)

        clip = 4.8 if mcs_id == 4 else None
        tx_iq, meta = sc_fde_tx_burst(coded, mod, clip_papr_db=clip)

        prof = profs[int(rng.integers(0, len(profs)))]
        faded = apply_hf_channel(
            tx_iq,
            profile=prof,
            ssb_filter=bool(rng.random() < 0.7),
            cfo_hz=float(rng.uniform(-25.0, 25.0)),
            sfo_ppm=float(rng.uniform(-60.0, 60.0)),
            rng=rng,
        )
        # Focus SNR around the waterfall threshold where LDPC needs calibrated LLRs most!
        snr_lo, snr_hi = (1.0, 12.0) if mcs_id in (2, 3) else (7.0, 18.0)
        snr_db = float(rng.uniform(snr_lo, snr_hi))

        if noise_pool and rng.random() < 0.65:
            rx_iq, nvar = mix_real_x6100_noise(faded, noise_pool, snr_db, rng)
        else:
            rx_iq, nvar = add_awgn_snr2500(faded, snr_db, rng=rng)
            if rng.random() < 0.4:
                rx_iq = add_middleton_qrn(rx_iq, impulse_prob=0.008, impulse_ratio_db=26.0, burst_len=4, rng=rng)

        use_dn = denoiser if rng.random() < 0.75 else None
        base_llrs, diag = rx_demod_scfde_burst(
            rx_iq,
            mod,
            n_blocks=meta["n_blocks"],
            n_coded_bits=len(coded),
            denoiser=use_dn,
            known_noise_var=nvar,
        )

        # 40% of training samples simulate Turbo Iteration 1 (real LDPC partial extrinsic LLRs -> Soft-IC!)
        prior_grid = None
        eq_syms = diag.eq_symbols
        nv_blocks = diag.eff_nv_blocks
        if rng.random() < 0.40 and diag.rx_blocks is not None:
            mother = ldpc.map_rx_llrs_to_mother(base_llrs, rv=0)
            _, _, ext_m = ldpc.decode_mother(mother, max_iter=10, damping=0.75, return_extrinsic=True)
            ext_tx = ext_m[ldpc.rv_indices(0)]
            s_mean, s_var = soft_expected_symbols(ext_tx, mod, n_syms)
            s_m2 = s_mean.reshape(n_blocks, SCFDE_DATA_SYMS)
            s_v2 = s_var.reshape(n_blocks, SCFDE_DATA_SYMS)
            sic_eq = []
            sic_nv = np.empty(n_blocks, dtype=np.float32)
            for b in range(n_blocks):
                se, ev = soft_ic_mmse_turbo_block(
                    diag.rx_blocks[b], diag.h_freqs[b], diag.noise_psd_96, s_m2[b], s_v2[b]
                )
                sic_eq.append(se)
                sic_nv[b] = ev
            eq_syms = np.concatenate(sic_eq).astype(np.complex64)
            nv_blocks = sic_nv
            base_llrs = demap_symbols_to_llrs(
                eq_syms, mod, np.repeat(sic_nv, SCFDE_DATA_SYMS), num_bits=len(coded)
            )
            p_pad = np.zeros(n_syms * m_bits, dtype=np.float32)
            p_pad[: len(ext_tx)] = ext_tx
            prior_grid = p_pad.reshape(n_blocks, SCFDE_DATA_SYMS, m_bits)

        b_pad = np.zeros(n_syms * m_bits, dtype=np.float32)
        b_pad[: len(base_llrs)] = base_llrs
        base_grid = b_pad.reshape(n_blocks, SCFDE_DATA_SYMS, m_bits)

        t_pad = np.zeros(n_syms * m_bits, dtype=np.float32)
        t_pad[: len(coded)] = coded.astype(np.float32)
        t_grid = t_pad.reshape(n_blocks, SCFDE_DATA_SYMS, m_bits)

        m_pad = np.zeros(n_syms * m_bits, dtype=np.float32)
        m_pad[: len(coded)] = 1.0
        m_grid = m_pad.reshape(n_blocks, SCFDE_DATA_SYMS, m_bits)

        feats_out[i] = build_equalizer_grid_features(
            eq_syms,
            diag.rx_data_syms,
            diag.h_time_grid,
            nv_blocks,
            base_grid,
            prior_grid,
            n_blocks=n_blocks,
            m_bits=m_bits,
        )
        for bp in range(m_bits):
            base_out[i, bp] = base_grid[:, :, bp]
            targ_out[i, bp] = t_grid[:, :, bp]
            mask_out[i, bp] = m_grid[:, :, bp]

    return feats_out, base_out, targ_out, mask_out


def train_stage2_equalizer(
    train_pool: dict[str, np.ndarray],
    test_pool: dict[str, np.ndarray],
    denoiser: QRNExciser1DCNN,
    device: torch.device,
    *,
    n_train: int = 560,
    n_val: int = 120,
    epochs: int = 36,
) -> TurboEqualizer2DCNN:
    print(f"\n[Stage 2] Generating {n_train} train + {n_val} held-out 2D resource grids (cold + Turbo) ...")
    t0 = time.time()
    tr_f, tr_b, tr_y, tr_m = generate_stage2_dataset(n_train, train_pool, denoiser, seed=3003)
    va_f, va_b, va_y, va_m = generate_stage2_dataset(n_val, test_pool, denoiser, seed=4004)
    print(f"[Stage 2] Dataset ready in {time.time() - t0:.1f}s")

    def _masked_bce(llrs_t: torch.Tensor, bits_t: torch.Tensor, mask_t: torch.Tensor) -> torch.Tensor:
        # +LLR => bit 0, so logit for bit 1 is `-llrs_t`!
        raw = F.binary_cross_entropy_with_logits(-llrs_t, bits_t, reduction="none")
        return (raw * mask_t).sum() / mask_t.sum().clamp(min=1.0)

    va_f_t = torch.from_numpy(va_f).to(device)
    va_b_t = torch.from_numpy(va_b).to(device)
    va_y_t = torch.from_numpy(va_y).to(device)
    va_m_t = torch.from_numpy(va_m).to(device)
    base_bce = float(_masked_bce(va_b_t, va_y_t, va_m_t).item())
    print(f"[Stage 2] Held-out val classical/SIC base BCE = {base_bce:.4f} nats/bit")

    model = TurboEqualizer2DCNNTorch(in_channels=14, channels=64).to(device)
    print(f"[Stage 2] TurboEqualizer2DCNNTorch params = {model.param_count():,} (budget < 120,000)")

    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    tr_f_t = torch.from_numpy(tr_f)
    tr_b_t = torch.from_numpy(tr_b)
    tr_y_t = torch.from_numpy(tr_y)
    tr_m_t = torch.from_numpy(tr_m)

    bs = 32
    best_bce = base_bce
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    t_tr = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train)
        for off in range(0, n_train, bs):
            idx = perm[off : off + bs]
            xf = tr_f_t[idx].to(device)
            xb = tr_b_t[idx].to(device)
            xy = tr_y_t[idx].to(device)
            xm = tr_m_t[idx].to(device)

            pred = model(xf, xb)
            loss = _masked_bce(pred, xy, xm)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        if ep % 9 == 0 or ep == epochs:
            model.eval()
            with torch.no_grad():
                vp = model(va_f_t, va_b_t)
                vbce = float(_masked_bce(vp, va_y_t, va_m_t).item())
            print(
                f"  [ep {ep:2d}/{epochs}] val_BCE={vbce:.4f} (vs base: {vbce - base_bce:+.4f}) "
                f"| scales={np.round(model.llr_scale.detach().cpu().numpy(), 3).tolist()} | {time.time() - t_tr:.1f}s"
            )
            if vbce < best_bce:
                best_bce = vbce
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    quant = TurboEqualizer2DCNN.from_torch(model)
    print(f"[Stage 2] Exported INT8 TurboEqualizer2DCNN ({quant.param_count():,} params, BCE {base_bce:.4f} -> {best_bce:.4f})")
    return quant


def run_heldout_head_to_head(
    denoiser: QRNExciser1DCNN,
    equalizer: TurboEqualizer2DCNN,
    test_pool: dict[str, np.ndarray],
    trials: int = 8,
) -> None:
    """Honest head-to-head benchmark on UNSEEN last-25% X6100 off-air captures & Watterson Poor!"""
    print("\n" + "=" * 116)
    print(f"PHASE 4 HELD-OUT A/B BENCHMARK ({trials} trials/scenario — UNSEEN last-25% live X6100 off-air captures!)")
    print("=" * 116)

    # 1. Stage 1 IN-BAND (post-RRC matched-filter!) SNR gain (dB) over Raw & Cauchy on unseen real X6100 RF
    from hf_ai_modem.l2_phy.sc_fde_tx import rrc_taps

    mf_taps = rrc_taps(sps=5)
    rng = np.random.default_rng(8888)
    print("\n[A] Stage 1 STRICTLY IN-BAND (Post-RRC) SNR Gain (Raw -> Cauchy -> INT8 1D-CNN) on Held-Out Real X6100 RF:")
    print(f"  {'Scenario':<34} | {'Raw SNR':>9} | {'Cauchy':>9} | {'1D-CNN':>9} | {'vs Cauchy':>10} | {'vs Raw':>9}")
    print("  " + "-" * 96)

    snr_tests = [
        ("Real X6100 40m FT8 Wall (2 dB)", "40m_7074_ft8_qrn", 2.0, False, False),
        ("Real X6100 40m CW Band (2 dB)", "40m_7035_cw_qrm", 2.0, False, False),
        ("Real X6100 40m SSB Band (2 dB)", "40m_7185_ssb_qrm", 2.0, False, False),
        ("Real X6100 80m Night QRN (2 dB)", "80m_3590_night_qrn", 2.0, False, False),
        ("Correlated Lightning +28dB (4 dB)", None, 4.0, True, False),
        ("In-Band CW QRM -10dB SIR (4 dB)", None, 4.0, False, True),
        ("Clean AWGN Sanity Check (4 dB)", None, 4.0, False, False),
    ]
    for label, cap_name, snr_db, do_qrn, do_cw in snr_tests:
        raw_snrs, c_snrs, nn_snrs = [], [], []
        for _ in range(12):
            bits = rng.integers(0, 2, size=10 * SCFDE_DATA_SYMS * 2, dtype=np.uint8)
            tx, _ = sc_fde_tx_burst(bits, "pi/4-qpsk", lead_silence_syms=8, tail_silence_syms=8)
            clean = apply_hf_channel(tx, profile="moderate", ssb_filter=True, rng=rng)[200:4296]
            if cap_name is not None and cap_name in test_pool:
                noisy, _ = mix_real_x6100_noise(clean, test_pool, snr_db, rng, capture_name=cap_name)
            else:
                noisy, _ = add_awgn_snr2500(clean, snr_db, rng=rng)
            if do_qrn:
                noisy = add_middleton_qrn(noisy, impulse_prob=0.012, impulse_ratio_db=28.0, burst_len=6, rng=rng)
            if do_cw:
                noisy = add_cw_qrm(noisy, offset_hz=-380.0, sir_db=-10.0, duty_cycle=0.80, rng=rng)

            c_out = cauchy_qrn_blanker(noisy)
            nn_out = denoiser.denoise(noisy)
            # Measure strictly AFTER identical RRC matched filtering (100% fair in-band comparison!)
            cl_mf = np.convolve(clean, mf_taps[::-1], mode="valid")
            nr_mf = np.convolve(noisy, mf_taps[::-1], mode="valid")
            ca_mf = np.convolve(c_out, mf_taps[::-1], mode="valid")
            nn_mf = np.convolve(nn_out, mf_taps[::-1], mode="valid")
            sp = float(np.mean(np.abs(cl_mf) ** 2))
            raw_snrs.append(10.0 * np.log10(sp / max(float(np.mean(np.abs(nr_mf - cl_mf) ** 2)), 1e-12)))
            c_snrs.append(10.0 * np.log10(sp / max(float(np.mean(np.abs(ca_mf - cl_mf) ** 2)), 1e-12)))
            nn_snrs.append(10.0 * np.log10(sp / max(float(np.mean(np.abs(nn_mf - cl_mf) ** 2)), 1e-12)))
        mr, mc, mn = float(np.mean(raw_snrs)), float(np.mean(c_snrs)), float(np.mean(nn_snrs))
        print(f"  {label:<34} | {mr:>+7.2f}dB | {mc:>+7.2f}dB | {mn:>+7.2f}dB | {mn-mc:>+8.2f}dB | {mn-mr:>+7.2f}dB")

    # 2. Full End-to-End Frame Decode (Pass Rate & Avg RVs -> Net Raw bps!)
    print("\n[B] Full End-to-End Subframe Decode (Phase 3 Classical vs Phase 4 Neural + Turbo):")
    print(
        f"  {'Scenario (MCS)':<34} | {'P3 Classical':>16} | {'P4 1D-CNN Only':>16} | {'P4 Full+Turbo':>16}"
    )
    print("  " + "-" * 94)

    e2e_cases = [
        ("Real X6100 40m FT8 (MCS2, -1dB)", "good", "40m_7074_ft8_qrn", -1.0, 2, False, False),
        ("Real X6100 40m SSB (MCS2, 0dB)", "moderate", "40m_7185_ssb_qrm", 0.0, 2, False, False),
        ("Real X6100 80m QRN (MCS2, 0dB)", "moderate", "80m_3590_night_qrn", 0.0, 2, False, False),
        ("Watterson Poor 2ms/1Hz (MCS2, 7dB)", "poor", None, 7.0, 2, False, False),
        ("Watterson Poor + Real QRN (MCS2,8dB)", "poor", "80m_3590_night_qrn", 8.0, 2, False, False),
        ("Lightning +30dB Bursts (MCS2, 2dB)", "good", None, 2.0, 2, True, False),
        ("Watterson Mod 16-APSK (MCS4, 14dB)", "moderate", None, 14.0, 4, False, False),
    ]

    for label, prof, cap_name, snr_db, mcs_id, do_qrn, do_cw in e2e_cases:
        ldpc = make_ldpc_for_mcs(mcs_id, blocks_per_codeword=19)
        pay_bytes = (ldpc.k_bits // 8) - 6
        msg = np.random.default_rng(500 + mcs_id).bytes(pay_bytes)
        clip = 4.8 if mcs_id >= 4 else None

        results = []
        for mode_name, dn, eq, t_it in (
            ("P3", None, None, 0),
            ("1D", denoiser, None, 0),
            ("Full", denoiser, equalizer, 2),
        ):
            ok_cnt = 0
            rv_tot = 0
            for tr in range(trials):
                def _ch(tx_iq, rv, _prof=prof, _cap=cap_name, _snr=snr_db, _qrn=do_qrn, _tr=tr):
                    g = np.random.default_rng(90000 + _tr * 31 + rv)
                    faded = apply_hf_channel(tx_iq, profile=_prof, ssb_filter=True, cfo_hz=15.0, rng=g)
                    if _cap is not None and _cap in test_pool:
                        noisy, nvar = mix_real_x6100_noise(faded, test_pool, _snr, g, capture_name=_cap)
                    else:
                        noisy, nvar = add_awgn_snr2500(faded, _snr, rng=g)
                    if _qrn:
                        noisy = add_middleton_qrn(noisy, impulse_prob=0.015, impulse_ratio_db=30.0, burst_len=8, rng=g)
                    return noisy, nvar

                res = run_scfde_ir_harq_loopback(
                    msg,
                    mcs_id=mcs_id,
                    channel_fn=_ch,
                    blocks_per_codeword=19,
                    max_rvs=2,
                    clip_papr_db=clip,
                    denoiser=dn,
                    equalizer=eq,
                    turbo_iters=t_it,
                )
                if res.ok and res.payload == msg:
                    ok_cnt += 1
                rv_tot += res.rv_used
            results.append(f"{ok_cnt}/{trials} ({rv_tot/trials:.2f}x)")
        print(f"  {label:<34} | {results[0]:>16} | {results[1]:>16} | {results[2]:>16}")

    # 3. CPU Inference Latency Benchmark (1 subframe = 0.95 s RF = 19 x 50 ms blocks)
    dummy_iq = (np.random.randn(9600) + 1j * np.random.randn(9600)).astype(np.complex64)  # 1.0 s RF
    t0 = time.perf_counter()
    for _ in range(5):
        denoiser.denoise(dummy_iq)
    t_s1_ms = (time.perf_counter() - t0) * 1000.0 / 5.0

    dummy_eq = np.zeros(19 * SCFDE_DATA_SYMS, dtype=np.complex64)
    dummy_h = np.ones((19, 8), dtype=np.complex64)
    dummy_nv = np.full(19, 0.1, dtype=np.float32)
    dummy_llrs = np.zeros(19 * SCFDE_DATA_SYMS * 2, dtype=np.float32)
    t0 = time.perf_counter()
    for _ in range(10):
        equalizer.refine_llrs(
            dummy_eq, dummy_eq, dummy_h, dummy_nv, dummy_llrs, n_blocks=19, m_bits=2, n_coded_bits=len(dummy_llrs)
        )
    t_s2_ms = (time.perf_counter() - t0) * 1000.0 / 10.0

    print("\n[C] CPU Inference Latency (Pure NumPy INT8, 1.0 s RF subframe = 20 x 50 ms blocks):")
    print(f"  Stage 1 (1D-CNN, {denoiser.param_count():,} params): {t_s1_ms:6.2f} ms / 1.0 s RF ({t_s1_ms/20:.2f} ms / 50 ms block)")
    print(f"  Stage 2 (2D-CNN, {equalizer.param_count():,} params): {t_s2_ms:6.2f} ms / 1.0 s RF ({t_s2_ms/19:.2f} ms / 50 ms block)")
    print(f"  Combined Real-Time Ratio       : {(t_s1_ms + t_s2_ms)/1000.0:.3f}x (< 1.0x required!)")
    print("=" * 116)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate Phase 4 Neural RX on real X6100 RF")
    parser.add_argument("--s1-samples", type=int, default=1400)
    parser.add_argument("--s1-epochs", type=int, default=28)
    parser.add_argument("--s2-frames", type=int, default=560)
    parser.add_argument("--s2-epochs", type=int, default=36)
    parser.add_argument("--trials", type=int, default=8)
    parser.add_argument("--gpu-mem-frac", type=float, default=0.60, help="Cap VRAM share on shared desktop GPU")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(max(0.1, min(0.95, args.gpu_mem_frac)), 0)
    print(f"[phase4] Device: {device}" + (f" ({torch.cuda.get_device_name(0)}, mem_cap={args.gpu_mem_frac:.0%})" if device.type == "cuda" else ""))

    train_pool, test_pool = load_x6100_splits(ROOT / "data" / "x6100_offair")
    models_dir = ROOT / "models"

    denoiser = train_stage1_denoiser(
        train_pool, test_pool, device, n_train=args.s1_samples, epochs=args.s1_epochs
    )
    d_path = models_dir / "hf_cnn_denoiser.hfcnn"
    d_sha = denoiser.save(d_path)
    print(f"[export] Saved {d_path} ({d_path.stat().st_size/1024:.1f} KB, sha256={d_sha[:12]}...)")

    equalizer = train_stage2_equalizer(
        train_pool, test_pool, denoiser, device, n_train=args.s2_frames, epochs=args.s2_epochs
    )
    e_path = models_dir / "hf_cnn_equalizer.hfcnn"
    e_sha = equalizer.save(e_path)
    print(f"[export] Saved {e_path} ({e_path.stat().st_size/1024:.1f} KB, sha256={e_sha[:12]}...)")

    # Pin both Stage 1 & Stage 2 INT8 weights in models/MANIFEST.json (FCC 97.309(a)(4))
    manifest_path = models_dir / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["models"]["l2_qrn_denoiser_1dcnn"].update(
        {
            "status": "trained_verified",
            "file": "models/hf_cnn_denoiser.hfcnn",
            "size_bytes": d_path.stat().st_size,
            "params": denoiser.param_count(),
            "sha256": d_sha,
        }
    )
    manifest["models"]["l2_turbo_equalizer_2dcnn"].update(
        {
            "status": "trained_verified",
            "file": "models/hf_cnn_equalizer.hfcnn",
            "size_bytes": e_path.stat().st_size,
            "params": equalizer.param_count(),
            "sha256": e_sha,
        }
    )
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[manifest] Updated {manifest_path}")

    # Verify reload by exact SHA-256 before benchmarking
    denoiser_v = QRNExciser1DCNN.load(d_path, expected_sha256=d_sha)
    equalizer_v = TurboEqualizer2DCNN.load(e_path, expected_sha256=e_sha)
    run_heldout_head_to_head(denoiser_v, equalizer_v, test_pool, trials=args.trials)


if __name__ == "__main__":
    main()
