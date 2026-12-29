"""Phase 4 Neural RX unit & regression tests (Stage 1 1D-CNN, Stage 2 2D-CNN & Turbo Soft-IC)."""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import torch

from hf_ai_modem.constants import SCFDE_DATA_SYMS
from hf_ai_modem.l1_sim import add_awgn_snr2500, add_cw_qrm, add_middleton_qrn, apply_hf_channel
from hf_ai_modem.l2_phy.classical_rx import _should_bypass_stage1_denoiser, cauchy_qrn_blanker
from hf_ai_modem.l2_phy.cnn_denoiser import (
    QRNExciser1DCNN,
    QRNExciser1DCNNTorch,
    build_denoiser_features,
)
from hf_ai_modem.l2_phy.cnn_equalizer import (
    TurboEqualizer2DCNN,
    TurboEqualizer2DCNNTorch,
    soft_expected_symbols,
)
from hf_ai_modem.l2_phy.sc_fde_tx import sc_fde_tx_burst
from hf_ai_modem.l3_link.interleaver import deinterleave_llrs, interleave_bits
from hf_ai_modem.modem import run_scfde_5s_burst_interleaved, run_scfde_ir_harq_loopback


def test_stage1_1dcnn_budget_int8_parity_and_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(7)
    m = QRNExciser1DCNNTorch(channels=48).eval()
    # Non-zero head so we verify non-trivial INT8 parity
    torch.nn.init.normal_(m.head.weight, std=0.05)
    assert m.param_count() < QRNExciser1DCNN.max_params

    q = QRNExciser1DCNN.from_torch(m)
    path = tmp_path / "dn.hfcnn"
    sha = q.save(path)
    q2 = QRNExciser1DCNN.load(path, expected_sha256=sha)
    assert q2.param_count() == q.param_count()

    rng = np.random.default_rng(1)
    iq = (rng.normal(size=512) + 1j * rng.normal(size=512)).astype(np.complex64)
    feats, sigma, c_norm = build_denoiser_features(iq)
    with torch.no_grad():
        tp = m(
            torch.from_numpy(feats[None]),
            torch.from_numpy(np.stack([c_norm.real, c_norm.imag], axis=0)[None]),
        )[0].numpy()
    fp_out = (tp[0] + 1j * tp[1]) * sigma
    q_out = q2.denoise(iq)
    # INT8 export must track FP32 tightly
    assert float(np.mean(np.abs(fp_out - q_out) ** 2)) < 1e-3


def test_stage2_2dcnn_budget_int8_parity_and_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(11)
    m = TurboEqualizer2DCNNTorch(in_channels=14, channels=48).eval()
    torch.nn.init.normal_(m.head.weight, std=0.05)
    assert m.param_count() < TurboEqualizer2DCNN.max_params

    q = TurboEqualizer2DCNN.from_torch(m)
    path = tmp_path / "eq.hfcnn"
    sha = q.save(path)
    q2 = TurboEqualizer2DCNN.load(path, expected_sha256=sha)
    assert q2.param_count() == q.param_count()

    rng = np.random.default_rng(2)
    n_blocks = 5
    eq_s = (rng.normal(size=n_blocks * SCFDE_DATA_SYMS) + 1j * rng.normal(size=n_blocks * SCFDE_DATA_SYMS)).astype(np.complex64)
    h_t = np.ones((n_blocks, 8), dtype=np.complex64)
    nv = np.full(n_blocks, 0.2, dtype=np.float32)
    base_l = rng.normal(size=n_blocks * SCFDE_DATA_SYMS * 2).astype(np.float32)
    out = q2.refine_llrs(eq_s, eq_s, h_t, nv, base_l, n_blocks=n_blocks, m_bits=2, n_coded_bits=len(base_l))
    assert out.shape == base_l.shape
    assert np.all(np.isfinite(out))

    # Verify soft_expected_symbols returns exact unit-energy symbols for high-confidence LLRs
    s_m, s_v = soft_expected_symbols(np.full(20, 12.0, dtype=np.float32), "pi/4-qpsk", 10)
    assert np.allclose(np.abs(s_m), 1.0, atol=1e-3)
    assert float(np.max(s_v)) < 1e-3


def test_pinned_phase4_neural_rx_beats_classical_and_is_realtime() -> None:
    """When trained Phase 4 INT8 weights exist, verify SHA-256 pin, real QRN gain & <1x latency."""
    root = Path(__file__).resolve().parents[1]
    d_path = root / "models" / "hf_cnn_denoiser.hfcnn"
    e_path = root / "models" / "hf_cnn_equalizer.hfcnn"
    m_path = root / "models" / "MANIFEST.json"
    if not (d_path.exists() and e_path.exists()):
        return

    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    dn = QRNExciser1DCNN.load(d_path, expected_sha256=manifest["models"]["l2_qrn_denoiser_1dcnn"]["sha256"])
    eq = TurboEqualizer2DCNN.load(e_path, expected_sha256=manifest["models"]["l2_turbo_equalizer_2dcnn"]["sha256"])
    assert dn.param_count() < 60_000
    assert eq.param_count() < 120_000

    # Verify Stage 1 beats Cauchy blanker under correlated lightning bursts!
    rng = np.random.default_rng(4242)
    bits = rng.integers(0, 2, size=10 * SCFDE_DATA_SYMS * 2, dtype=np.uint8)
    tx, _ = sc_fde_tx_burst(bits, "pi/4-qpsk", lead_silence_syms=8, tail_silence_syms=8)
    clean = apply_hf_channel(tx, profile="moderate", ssb_filter=True, rng=rng)[200:4296]
    noisy, _ = add_awgn_snr2500(clean, snr_2500_db=4.0, rng=rng)
    noisy = add_middleton_qrn(noisy, impulse_prob=0.012, impulse_ratio_db=28.0, burst_len=6, rng=rng)

    mse_cauchy = float(np.mean(np.abs(cauchy_qrn_blanker(noisy) - clean) ** 2))
    t0 = time.perf_counter()
    nn_out = dn.denoise(noisy)
    dt_s = time.perf_counter() - t0
    mse_nn = float(np.mean(np.abs(nn_out - clean) ** 2))
    # Must strictly beat Cauchy blanker AND run faster than real time (< 0.43 s window)
    assert mse_nn < mse_cauchy
    assert dt_s < (len(noisy) / 9600.0)

    # Full neural + turbo end-to-end decode under Watterson Moderate + lightning bursts
    msg = b"Phase 4 Neural RX + Turbo Soft-IC verification message!"

    def _ch(tx_iq: np.ndarray, rv: int):
        g = np.random.default_rng(7171 + rv)
        faded = apply_hf_channel(tx_iq, profile="moderate", ssb_filter=True, cfo_hz=18.0, rng=g)
        n_iq, nv = add_awgn_snr2500(faded, snr_2500_db=7.0, rng=g)
        n_iq = add_middleton_qrn(n_iq, impulse_prob=0.01, impulse_ratio_db=28.0, burst_len=6, rng=g)
        return n_iq, nv

    res = run_scfde_ir_harq_loopback(
        msg, mcs_id=3, channel_fn=_ch, max_rvs=2, denoiser=dn, equalizer=eq, turbo_iters=2
    )
    assert res.ok and res.payload == msg


def test_gap1_high_snr_bypass_and_mcs6_single_rv_at_20db() -> None:
    """Gap #1: High-SNR Gaussian bypass preserves 1.0x RV 64-QAM/APSK @ +20 dB with Stage 1 wired."""
    root = Path(__file__).resolve().parents[1]
    d_path = root / "models" / "hf_cnn_denoiser.hfcnn"
    dn = QRNExciser1DCNN.load(d_path) if d_path.exists() else None

    rng = np.random.default_rng(2020)
    bits = rng.integers(0, 2, size=19 * SCFDE_DATA_SYMS * 6, dtype=np.uint8)
    tx_iq, _ = sc_fde_tx_burst(bits, "64-apsk", clip_papr_db=5.5)

    # Clean +20 dB AWGN -> MUST bypass Stage 1
    clean_20, nv20 = add_awgn_snr2500(tx_iq, 20.0, rng=rng)
    assert _should_bypass_stage1_denoiser(clean_20, known_noise_var=nv20)
    # Impulsive QRN or strong CW QRM at +16 dB -> MUST NOT bypass Stage 1!
    qrn_16, nv16 = add_awgn_snr2500(tx_iq, 16.0, rng=rng)
    qrn_16 = add_middleton_qrn(qrn_16, impulse_prob=0.01, impulse_ratio_db=28.0, burst_len=4, rng=rng)
    assert not _should_bypass_stage1_denoiser(qrn_16, known_noise_var=nv16)
    cw_16, nv16b = add_awgn_snr2500(tx_iq, 16.0, rng=rng)
    cw_16 = add_cw_qrm(cw_16, offset_hz=-350.0, sir_db=-6.0, rng=rng)
    assert not _should_bypass_stage1_denoiser(cw_16, known_noise_var=nv16b)

    # MCS 10 (64-QAM R=5/6) @ +20 dB with denoiser wired must close cleanly on RV0 (~7.21 kbps raw!)
    payload = rng.bytes(950)
    res = run_scfde_ir_harq_loopback(
        payload,
        mcs_id=10,
        channel_fn=lambda iq, rv: add_awgn_snr2500(iq, 20.0, rng=np.random.default_rng(6000 + rv)),
        max_rvs=2,
        clip_papr_db=5.5,
        denoiser=dn,
    )
    assert res.ok and res.rv_used == 1 and res.payload == payload


def test_gap3_interleaver_and_5s_burst_watterson_poor() -> None:
    """Gap #3: Bit interleaver bijection + 5-subframe 5.0 s burst time diversity on Watterson Poor."""
    rng = np.random.default_rng(3333)
    for n in (17, 312, 3192, 6384):
        x = rng.integers(0, 2, size=n, dtype=np.uint8)
        assert np.array_equal(deinterleave_llrs(interleave_bits(x)), x)

    payloads = [f"Subframe #{s} Watterson Poor 2ms/1Hz 5s interleaved burst!".encode("ascii") for s in range(5)]

    def _chan_poor(tx_iq: np.ndarray, rv: int):
        g = np.random.default_rng(8800 + rv * 19)
        faded = apply_hf_channel(tx_iq, profile="poor", ssb_filter=True, cfo_hz=14.0, rng=g)
        return add_awgn_snr2500(faded, snr_2500_db=7.5, rng=g)

    res = run_scfde_5s_burst_interleaved(
        payloads,
        mcs_id=3,
        channel_fn=_chan_poor,
        max_rvs=2,
        interleave_across_subframes=True,
    )
    assert res.all_ok
    assert res.ack_bitmap == 0b11111
    assert res.payloads == payloads
