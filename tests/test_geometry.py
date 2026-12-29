"""Waveform geometry, Chu CAZAC UW, APSK, Deep 100 Hz 16-FSK & HARQ unit tests."""

from __future__ import annotations

import numpy as np

from hf_ai_modem.constants import (
    BW_PROFILES,
    DEEP_FSK_DATA_SYMS,
    MCS_TABLE,
    Regime,
    SCFDE_DATA_SYMS,
    SCFDE_UW_PILOT_SYMS,
)
from hf_ai_modem.l1_sim.noise_mixer import add_awgn_snr2500, add_middleton_qrn
from hf_ai_modem.l2_phy.classical_rx import cauchy_qrn_blanker, noise_whitened_mmse_fde
from hf_ai_modem.l2_phy.deep_floor import deep_fsk_demod_soft, deep_fsk_modulate
from hf_ai_modem.l2_phy.sc_fde_tx import (
    apsk_constellation,
    assemble_uw_scfde_blocks,
    chu_unique_word,
    measure_papr_db,
    pulse_shape,
)
from hf_ai_modem.l3_link.harq import (
    CSITelemetry,
    DeepSlotStacker,
    SelectiveIRHARQBuffer,
    recommend_mcs,
)
from hf_ai_modem.l3_link.ldpc import crc16_ccitt, crc32_ieee


def test_chu_unique_word_is_cazac() -> None:
    uw = chu_unique_word(SCFDE_UW_PILOT_SYMS)
    assert uw.shape == (SCFDE_UW_PILOT_SYMS,)
    # Constant amplitude -> 0.0 dB PAPR
    assert measure_papr_db(uw) < 1e-4
    # Flat DFT spectrum
    spec = np.abs(np.fft.fft(uw))
    assert np.allclose(spec, np.sqrt(SCFDE_UW_PILOT_SYMS), atol=1e-4)


def test_apsk_constellations_unit_energy_and_low_papr() -> None:
    rng = np.random.default_rng(123)
    for name, expected_m in (
        ("pi/2-bpsk", 2),
        ("pi/4-qpsk", 4),
        ("8psk", 8),
        ("16-apsk", 16),
        ("32-apsk", 32),
        ("64-apsk", 64),
    ):
        pts = apsk_constellation(name)
        assert len(pts) == expected_m
        assert np.isclose(np.mean(np.abs(pts) ** 2), 1.0, atol=1e-4)

    # Verify PSK UW-SC-FDE meets < 4.6 dB raw RRC PAPR (before soft-clipping)
    qpsk = apsk_constellation("pi/4-qpsk")
    syms = qpsk[rng.integers(0, 4, size=SCFDE_DATA_SYMS * 10)]
    syms = (syms * np.exp(1j * (np.pi / 4.0) * np.arange(len(syms)))).astype(np.complex64)
    iq = pulse_shape(assemble_uw_scfde_blocks(syms), sps=5)
    assert measure_papr_db(iq) < 4.6


def test_deep_floor_16fsk_zero_papr_and_stacking_gain() -> None:
    rng = np.random.default_rng(2026)
    bits = rng.integers(0, 2, size=DEEP_FSK_DATA_SYMS * 4, dtype=np.int32)
    iq = deep_fsk_modulate(bits)
    # Continuous-phase 16-FSK must have exact 0.0 dB PAPR
    assert measure_papr_db(iq) < 1e-4

    # Clean loopback: 100% hard-decision match (LLR > 0 => bit 0)
    llrs_clean = deep_fsk_demod_soft(iq, noise_var=1.0)
    hard_clean = (llrs_clean < 0.0).astype(np.int32)
    assert np.array_equal(hard_clean, bits)

    # Deep weak-signal test at -22 dB SNR_2500Hz: 4-slot stacking beats 1-slot BER
    stacker = DeepSlotStacker(coded_bits=len(bits), max_slots=4)
    ber_1slot = None
    for slot in range(4):
        noisy, nvar = add_awgn_snr2500(iq, snr_2500_db=-22.0, rng=rng)
        slot_llrs = deep_fsk_demod_soft(noisy, noise_var=nvar)
        stacked = stacker.push(slot_llrs)
        if slot == 0:
            ber_1slot = float(np.mean(((slot_llrs < 0.0).astype(np.int32)) != bits))
    ber_4slot = float(np.mean(((stacked < 0.0).astype(np.int32)) != bits))
    assert ber_1slot is not None
    assert ber_4slot < ber_1slot


def test_cauchy_blanker_excises_lightning_spikes() -> None:
    rng = np.random.default_rng(55)
    sig = np.exp(1j * 2.0 * np.pi * 0.03 * np.arange(4096)).astype(np.complex64)
    noisy, _ = add_awgn_snr2500(sig, snr_2500_db=5.0, rng=rng)
    qrn = add_middleton_qrn(noisy, impulse_prob=0.01, impulse_ratio_db=28.0, rng=rng)
    cleaned = cauchy_qrn_blanker(qrn)
    mse_before = float(np.mean(np.abs(qrn - sig) ** 2))
    mse_after = float(np.mean(np.abs(cleaned - sig) ** 2))
    assert mse_after < mse_before * 0.1


def test_noise_whitened_fde_recovers_clean_block() -> None:
    rng = np.random.default_rng(9)
    x = apsk_constellation("qpsk")[rng.integers(0, 4, size=96)]
    h = np.zeros(96, dtype=np.complex64)
    h[0] = 1.0 + 0j
    h[3] = 0.45 * np.exp(1j * 0.8)
    h_f = np.fft.fft(h)
    y = np.fft.ifft(np.fft.fft(x) * h_f).astype(np.complex64)
    x_hat = noise_whitened_mmse_fde(y, h_f, np.full(96, 1e-6, dtype=np.float32))
    assert np.allclose(x_hat, x, atol=1e-3)


def test_csi_pack_unpack_and_hysteresis_handoff() -> None:
    csi = CSITelemetry(snr_2500_db=-20.5, doppler_hz=1.25, recommended_mcs=-1)
    raw = csi.pack()
    assert len(raw) == 2
    assert CSITelemetry.unpack(raw) == csi

    # Handoff from SC-FDE into Deep Floor below -10 dB, stay in Deep until > -8 dB
    assert recommend_mcs(-11.0, current_mcs=0) == -1
    assert recommend_mcs(-23.0, current_mcs=0) == -2
    assert recommend_mcs(-9.0, current_mcs=-1) == -1
    assert recommend_mcs(-7.0, current_mcs=-1) >= 0


def test_mcs_ladder_and_crc_sanity() -> None:
    ids = sorted(MCS_TABLE)
    assert ids == [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    snrs = [MCS_TABLE[i].min_awgn_snr_2500_db for i in ids]
    assert snrs == sorted(snrs)
    assert MCS_TABLE[-2].regime is Regime.DEEP_FSK
    assert MCS_TABLE[0].regime is Regime.UW_SCFDE
    assert BW_PROFILES["scfde_2400"].occupied_bw_hz <= 2400.0
    assert crc16_ccitt(b"123456789") == 0x29B1
    assert crc32_ieee(b"123456789") == 0xCBF43926

    harq = SelectiveIRHARQBuffer(num_subframes=5, llr_len=16)
    harq.combine(2, np.ones(16, dtype=np.float32))
    harq.mark_acked(2)
    assert harq.ack_bitmap() == 0b00100
    assert not harq.all_acked()
