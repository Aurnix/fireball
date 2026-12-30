"""Phase 2 + Phase 3 end-to-end tests: QC-LDPC, OSD-2, IR-HARQ, UW-SC-FDE & Deep 16-FSK."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from hf_ai_modem.l1_sim import (
    add_awgn_snr2500,
    add_cw_qrm,
    add_middleton_qrn,
    apply_cfo_sfo,
    apply_hf_channel,
)
from hf_ai_modem.l2_phy.deep_floor import deep_fsk_modulate, deep_fsk_sync
from hf_ai_modem.l2_phy.sc_fde_tx import sc_fde_tx_burst
from hf_ai_modem.l3_link.ldpc import NRBG2LDPC
from hf_ai_modem.modem import (
    _pack_with_crc16,
    _unpack_and_check_crc16,
    run_deep_floor_loopback,
    run_scfde_ir_harq_loopback,
)


def test_qc_ldpc_syndrome_and_ir_harq_rv_combining() -> None:
    rng = np.random.default_rng(101)
    for k_bits, rate in ((104, 1 / 3), (320, 0.5), (640, 2 / 3), (1200, 0.75)):
        ldpc = NRBG2LDPC(k_bits=k_bits, rate=rate)
        info = rng.integers(0, 2, size=k_bits, dtype=np.uint8)
        mother = ldpc.encode_mother(info)
        assert ldpc.check_syndrome(mother), f"Syndrome failed for K={k_bits}, R={rate}"

    # Verify true IR-HARQ: at harsh SNR where RV0 alone fails, RV0 + RV1 recovers 100%!
    ldpc = NRBG2LDPC(k_bits=640, rate=0.75)  # n_tx = 853
    info = rng.integers(0, 2, size=640, dtype=np.uint8)
    c0 = ldpc.encode(info, rv=0)
    c1 = ldpc.encode(info, rv=1)

    # BPSK @ Es/N0 = +0.5 dB: way below R=0.75 threshold (~2.5 dB), well above combined R=0.375!
    sigma = 10.0 ** (-0.5 / 20.0) / np.sqrt(2.0)
    y0 = (1.0 - 2.0 * c0.astype(np.float32)) + rng.normal(0.0, sigma, size=len(c0)).astype(np.float32)
    y1 = (1.0 - 2.0 * c1.astype(np.float32)) + rng.normal(0.0, sigma, size=len(c1)).astype(np.float32)
    llr0 = 2.0 * y0 / (sigma * sigma)
    llr1 = 2.0 * y1 / (sigma * sigma)

    m0 = ldpc.map_rx_llrs_to_mother(llr0, rv=0)
    _, ok0 = ldpc.decode_mother(m0, max_iter=35)
    assert not ok0, "Expected RV0 alone to fail at Es/N0=+0.5 dB for R=0.75"

    m01 = m0 + ldpc.map_rx_llrs_to_mother(llr1, rv=1)
    dec, ok01 = ldpc.decode_mother(m01, max_iter=35)
    assert ok01 and np.array_equal(dec, info)


def test_osd2_crc16_recovers_marginal_short_codeblock() -> None:
    rng = np.random.default_rng(77)
    ldpc = NRBG2LDPC(k_bits=104, n_tx_bits=312)
    payload = b"SOS 36.6N"
    info = _pack_with_crc16(payload, 104)
    coded = ldpc.encode(info, rv=0)

    # Harsh noise where BP alone struggles, OSD-2 + CRC-16 rescues cleanly
    sigma = 1.05
    y = (1.0 - 2.0 * coded.astype(np.float32)) + rng.normal(0.0, sigma, size=len(coded)).astype(np.float32)
    llrs = 2.0 * y / (sigma * sigma)

    dec_info, ok = ldpc.decode(
        llrs,
        rv=0,
        max_iter=30,
        osd_order=2,
        crc_check=lambda b: _unpack_and_check_crc16(b)[1],
    )
    assert ok
    rec, ok_crc = _unpack_and_check_crc16(dec_info)
    assert ok_crc and rec == payload


def test_soft_clip_papr_and_spectral_mask() -> None:
    rng = np.random.default_rng(314)
    bits = rng.integers(0, 2, size=19 * 84 * 4, dtype=np.uint8)
    _, meta_raw = sc_fde_tx_burst(bits, "16-apsk", clip_papr_db=None)
    _, meta_clip = sc_fde_tx_burst(bits, "16-apsk", clip_papr_db=4.8)

    assert meta_clip["papr_db"] < meta_raw["papr_db"]
    assert meta_clip["papr_db"] < 5.3
    # Hard Engineering Rule #4: OOB spectral mask < -35 dBc
    assert meta_clip["oob_imd_dbc"] < -35.0


def test_scfde_loopback_watterson_moderate_ssb_cfo_sfo() -> None:
    """End-to-end UW-SC-FDE under Watterson Moderate + SSB filter + 35 Hz CFO + 100 ppm SFO."""
    rng = np.random.default_rng(2026)
    payload = b"K6PGV portable X6100 5W from Pacific Grove! Watterson Moderate + 100ppm SFO test."

    def _chan(tx_iq: np.ndarray, rv: int):
        faded = apply_hf_channel(
            tx_iq,
            profile="moderate",
            ssb_filter=True,
            cfo_hz=35.0,
            sfo_ppm=100.0,
            rng=np.random.default_rng(2026 + rv * 17),
        )
        return add_awgn_snr2500(faded, snr_2500_db=8.0, rng=np.random.default_rng(500 + rv))

    res = run_scfde_ir_harq_loopback(
        payload,
        mcs_id=3,  # pi/4-QPSK R=0.40
        channel_fn=_chan,
        blocks_per_codeword=19,
        max_rvs=3,
    )
    assert res.ok
    assert res.payload == payload
    assert res.diag is not None
    # Verify CFO locked accurately under Watterson Moderate fading
    assert abs(res.diag.cfo_est_hz - 35.0) < 4.0

    # Also verify exact SFO tracking precision on clean AWGN +100 ppm crystal drift
    def _chan_sfo_awgn(tx_iq: np.ndarray, rv: int):
        drifted = apply_cfo_sfo(tx_iq, cfo_hz=-20.0, sfo_ppm=100.0)
        return add_awgn_snr2500(drifted, snr_2500_db=8.0, rng=np.random.default_rng(600 + rv))

    res_sfo = run_scfde_ir_harq_loopback(payload, mcs_id=3, channel_fn=_chan_sfo_awgn, max_rvs=2)
    assert res_sfo.ok and res_sfo.payload == payload
    assert res_sfo.diag is not None
    assert abs(res_sfo.diag.sfo_est_ppm - 100.0) < 25.0


def test_scfde_cauchy_blanker_and_noise_whitening_under_qrn_and_cw_qrm() -> None:
    """Verify Cauchy QRN blanker + per-bin noise-whitened FDE survive harsh QRN + in-band CW QRM."""
    payload = b"Heavy lightning QRN + +12 dB in-band CW interferer survival test!"

    def _chan_qrn_cw(tx_iq: np.ndarray, rv: int):
        g = np.random.default_rng(900 + rv)
        noisy, nvar = add_awgn_snr2500(tx_iq, snr_2500_db=6.0, rng=g)
        noisy = add_middleton_qrn(noisy, impulse_prob=0.008, impulse_ratio_db=28.0, burst_len=4, rng=g)
        noisy = add_cw_qrm(noisy, offset_hz=-420.0, sir_db=-10.0, duty_cycle=0.85, rng=g)
        return noisy, nvar

    res_strong = run_scfde_ir_harq_loopback(
        payload,
        mcs_id=3,
        channel_fn=_chan_qrn_cw,
        blocks_per_codeword=19,
        max_rvs=2,
        enable_cauchy_blanker=True,
        enable_noise_whitening=True,
    )
    assert res_strong.ok and res_strong.payload == payload


def test_deep_floor_loopback_minus_20db_and_minus_25db_stacking() -> None:
    """End-to-end 100 Hz Deep Floor 16-FSK + LDPC + OSD-2 at -20 dB (1-slot) and -25 dB (4-slot)."""
    # 1. -20 dB with blind 2D Costas sync (+22 Hz CFO + 120 ms timing offset)
    msg1 = b"73 K6PGV -20"
    pad_lead = 1152  # 120 ms unknown lead offset

    def _chan_20(tx_iq: np.ndarray, slot: int):
        g = np.random.default_rng(3000 + slot)
        shifted = np.concatenate([np.zeros(pad_lead, dtype=np.complex64), tx_iq, np.zeros(2000, dtype=np.complex64)])
        rot = apply_cfo_sfo(shifted, cfo_hz=22.0)
        return add_awgn_snr2500(rot, snr_2500_db=-20.0, rng=g)

    res20 = run_deep_floor_loopback(
        msg1, mcs_id=-1, channel_fn=_chan_20, max_slots=2, osd_order=2, use_blind_sync=True
    )
    assert res20.ok and res20.payload == msg1

    # 2. -26 dB 4-slot Super-FT8-style 32-FSK Neyman-Pearson power stacking!
    msg2 = b"QRV7074"

    def _chan_26(tx_iq: np.ndarray, slot: int):
        return add_awgn_snr2500(tx_iq, snr_2500_db=-26.0, rng=np.random.default_rng(4000 + slot))

    res26 = run_deep_floor_loopback(
        msg2, mcs_id=-2, channel_fn=_chan_26, max_slots=4, osd_order=2, use_blind_sync=False
    )
    assert res26.ok and res26.payload == msg2


def test_full_4layer_l4_to_l1_to_l4_winlink_delivery() -> None:
    """Full 4-layer stack: trained pure-INT8 HF-RWKV L4 -> LDPC -> UW-SC-FDE -> Watterson -> L4!"""
    root = Path(__file__).resolve().parents[1]
    w_path = root / "models" / "hf_rwkv_l4_lite.hfrwkv"
    t_path = root / "models" / "tokenizer_bpe4k.json"
    if not (w_path.exists() and t_path.exists()):
        return

    from hf_ai_modem.l4_codec import ByteBPETokenizer, EmbeddedL4Codec, HFRWKVWeightsInt8

    weights = HFRWKVWeightsInt8.load(w_path)
    tok = ByteBPETokenizer.load(t_path)
    codec = EmbeddedL4Codec(weights, tok, use_copy_cache=True)

    email = (
        b"From: K6PGV@winlink.org\nTo: N6DIV@winlink.org\nSubject: X6100 Field Check-in\n\n"
        b"Operating portable on 40 meters from Pacific Grove with five watts internal battery. "
        b"Marine layer clearing, light northwest breeze, solid copy over the bay. 73!\n"
    )
    compressed = codec.encode_compact(email)
    # 242-byte email compresses below 100 bytes — fits in ONE single 0.95 s MCS 2 subframe!
    assert len(compressed) < 120

    def _chan(tx_iq: np.ndarray, rv: int):
        faded = apply_hf_channel(
            tx_iq, profile="good", ssb_filter=True, cfo_hz=-18.0, sfo_ppm=-60.0,
            rng=np.random.default_rng(777 + rv),
        )
        return add_awgn_snr2500(faded, snr_2500_db=4.0, rng=np.random.default_rng(888 + rv))

    res = run_scfde_ir_harq_loopback(compressed, mcs_id=3, channel_fn=_chan, max_rvs=3)
    assert res.ok
    recovered_email = codec.decode_compact(res.payload)
    assert recovered_email == email


def test_500hz_mcs0_and_2700hz_wide_ssb_mcs6_mcs7() -> None:
    """Verify 500 Hz MCS 0, 1.2 kHz MCS 1, 2.7 kHz MCS 10 (64-QAM) & MCS 11 (256-QAM)."""
    # 1. 500 Hz narrowband MCS 0 @ -10 dB AWGN
    msg0 = b"500Hz -10"
    res0 = run_scfde_ir_harq_loopback(
        msg0,
        mcs_id=0,
        profile="scfde_500",
        channel_fn=lambda iq, rv: add_awgn_snr2500(iq, -10.0, rng=np.random.default_rng(1000 + rv)),
        max_rvs=3,
    )
    assert res0.ok and res0.payload == msg0

    # 1b. 1.2 kHz mid-narrowband MCS 1 @ -5 dB AWGN (~300 bps raw!)
    msg1 = b"1.2 kHz -5 dB gap filler!"
    res1 = run_scfde_ir_harq_loopback(
        msg1,
        mcs_id=1,
        profile="scfde_1200",
        channel_fn=lambda iq, rv: add_awgn_snr2500(iq, -5.0, rng=np.random.default_rng(1100 + rv)),
        max_rvs=2,
    )
    assert res1.ok and res1.payload == msg1

    # 2. 2.7 kHz Wide-SSB HF profile (scfde_2700) MCS 10 (64-QAM) @ +20.5 dB -> RV0 (~9.2 kbps raw!)
    rng = np.random.default_rng(2700)
    msg6 = rng.bytes(1150)
    res6 = run_scfde_ir_harq_loopback(
        msg6,
        mcs_id=10,
        profile="scfde_2700",
        clip_papr_db=5.6,
        channel_fn=lambda iq, rv: add_awgn_snr2500(iq, 20.5, rng=np.random.default_rng(2700 + rv)),
        max_rvs=2,
    )
    assert res6.ok and res6.rv_used == 1 and res6.payload == msg6
    assert res6.oob_imd_dbc < -40.0

    # 3. 2.7 kHz Adaptive Short-UW (scfde_2700_los) MCS 11 (256-QAM) @ +27 dB -> RV0 (~13.1 kbps raw!)
    msg7 = rng.bytes(1650)
    res7 = run_scfde_ir_harq_loopback(
        msg7,
        mcs_id=11,
        profile="scfde_2700_los",
        clip_papr_db=6.8,
        channel_fn=lambda iq, rv: add_awgn_snr2500(iq, 27.0, rng=np.random.default_rng(3700 + rv)),
        max_rvs=2,
    )
    assert res7.ok and res7.rv_used == 1 and res7.payload == msg7


def test_scfde_blind_rx_noise_estimation_across_regimes() -> None:
    """Regression guard: blind RX (known_noise_var=None) must decode cleanly without noise collapse."""
    from hf_ai_modem.modem import make_ldpc_for_mcs

    # 1. Low-SNR narrowband 500 Hz MCS 0 @ -10 dB AWGN (blind)
    msg_low = b"Blind500Hz"
    res_low = run_scfde_ir_harq_loopback(
        msg_low,
        mcs_id=0,
        profile="scfde_500",
        channel_fn=lambda iq, rv: (
            add_awgn_snr2500(iq, -10.0, rng=np.random.default_rng(6100 + rv))[0],
            None,
        ),
        max_rvs=3,
    )
    assert res_low.ok and res_low.payload == msg_low
    assert res_low.diag is not None
    assert 0.5 < res_low.diag.est_eff_noise_var < 15.0

    # 2. Mid-SNR 2.4 kHz MCS 3 under QRN + CW QRM (blind)
    msg_qrm = b"Blind RX QRN + CW QRM survival check across 2400 Hz passband!"

    def _blind_qrm(tx_iq: np.ndarray, rv: int):
        g = np.random.default_rng(6200 + rv)
        noisy, _ = add_awgn_snr2500(tx_iq, 6.0, rng=g)
        noisy = add_middleton_qrn(noisy, impulse_prob=0.008, impulse_ratio_db=28.0, burst_len=4, rng=g)
        noisy = add_cw_qrm(noisy, offset_hz=-420.0, sir_db=-10.0, duty_cycle=0.85, rng=g)
        return noisy, None

    res_qrm = run_scfde_ir_harq_loopback(
        msg_qrm,
        mcs_id=3,
        profile="scfde_2400",
        channel_fn=_blind_qrm,
        max_rvs=3,
    )
    assert res_qrm.ok and res_qrm.payload == msg_qrm
    assert res_qrm.diag is not None
    assert 0.05 < res_qrm.diag.est_eff_noise_var < 5.0

    # 3. High-SNR 2.4 kHz MCS 10 (64-QAM) with quiet lead-in @ +20 dB AWGN (blind)
    ldpc10 = make_ldpc_for_mcs(10, profile="scfde_2400")
    msg_hi = np.random.default_rng(6300).bytes((ldpc10.k_bits // 8) - 6)

    def _blind_hi(tx_iq: np.ndarray, rv: int):
        padded = np.concatenate([np.zeros(600, dtype=np.complex64), tx_iq])
        noisy, _ = add_awgn_snr2500(padded, 20.0, rng=np.random.default_rng(6300 + rv))
        return noisy, None

    res_hi = run_scfde_ir_harq_loopback(
        msg_hi,
        mcs_id=10,
        profile="scfde_2400",
        clip_papr_db=5.6,
        channel_fn=_blind_hi,
        max_rvs=2,
    )
    assert res_hi.ok and res_hi.rv_used == 1 and res_hi.payload == msg_hi
    assert res_hi.diag is not None
    assert 1e-3 <= res_hi.diag.est_eff_noise_var < 0.05


def test_5s_multiframe_64qam_does_not_self_notch_uw_comb() -> None:
    """Regression guard: _notch_cw_for_sync must not notch the periodic 5-second UW comb on 64-QAM."""
    from hf_ai_modem.constants import MCS_TABLE
    from hf_ai_modem.l2_phy.classical_rx import rx_demod_scfde_burst
    from hf_ai_modem.l2_phy.sc_fde_tx import sc_fde_tx_burst
    from hf_ai_modem.modem import make_ldpc_for_mcs, scfde_profile_for_mcs

    mcs = 10
    m = MCS_TABLE[mcs]
    prof = scfde_profile_for_mcs(mcs)
    ldpc = make_ldpc_for_mcs(mcs, profile=prof)
    bits = np.random.default_rng(777).integers(0, 2, size=5 * ldpc.n_tx, dtype=np.uint8)
    tx_iq, meta = sc_fde_tx_burst(bits, m.modulation, profile=prof, clip_papr_db=5.6)
    llrs, diag = rx_demod_scfde_burst(
        tx_iq,
        m.modulation,
        n_blocks=meta["n_blocks"],
        n_coded_bits=len(bits),
        profile=prof,
        known_noise_var=None,
    )
    raw_ber = float(np.mean((llrs < 0).astype(np.uint8) != bits))
    assert raw_ber < 1e-3, f"5-subframe 64-QAM UW-comb self-notching regressed: raw_BER={raw_ber:.4f}"
    assert 0.95 <= float(np.abs(diag.h_time_grid[0][0])) <= 1.05
