"""Live measured SNR sweep (-24 dB to +20 dB, <= 2.4 kHz BW) across data types on promoted L4 v2."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hf_ai_modem.constants import SCFDE_PROFILES
from hf_ai_modem.l1_sim import add_awgn_snr2500
from hf_ai_modem.l2_phy.cnn_denoiser import QRNExciser1DCNN
from hf_ai_modem.l2_phy.cnn_equalizer import TurboEqualizer2DCNN
from hf_ai_modem.l4_codec import (
    ByteBPETokenizer,
    EmbeddedL4Codec,
    HFRWKVWeightsInt8,
    TaskVectorInt8,
    merge_task_vectors_int8,
)
from hf_ai_modem.modem import (
    make_ldpc_for_mcs,
    run_deep_floor_loopback,
    run_scfde_ir_harq_loopback,
)


def measure_l4_multipliers() -> dict[str, tuple[float, float]]:
    """Measure exact current L4 v2 (+FW / +TV) lossless compression ratios across data types."""
    models = ROOT / "models"
    bw = HFRWKVWeightsInt8.load(models / "hf_rwkv_l4_lite.hfrwkv")
    tok = ByteBPETokenizer.load(models / "tokenizer_bpe4k.json")
    tv_js = TaskVectorInt8.load(models / "tv_json_telem.hftv")
    tv_pr = TaskVectorInt8.load(models / "tv_prose.hftv")

    c_fw = EmbeddedL4Codec(bw, tok, use_copy_cache=True, use_fast_weights=True)
    c_pr = EmbeddedL4Codec(merge_task_vectors_int8(bw, [(256, tv_pr)]), tok, use_copy_cache=True, use_fast_weights=True)
    c_js = EmbeddedL4Codec(merge_task_vectors_int8(bw, [(256, tv_js)]), tok, use_copy_cache=True, use_fast_weights=True)

    # 1. Random binary (incompressible -> 0x00 RAW fallback = 1 byte framing overhead)
    rand_bin = np.random.default_rng(77).bytes(1024)
    p_bin = c_fw.encode_compact(rand_bin)
    assert c_fw.decode_compact(p_bin) == rand_bin

    # 2. Short Winlink email (398 B)
    winlink_short = (
        b"From: K6PGV@winlink.org\nTo: N6DIV@winlink.org\nSubject: Monterey Weather & Dive Report\n\n"
        b"Conditions at Breakwater Cove are calm this morning. Visibility 25 ft, water temp 54F, "
        b"light NW breeze 8 knots. Operating portable on 40m USB with Xiegu X6100 at 5 watts "
        b"internal battery and EFHW wire in the cypress trees. Signal reports S7 to S9 across CA.\n"
        b"Will check back on 7074 kHz at 1800 UTC. 73 de K6PGV\n"
    )
    p_wl = c_fw.encode_compact(winlink_short)
    assert c_fw.decode_compact(p_wl) == winlink_short

    # 3. English Prose / Long Email (~1.6 kB unseen)
    prose_long = (
        b"The propagation of high-frequency radio waves across the ionosphere depends strongly on "
        b"solar flux, geomagnetic activity, and the time of day. During quiet mid-latitude evenings, "
        b"signals on forty meters bounce cleanly off the F2 layer with modest multipath delay spread "
        b"of half a millisecond to one millisecond. However, distant thunderstorm activity injects "
        b"impulsive non-Gaussian lightning static across the entire passband, while adjacent voice "
        b"and Morse stations create sharp narrowband interference peaks. Combining a low-PAPR "
        b"single-carrier waveform with an integer neural arithmetic coder allows portable five-watt "
        b"transceivers to pass long emails and source files in a single five-second transmission "
        b"without overheating the final amplifier or relying on proprietary hardware modems.\n\n"
        b"In coastal California, marine layer inversions frequently alter local VHF propagation "
        b"while high-frequency skywave paths remain governed by solar extreme ultraviolet flux and "
        b"geomagnetic stability. Portable amateur operators using lightweight wire antennas can "
        b"maintain reliable messaging links across hundreds of miles even when commercial internet "
        b"infrastructure and cellular towers are offline after storms or earthquakes.\n"
    )
    p_pr = c_pr.encode_compact(prose_long)
    assert c_pr.decode_compact(p_pr) == prose_long

    # 4. Real Python source code (interleaver.py, 3,116 B)
    py_code = (ROOT / "src" / "hf_ai_modem" / "l3_link" / "interleaver.py").read_bytes()
    p_py = c_fw.encode_compact(py_code)
    assert c_fw.decode_compact(p_py) == py_code

    # 5. Unseen JSON Telemetry (1,968 B)
    json_telem = b"\n".join(
        f'{{"ts":{1735420800+i*30},"call":"K6PGV","grid":"CM96","snr_db":{-2.5+0.4*i:.1f},"mcs":2,"vbat":{12.4-0.02*i:.2f},"temp_c":{38.2+0.3*i:.1f},"crc_ok":true}}'.encode()
        for i in range(18)
    )
    p_js = c_js.encode_compact(json_telem)
    assert c_js.decode_compact(p_js) == json_telem

    out = {
        "binary": (len(rand_bin) / len(p_bin), len(p_bin) * 8 / len(rand_bin)),
        "winlink": (len(winlink_short) / len(p_wl), len(p_wl) * 8 / len(winlink_short)),
        "prose": (len(prose_long) / len(p_pr), len(p_pr) * 8 / len(prose_long)),
        "python": (len(py_code) / len(p_py), len(p_py) * 8 / len(py_code)),
        "json": (len(json_telem) / len(p_js), len(p_js) * 8 / len(json_telem)),
    }
    print("Measured L4 v2 (5.00M d=256 + FW/TV) Compression Ratios (all bit-exact decoded):")
    for k, (rat, bpb) in out.items():
        print(f"  {k:<10}: {rat:5.2f}x ({bpb:.2f} bits/byte)")
    return out


def main() -> None:
    ratios = measure_l4_multipliers()
    dn = QRNExciser1DCNN.load(ROOT / "models" / "hf_cnn_denoiser.hfcnn")
    eq = TurboEqualizer2DCNN.load(ROOT / "models" / "hf_cnn_equalizer.hfcnn")

    # (snr_2500_db, mcs_id, bw_label, profile_name, extra_cfg)
    # Zero-gap 14-rung ladder (strictly <= 2.4 kHz occupied bandwidth!)
    points = [
        (-24.0, -2, "100 Hz",  None,         {"max_slots": 4}),
        (-22.0, -2, "100 Hz",  None,         {"max_slots": 3}),
        (-20.0, -1, "100 Hz",  None,         {"max_slots": 3}),
        (-16.0, -1, "100 Hz",  None,         {"max_slots": 1}),
        (-12.0,  0, "500 Hz",  "scfde_500",  {"max_rvs": 3, "clip": None}),
        (-10.0,  0, "500 Hz",  "scfde_500",  {"max_rvs": 3, "clip": None}),
        ( -8.0,  0, "500 Hz",  "scfde_500",  {"max_rvs": 3, "clip": None}),
        ( -6.0,  1, "1.2 kHz", "scfde_1200", {"max_rvs": 3, "clip": None}),
        ( -5.0,  1, "1.2 kHz", "scfde_1200", {"max_rvs": 3, "clip": None}),
        ( -3.0,  2, "2.4 kHz", "scfde_2400", {"max_rvs": 3, "clip": None}),
        (  0.0,  3, "2.4 kHz", "scfde_2400", {"max_rvs": 3, "clip": None}),
        (  3.0,  4, "2.4 kHz", "scfde_2400", {"max_rvs": 3, "clip": None}),
        (  5.5,  5, "2.4 kHz", "scfde_2400", {"max_rvs": 3, "clip": None}),
        (  8.5,  6, "2.4 kHz", "scfde_2400", {"max_rvs": 3, "clip": 5.0}),
        ( 10.0,  6, "2.4 kHz", "scfde_2400", {"max_rvs": 3, "clip": 5.0}),
        ( 12.0,  7, "2.4 kHz", "scfde_2400", {"max_rvs": 3, "clip": 5.2}),
        ( 15.0,  8, "2.4 kHz", "scfde_2400", {"max_rvs": 3, "clip": 5.2}),
        ( 18.0,  9, "2.4 kHz", "scfde_2400", {"max_rvs": 3, "clip": 5.6}),
        ( 20.0, 10, "2.4 kHz", "scfde_2400", {"max_rvs": 3, "clip": 5.6}),
    ]

    print("\n" + "=" * 130)
    print("MEASURED AWGN SNR SWEEP (-24 dB to +20 dB, STRICT <= 2.4 kHz SSB BW) — PROMOTED L4 v2 (5.00M d=256)")
    print("=" * 130)
    print(
        f"{'SNR2500':>7} | {'MCS':>3} | {'BW':>7} | {'Pass':>4} | {'AvgRV':>5} | "
        f"{'Binary(Raw)':>11} | {'Winlink':>10} | {'Prose':>10} | {'Python':>10} | {'JSON(+TV)':>10} | {'Raw/5s':>7}"
    )
    print("-" * 130)

    r_bin = ratios["binary"][0]
    r_wl = ratios["winlink"][0]
    r_pr = ratios["prose"][0]
    r_py = ratios["python"][0]
    r_js = ratios["json"][0]

    trials = 5
    for snr, mcs, bw_lbl, pname, cfg in points:
        ok = 0
        rv_tot = 0
        if mcs < 0:
            # Deep Floor 100 Hz M-FSK (MCS -2: 7 B / 13.7 s slot; MCS -1: 13 B / 14.0 s slot)
            pb = 7 if mcs == -2 else 13
            slot_s = 13.7 if mcs == -2 else 14.0
            for tr in range(trials):
                msg = np.random.default_rng(4000 + abs(mcs) * 100 + int(snr * 10) + tr).bytes(pb)
                def _ch_df(iq, slot_idx, _s=snr, _t=tr):
                    g = np.random.default_rng(88000 + _t * 37 + slot_idx * 13 + int((_s + 30) * 100))
                    return add_awgn_snr2500(iq, _s, rng=g)
                res = run_deep_floor_loopback(msg, mcs_id=mcs, channel_fn=_ch_df, max_slots=cfg["max_slots"])
                if res.ok and res.payload == msg:
                    ok += 1
                rv_tot += res.rv_used
            avg_rv = rv_tot / trials
            raw_bps = (ok / trials) * (pb * 8.0) / (slot_s * 1.07 * avg_rv)
        else:
            prof = SCFDE_PROFILES[pname]
            ldpc = make_ldpc_for_mcs(mcs, profile=prof)
            pb = (ldpc.k_bits // 8) - 6
            for tr in range(trials):
                msg = np.random.default_rng(5000 + mcs * 100 + int((snr + 30) * 10) + tr).bytes(pb)
                def _ch_sc(iq, rv, _s=snr, _t=tr):
                    g = np.random.default_rng(99000 + _t * 41 + rv * 11 + int((_s + 30) * 100))
                    return add_awgn_snr2500(iq, _s, rng=g)
                res = run_scfde_ir_harq_loopback(
                    msg,
                    mcs_id=mcs,
                    channel_fn=_ch_sc,
                    profile=prof,
                    max_rvs=cfg["max_rvs"],
                    clip_papr_db=cfg["clip"],
                    denoiser=dn,
                    equalizer=eq,
                    turbo_iters=0,
                )
                if res.ok and res.payload == msg:
                    ok += 1
                rv_tot += res.rv_used
            avg_rv = rv_tot / trials
            raw_bps = (ok / trials) * (pb * 8.0) / (prof.subframe_duration_s * 1.07 * avg_rv)

        def _fmt(v: float) -> str:
            return f"{v/1000:6.2f} kbps" if v >= 1000 else f"{v:6.1f} bps "

        raw_5s = raw_bps * 5.0 / 8.0
        print(
            f"{snr:>+5.1f}dB | {mcs:>+3d} | {bw_lbl:>7} | {ok:>2}/{trials} | {avg_rv:>4.2f}x | "
            f"{_fmt(raw_bps * r_bin):>11} | {_fmt(raw_bps * r_wl):>10} | {_fmt(raw_bps * r_pr):>10} | "
            f"{_fmt(raw_bps * r_py):>10} | {_fmt(raw_bps * r_js):>10} | {raw_5s:>6.0f}B"
        )
    print("=" * 130)


if __name__ == "__main__":
    main()
