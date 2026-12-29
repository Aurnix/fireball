"""Fast standalone benchmark for promoted L4 v2 + pure-INT8 Task Vectors + Online Fast Weights."""

from __future__ import annotations

from pathlib import Path
import sys
import time

import zstandard

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hf_ai_modem.l4_codec import (
    ByteBPETokenizer,
    EmbeddedL4Codec,
    HFRWKVWeightsInt8,
    QSOContextSession,
    TaskVectorInt8,
    merge_task_vectors_int8,
)


def main() -> None:
    models = ROOT / "models"
    bw = HFRWKVWeightsInt8.load(models / "hf_rwkv_l4_lite.hfrwkv")
    tok = ByteBPETokenizer.load(models / "tokenizer_bpe4k.json")
    z19 = zstandard.ZstdCompressor(level=19)

    tv_pr = TaskVectorInt8.load(models / "tv_prose.hftv")
    tv_cd = TaskVectorInt8.load(models / "tv_code.hftv")
    tv_hf = TaskVectorInt8.load(models / "tv_hf_winlink.hftv")
    tv_js = TaskVectorInt8.load(models / "tv_json_telem.hftv")

    t0 = time.perf_counter()
    w_js = merge_task_vectors_int8(bw, [(256, tv_js)])
    merge_ms = (time.perf_counter() - t0) * 1000.0
    w_js_neg = merge_task_vectors_int8(bw, [(256, tv_js), (-102, tv_pr)])
    w_hf = merge_task_vectors_int8(bw, [(256, tv_hf)])
    w_hf_pr = merge_task_vectors_int8(bw, [(154, tv_hf), (102, tv_pr)])
    w_pr = merge_task_vectors_int8(bw, [(256, tv_pr)])
    w_cd_half = merge_task_vectors_int8(bw, [(128, tv_cd)])

    json_stream = b"\n".join(
        f'{{"ts":{1735420800+i*30},"call":"K6PGV","grid":"CM96","snr_db":{-2.5+0.4*i:.1f},"mcs":2,"vbat":{12.4-0.02*i:.2f},"temp_c":{38.2+0.3*i:.1f},"crc_ok":true}}'.encode()
        for i in range(18)
    )
    prose_txt = (
        b"The propagation of high-frequency radio waves across the ionosphere depends strongly on "
        b"solar flux, geomagnetic activity, and the time of day. During quiet mid-latitude evenings, "
        b"signals on forty meters bounce cleanly off the F2 layer with modest multipath delay spread "
        b"of half a millisecond to one millisecond. However, distant thunderstorm activity injects "
        b"impulsive non-Gaussian lightning static across the entire passband, while adjacent voice "
        b"and Morse stations create sharp narrowband interference peaks. Combining a low-PAPR "
        b"single-carrier waveform with an integer neural arithmetic coder allows portable five-watt "
        b"transceivers to pass long emails and source files in a single five-second transmission "
        b"without overheating the final amplifier or relying on proprietary hardware modems."
    )
    winlink_txt = (
        b"From: K6PGV@winlink.org\nTo: N6DIV@winlink.org\nSubject: Monterey Weather & Dive Report\n\n"
        b"Conditions at Breakwater Cove are calm this morning. Visibility 25 ft, water temp 54F, "
        b"light NW breeze 8 knots. Operating portable on 40m USB with Xiegu X6100 at 5 watts "
        b"internal battery and EFHW wire in the cypress trees. Signal reports S7 to S9 across CA.\n"
        b"Will check back on 7074 kHz at 1800 UTC. 73 de K6PGV\n"
    )
    chat_txt = b"CQ CQ DE K6PGV/P CM96 X6100 5W portable Monterey Bay, how copy?"
    qso_turns = [
        b"K6PGV: CQ CQ DE K6PGV/P CM96 X6100 5W Monterey Bay, over.",
        b"N6DIV: K6PGV DE N6DIV/M 579 in Santa Cruz, copying you solid on 40m, over.",
        b"K6PGV: N6DIV DE K6PGV QSL 589 here at Pacific Grove, running EFHW wire in the cypress trees, over.",
        b"N6DIV: K6PGV DE N6DIV roger on the EFHW! How is the Monterey Bay swell looking for Saturday diving? Over.",
        b"K6PGV: N6DIV DE K6PGV NOAA buoy 46042 showing 5 ft NW at 11s, Breakwater Cove vis 25 ft, water 54F, over.",
        b"N6DIV: K6PGV DE N6DIV sounds great! Bringing two AL80 nitrox 32% tanks and camera housing, meet 0800 local? Over.",
        b"K6PGV: N6DIV DE K6PGV QSL 0800 local at the Breakwater wall, will send updated METAR via Winlink tonight, over.",
        b"N6DIV: K6PGV DE N6DIV roger wilco, thanks for the QSO on 40m, 73 de N6DIV SK.",
    ]
    py_code = (ROOT / "src" / "hf_ai_modem" / "l3_link" / "interleaver.py").read_bytes()[:1400]

    rows = [
        ("1-Sent Chat", chat_txt, "hf_winlink", w_hf),
        ("Winlink Email", winlink_txt, "0.6hf+0.4pr", w_hf_pr),
        ("English Prose", prose_txt, "prose", w_pr),
        ("Real Python", py_code, "0.5*code", w_cd_half),
        ("JSON Stream", json_stream, "json_telem", w_js),
        ("JSON (neg-pr)", json_stream, "js-0.4pr", w_js_neg),
    ]

    print(f"L4 v2 ({bw.param_count()/1e6:.2f}M, D={bw.d_model}) + Task Vectors (merge={merge_ms:.0f} ms) + FastWeights")
    print("=" * 116)
    print(
        f"{'Payload':<15} | {'Raw':>5} | {'zstd19':>6} | {'Base(St)':>8} | {'+TV(St)':>13} | "
        f"{'Base(+FW)':>9} | {'+TV(+FW)':>13} | {'Recipe':<11} | {'Best (b/B)':>12}"
    )
    print("-" * 116)
    base_cache: dict[int, tuple[int, int]] = {}
    for label, data, recipe, w_tv in rows:
        key = id(data)
        if key not in base_cache:
            bs = len(EmbeddedL4Codec(bw, tok, use_fast_weights=False).encode_compact(data))
            bf = len(EmbeddedL4Codec(bw, tok, use_fast_weights=True).encode_compact(data))
            base_cache[key] = (bs, bf)
        bs, bf = base_cache[key]
        ts = len(EmbeddedL4Codec(w_tv, tok, use_fast_weights=False).encode_compact(data))
        ctf = EmbeddedL4Codec(w_tv, tok, use_fast_weights=True)
        pkt = ctf.encode_compact(data)
        assert ctf.decode_compact(pkt) == data
        tf = len(pkt)
        best = min(bs, bf, ts, tf)
        print(
            f"{label:<15} | {len(data):>4}B | {len(z19.compress(data)):>5}B | {bs:>7}B | "
            f"{ts:>5}B({ts-bs:+4d}) | {bf:>8}B | {tf:>5}B({tf-bf:+4d}) | {recipe:<11} | "
            f"{len(data)/best:>5.2f}x ({best*8/len(data):.2f})"
        )

    def _qso(ww, fw):
        tx = QSOContextSession(ww, tok, use_fast_weights=fw)
        rx = QSOContextSession(ww, tok, use_fast_weights=fw)
        tot = 0
        for t in qso_turns:
            wire = tx.encode_turn(t)
            assert rx.decode_turn(wire) == t
            tot += len(wire)
        return tot

    qr = sum(len(t) for t in qso_turns)
    qbs, qbf = _qso(bw, False), _qso(bw, True)
    qts, qtf = _qso(w_hf_pr, False), _qso(w_hf_pr, True)
    best_q = min(qbs, qbf, qts, qtf)
    print(
        f"{'8-Turn QSO':<15} | {qr:>4}B | {len(z19.compress(b'\\n'.join(qso_turns))):>5}B | {qbs:>7}B | "
        f"{qts:>5}B({qts-qbs:+4d}) | {qbf:>8}B | {qtf:>5}B({qtf-qbf:+4d}) | {'0.6hf+0.4pr':<11} | "
        f"{qr/best_q:>5.2f}x ({best_q*8/qr:.2f})"
    )
    print("=" * 116)


if __name__ == "__main__":
    main()
