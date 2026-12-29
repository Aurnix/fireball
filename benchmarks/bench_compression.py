"""L4 compression benchmark across prose, Winlink, chat, code, JSON & random binary."""

from __future__ import annotations

from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hf_ai_modem.l4_codec import (
    ByteBPETokenizer,
    EmbeddedL4Codec,
    HFRWKVWeightsInt8,
    QSOContextSession,
)
from hf_ai_modem.l4_codec.framing import decode_frame, encode_frame
from hf_ai_modem.l4_codec.llm_arith import Order0ByteBaseline, decode_tokens, encode_tokens

try:
    import zstandard as zstd
except ImportError:
    zstd = None


CASES: list[tuple[str, bytes]] = [
    (
        "1-Sent HF Chat (76 B)",
        b"Arrived at Moss Landing harbor 1510Z, wind NW 14kt, battery 12.7V, QRV 7074.",
    ),
    (
        "Winlink Email (429 B)",
        b"From: N6DIV@winlink.org\nTo: K6SEA@winlink.org\nSubject: Monterey Dive & Weather Log\n\n"
        b"Completed two dives at Breakwater Cove this morning. Visibility 25 feet, water temp 54F, "
        b"light northwest swell at 3 feet. Running the X6100 on 5 watts internal battery into a "
        b"linked dipole strung from the bluff. Evening band conditions look noisy with static "
        b"crashes on 40m, so will try 20m at 0100Z. Let me know if you need the tide chart. 73!\n",
    ),
    (
        "English Prose (792 B)",
        b"The propagation of high-frequency radio waves across the ionosphere depends strongly on "
        b"solar flux, geomagnetic activity, and the time of day. During quiet mid-latitude evenings, "
        b"signals on forty meters bounce cleanly off the F2 layer with modest multipath delay spread "
        b"of half a millisecond to one millisecond. However, distant thunderstorm activity injects "
        b"impulsive non-Gaussian lightning static across the entire passband, while adjacent voice "
        b"and Morse stations create sharp narrowband interference peaks. Combining a low-PAPR "
        b"single-carrier waveform with an integer neural arithmetic coder allows portable five-watt "
        b"transceivers to pass long emails and source files in a single five-second transmission "
        b"without overheating the final amplifier or relying on proprietary hardware modems.\n",
    ),
    (
        "Python Code (587 B)",
        b"def selective_harq_step(buf, subframe_idx, rx_llrs, ldpc_decoder):\n"
        b"    \"\"\"Combine incoming soft LLRs and attempt CRC-verified LDPC decode.\"\"\"\n"
        b"    combined = buf.combine(subframe_idx, rx_llrs)\n"
        b"    bits, ok = ldpc_decoder.decode(combined, max_iter=30, damping=0.75)\n"
        b"    if not ok:\n"
        b"        bits, ok = ldpc_decoder.decode(combined, max_iter=30, osd_order=2)\n"
        b"    if ok:\n"
        b"        buf.mark_acked(subframe_idx)\n"
        b"        return bits, True\n"
        b"    return None, False\n\n"
        b"def format_csi_report(snr_db, doppler_hz, mcs):\n"
        b"    return {'snr_2500': round(snr_db, 1), 'doppler': round(doppler_hz, 2), 'mcs': mcs}\n",
    ),
    (
        "JSON Telemetry (313 B)",
        b'{"station":"K6PGV","grid":"CM96ao","rig":"Xiegu X6100 Turbo","fw":"0.3.17",'
        b'"freq_hz":7074000,"mode":"UW-SC-FDE","bw_hz":2400,"snr_2500_db":-1.5,'
        b'"doppler_hz":0.4,"mcs":2,"vbat_v":12.48,"temp_c":38.2,"subframes_ok":[1,1,1,0,1],'
        b'"notes":"Heavy QRN from inland storm cell, Cauchy blanker active, retrying subframe 3"}\n',
    ),
]


def main() -> None:
    rng = np.random.default_rng(999)
    all_cases = CASES + [("Random Binary (512 B)", rng.bytes(512))]

    w_path = ROOT / "models" / "hf_rwkv_l4_lite.hfrwkv"
    t_path = ROOT / "models" / "tokenizer_bpe4k.json"
    d_path = ROOT / "models" / "zstd_hf_dict.bin"

    if w_path.exists() and t_path.exists():
        weights = HFRWKVWeightsInt8.load(w_path)
        tok = ByteBPETokenizer.load(t_path)
        hf_dict = d_path.read_bytes() if d_path.exists() else None
        codec = EmbeddedL4Codec(weights, tok, use_copy_cache=True, hf_dict=hf_dict)
        z_plain = zstd.ZstdCompressor(level=19) if zstd else None
        z_dict = (
            zstd.ZstdCompressor(level=19, dict_data=zstd.ZstdCompressionDict(hf_dict))
            if (zstd and hf_dict)
            else None
        )

        print(
            f"L4 Phase 1 Benchmark — HF-RWKV-INT8 ({weights.param_count()/1e6:.2f}M params, "
            f"{w_path.stat().st_size/1e6:.2f} MB)"
        )
        print("-" * 100)
        print(
            f"{'Corpus':<24} | {'Raw':>5} | {'zstd-19':>11} | {'zstd+dict':>11} | "
            f"{'HF-RWKV-INT8':>14} | {'b/B':>5} | {'enc ms':>7}"
        )
        print("-" * 100)
        for label, data in all_cases:
            n = len(data)
            zp = f"{len(z_plain.compress(data)):4d}B ({n/len(z_plain.compress(data)):4.2f}x)" if z_plain else "n/a"
            zd = f"{len(z_dict.compress(data)):4d}B ({n/len(z_dict.compress(data)):4.2f}x)" if z_dict else "n/a"
            t0 = time.perf_counter()
            pkt = codec.encode_compact(data)
            enc_ms = (time.perf_counter() - t0) * 1000.0
            assert codec.decode_compact(pkt) == data
            bpb = (len(pkt) * 8.0) / n
            print(
                f"{label:<24} | {n:4d}B | {zp:>11} | {zd:>11} | "
                f"{len(pkt):4d}B ({n/len(pkt):4.2f}x)    | {bpb:5.2f} | {enc_ms:6.1f}ms"
            )

        # Stateful 4-turn QSO demo
        turns = [
            b"K6PGV: Calling N6DIV on 40m from Pacific Grove, running X6100 at 5 watts.",
            b"N6DIV: K6PGV solid copy from Pacific Grove! Your X6100 signal is -8 dB here.",
            b"K6PGV: Roger N6DIV, copying you well too. Water temp at Breakwater Cove is 54F.",
            b"N6DIV: Copy Breakwater Cove 54F, K6PGV. Meet at 0800 local tomorrow, 73!",
        ]
        tx = QSOContextSession(weights, tok, use_copy_cache=True, system_preamble=b"HF QSO:\n")
        rx = QSOContextSession(weights, tok, use_copy_cache=True, system_preamble=b"HF QSO:\n")
        raw_tot = sum(len(t) for t in turns)
        stateless_tot = sum(len(codec.encode_compact(t)) for t in turns)
        stateful_tot = 0
        for t in turns:
            w = tx.encode_turn(t)
            assert rx.decode_turn(w) == t
            stateful_tot += len(w)
        print("-" * 100)
        print(
            f"4-Turn Stateful QSO      | {raw_tot:4d}B | stateless={stateless_tot:3d}B "
            f"({raw_tot/stateless_tot:.2f}x) -> stateful={stateful_tot:3d}B "
            f"({raw_tot/stateful_tot:.2f}x, {stateful_tot*8/raw_tot:.2f} b/B)"
        )
    else:
        print("Trained weights not found; running Order-0 placeholder baseline.")
        for label, data in all_cases:
            frame = encode_frame(
                data,
                lm_encoder=lambda b: (Order0ByteBaseline.codec_id, encode_tokens(b, Order0ByteBaseline())),
            )
            dec = decode_frame(
                frame,
                lm_decoder=lambda _c, b, n: bytes(decode_tokens(b, n, Order0ByteBaseline())),
            )
            assert dec.payload == data
            print(f"{label:<24} | raw={len(data):4d}B | wire={len(frame):4d}B")


if __name__ == "__main__":
    main()
