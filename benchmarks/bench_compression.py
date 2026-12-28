"""L4 compression benchmark across the 3 mandatory corpora (prose, code, random binary)."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hf_ai_modem.l4_codec.framing import decode_frame, encode_frame
from hf_ai_modem.l4_codec.llm_arith import Order0ByteBaseline, decode_tokens, encode_tokens


PROSE = (
    b"DE W1AW K1ABC: Portable X6100 on 40m running 5 watts into an end-fed half-wave. "
    b"Weather is clear, wind light northwest, battery at 12.6 volts. Copy solid over the "
    b"ridge despite heavy evening lightning static on the band. Standing by for your traffic.\n"
) * 4

CODE = (
    b"def noise_whitened_mmse(rx_f, h_f, n_psd):\n"
    b"    denom = (abs(h_f) ** 2) + max(n_psd, 1e-9)\n"
    b"    return rx_f * h_f.conjugate() / denom\n\n"
) * 6


def _order0_enc(data: bytes):
    m = Order0ByteBaseline()
    return m.codec_id, encode_tokens(data, m)


def _order0_dec(_cid, body: bytes, raw_len: int) -> bytes:
    m = Order0ByteBaseline()
    return bytes(decode_tokens(body, raw_len, m))


def main() -> None:
    rng = np.random.default_rng(1337)
    random_bin = rng.bytes(1024)

    corpora = [
        ("English HF Prose", PROSE),
        ("Python Source Code", CODE),
        ("Random Binary (1 kB)", random_bin),
    ]
    print("L4 Framing & Baseline Determinism Benchmark (pre-Phase-1 Order-0 placeholder)")
    print("-" * 76)
    for label, data in corpora:
        frame = encode_frame(data, lm_encoder=_order0_enc)
        dec = decode_frame(frame, lm_decoder=_order0_dec)
        assert dec.payload == data, f"Mismatch on {label}"
        bpb = (len(frame) * 8.0) / len(data)
        ratio = len(data) / len(frame)
        print(
            f"{label:<22} | raw={len(data):5d}B | wire={len(frame):5d}B | "
            f"codec={dec.header.codec_id.name:<12} | {bpb:5.2f} b/B ({ratio:4.2f}x)"
        )


if __name__ == "__main__":
    main()
