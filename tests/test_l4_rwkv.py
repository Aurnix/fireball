"""Unit tests for Phase 1: Byte-BPE, CopyCache, parallel RG-LRU scan, and pure-INT8 HF-RWKV."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

from hf_ai_modem.constants import CodecID
from hf_ai_modem.l4_codec.copy_cache import IntegerCopyCache
from hf_ai_modem.l4_codec.model_torch import (
    HFRWKVTorch,
    export_torch_to_int8,
    parallel_rglru_scan,
)
from hf_ai_modem.l4_codec.rwkv_int8 import (
    HFRWKVInt8Model,
    HFRWKVWeightsInt8,
    lut_tables_sha256,
)
from hf_ai_modem.l4_codec.session import EmbeddedL4Codec, QSOContextSession
from hf_ai_modem.l4_codec.tokenizer import ByteBPETokenizer, EOS_TOKEN_ID


def test_parallel_rglru_scan_matches_sequential() -> None:
    torch.manual_seed(42)
    B, T, D = 3, 65, 16
    a = torch.sigmoid(torch.randn(B, T, D))
    b = (1.0 - a) * torch.sigmoid(torch.randn(B, T, D)) * torch.tanh(torch.randn(B, T, D))

    h_par = parallel_rglru_scan(a, b)

    h_seq = torch.zeros_like(b)
    prev = torch.zeros(B, D)
    for t in range(T):
        prev = a[:, t, :] * prev + b[:, t, :]
        h_seq[:, t, :] = prev

    assert torch.allclose(h_par, h_seq, atol=1e-5)


def test_byte_bpe_tokenizer_lossless_on_arbitrary_bytes(tmp_path: Path) -> None:
    corpus = [
        b"CQ CQ DE K1ABC K1ABC PSE K\n" * 40,
        b'{"call":"W6XYZ","snr":-18.5,"mcs":-1,"vbat":12.6}\n' * 40,
        b"def equalize(rx, h, n): return rx * h.conj() / (abs(h)**2 + n)\n" * 40,
    ]
    tok = ByteBPETokenizer.train_from_corpus(corpus, vocab_size=384, min_pair_freq=3)
    assert tok.vocab_size > 257

    tok_path = tmp_path / "tok.json"
    sha = tok.save(tok_path)
    tok2 = ByteBPETokenizer.load(tok_path)
    assert tok2.merges == tok.merges
    assert hashlib.sha256(tok_path.read_bytes()).hexdigest() == sha

    rng = np.random.default_rng(7)
    edge_cases = [
        b"",
        b"\x00\x01\x02\xff\xfe\x80\xc0",   # invalid UTF-8 + NUL bytes
        "73 de K1ABC 🦈 Monterey 36.6°N".encode("utf-8"),
        b"CQ CQ DE K1ABC K1ABC PSE K\n",
        rng.bytes(512),
    ]
    for raw in edge_cases:
        ids = tok2.encode_chunked(raw, add_eos=True)
        assert ids[-1] == EOS_TOKEN_ID
        assert tok2.decode(ids) == raw


def test_torch_to_int8_parity_and_binary_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(123)
    model_fp = HFRWKVTorch(vocab_size=320, d_model=48, d_ff=96, n_layers=2).eval()
    weights = export_torch_to_int8(model_fp)

    # Save & reload with SHA-256 verification
    wpath = tmp_path / "tiny.hfrwkv"
    sha = weights.save(wpath)
    loaded = HFRWKVWeightsInt8.load(wpath, expected_sha256=sha)
    assert loaded.param_count() == weights.param_count()

    # Compare FP32 logits vs pure-integer INT8 logits over a 12-token sequence
    seq = [256, 65, 66, 67, 32, 68, 69, 32, 75, 49, 65, 66]
    with torch.no_grad():
        fp_logits = model_fp(torch.tensor([seq], dtype=torch.long))[0].numpy()

    int_model = HFRWKVInt8Model(loaded, use_copy_cache=False, use_fast_weights=False)
    # After reset_context(), int_model has already run step(256)
    int_logits = [int_model._cur_logits_q8.astype(np.float64) / 256.0]
    for tok in seq[1:]:
        int_model.step(tok)
        int_logits.append(int_model._cur_logits_q8.astype(np.float64) / 256.0)
    int_logits_arr = np.stack(int_logits, axis=0)

    # Cosine similarity between FP32 and pure-INT8 logits should be very high (>0.98)
    dot = np.sum(fp_logits * int_logits_arr, axis=1)
    norms = np.linalg.norm(fp_logits, axis=1) * np.linalg.norm(int_logits_arr, axis=1) + 1e-9
    cos_sim = dot / norms
    assert float(np.min(cos_sim)) > 0.98


def test_embedded_codec_compact_and_qso_context_bit_exact() -> None:
    torch.manual_seed(9)
    tok = ByteBPETokenizer.train_from_corpus(
        [b"DE K1ABC W6XYZ 599 QTH MONTEREY 73\n" * 50],
        vocab_size=320,
        min_pair_freq=2,
    )
    model_fp = HFRWKVTorch(vocab_size=tok.vocab_size, d_model=32, d_ff=64, n_layers=2).eval()
    weights = export_torch_to_int8(model_fp)

    codec = EmbeddedL4Codec(weights, tok, use_copy_cache=True)
    msg = b"DE K1ABC W6XYZ 599 QTH MONTEREY 73"

    # Compact 1-byte header mode
    pkt_a = codec.encode_compact(msg)
    pkt_b = codec.encode_compact(msg)
    assert pkt_a == pkt_b
    assert codec.decode_compact(pkt_a) == msg

    # Full framed mode
    frm = codec.encode_framed(msg, session_seq=42)
    assert codec.decode_framed(frm) == msg

    # Stateful multi-turn QSO session
    tx = QSOContextSession(weights, tok, system_preamble=b"HF QSO K1ABC/W6XYZ:\n")
    rx = QSOContextSession(weights, tok, system_preamble=b"HF QSO K1ABC/W6XYZ:\n")
    turns = [
        b"K1ABC: Running X6100 5W from Pacific Grove, battery 12.6V.",
        b"W6XYZ: Solid copy K1ABC in Pacific Grove, SNR -14 dB here.",
        b"K1ABC: Roger W6XYZ, switching to 500 Hz SC-FDE for weather file.",
    ]
    for t in turns:
        wire = tx.encode_turn(t)
        assert rx.decode_turn(wire) == t


def test_copy_cache_boosts_repeated_unseen_callsign() -> None:
    cache = IntegerCopyCache(window_tokens=64)
    for t in [10, 20, 30, 10, 20]:
        cache.step(t)
    base = np.zeros(64, dtype=np.int32)
    boosted = cache.apply_bias(base)
    # Token 30 followed (10, 20) earlier -> must get strictly highest boost
    assert int(boosted[30]) > 0
    assert int(np.argmax(boosted)) == 30
    assert len(lut_tables_sha256()) == 64


def test_pinned_trained_l4_model_manifest_and_compression() -> None:
    """When trained weights exist locally, verify SHA-256 manifest pin & real gain over raw."""
    import json

    root = Path(__file__).resolve().parents[1]
    w_path = root / "models" / "hf_rwkv_l4_lite.hfrwkv"
    t_path = root / "models" / "tokenizer_bpe4k.json"
    m_path = root / "models" / "MANIFEST.json"
    if not (w_path.exists() and t_path.exists()):
        return

    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    entry = manifest["models"]["l4_embedded_0x01"]
    assert entry["lut_sha256"] == lut_tables_sha256()

    weights = HFRWKVWeightsInt8.load(w_path, expected_sha256=entry["sha256"])
    tok = ByteBPETokenizer.load(t_path)
    codec = EmbeddedL4Codec(weights, tok, use_copy_cache=True)

    sample = (
        b"Portable X6100 operating on 40 meters from Pacific Grove with five watts into an "
        b"end-fed half-wave antenna. Copy is solid despite evening lightning static. 73!"
    )
    pkt = codec.encode_compact(sample)
    assert codec.decode_compact(pkt) == sample
    # Must achieve > 2.5x compression even on a 158-byte single message
    assert len(pkt) < len(sample) / 2.5


def test_deterministic_online_fast_weights_roundtrip_and_gain() -> None:
    """Pure-integer online fast weights stay bit-exact TX<->RX and crush structured/code streams."""
    root = Path(__file__).resolve().parents[1]
    w_path = root / "models" / "hf_rwkv_l4_lite.hfrwkv"
    t_path = root / "models" / "tokenizer_bpe4k.json"
    if not (w_path.exists() and t_path.exists()):
        return

    weights = HFRWKVWeightsInt8.load(w_path)
    tok = ByteBPETokenizer.load(t_path)

    # Disable the independent LZP match model on both sides: this assertion measures
    # the online fast-weight gain alone (the match model has its own test below).
    c_static = EmbeddedL4Codec(
        weights, tok, use_copy_cache=True, use_fast_weights=False, use_match_model=False
    )
    c_fast = EmbeddedL4Codec(
        weights, tok, use_copy_cache=True, use_fast_weights=True, use_match_model=False
    )

    json_stream = b"\n".join(
        f'{{"ts":{1735420800+i*30},"call":"K6PGV","grid":"CM96","snr_db":{-2.5+0.4*i:.1f},"mcs":2,"vbat":{12.4-0.02*i:.2f},"crc_ok":true}}'.encode()
        for i in range(14)
    )
    pkt_s = c_static.encode_compact(json_stream)
    pkt_f = c_fast.encode_compact(json_stream)
    pkt_f2 = c_fast.encode_compact(json_stream)

    assert pkt_f == pkt_f2
    assert c_fast.decode_compact(pkt_f) == json_stream
    # Online fast weights must slash >50% off static RWKV+CopyCache on structured telemetry!
    assert len(pkt_f) < len(pkt_s) * 0.50

    # Also verify stateful multi-turn QSO session stays bit-exact with fast weights warm across turns
    tx = QSOContextSession(weights, tok, use_fast_weights=True)
    rx = QSOContextSession(weights, tok, use_fast_weights=True)
    for turn in (
        b"K6PGV: CQ DE K6PGV/P CM96 X6100 5W Monterey Bay, over.",
        b"N6DIV: K6PGV DE N6DIV 589 Santa Cruz, buoy 46042 swell 5ft NW, over.",
        b"K6PGV: N6DIV DE K6PGV QSL buoy 46042, Breakwater Cove 0800 local 73!",
    ):
        wire = tx.encode_turn(turn)
        assert rx.decode_turn(wire) == turn


def test_lzp_match_model_independent_of_fast_weights() -> None:
    """The pure-integer LZP match model is independent of fast weights and bit-exact."""
    root = Path(__file__).resolve().parents[1]
    w_path = root / "models" / "hf_rwkv_l4_lite.hfrwkv"
    t_path = root / "models" / "tokenizer_bpe4k.json"
    if not (w_path.exists() and t_path.exists()):
        return

    weights = HFRWKVWeightsInt8.load(w_path)
    tok = ByteBPETokenizer.load(t_path)
    json_stream = b"\n".join(
        f'{{"ts":{1735420800+i*30},"call":"K6PGV","grid":"CM96","snr_db":{-2.5+0.4*i:.1f},"mcs":2,"vbat":{12.4-0.02*i:.2f},"crc_ok":true}}'.encode()
        for i in range(14)
    )
    c_plain = EmbeddedL4Codec(
        weights, tok, use_copy_cache=True, use_fast_weights=False, use_match_model=False
    )
    c_match = EmbeddedL4Codec(
        weights, tok, use_copy_cache=True, use_fast_weights=False, use_match_model=True
    )
    pkt_plain = c_plain.encode_compact(json_stream)
    pkt_match = c_match.encode_compact(json_stream)
    assert c_match.decode_compact(pkt_match) == json_stream
    assert len(pkt_match) < len(pkt_plain)


def test_pure_integer_task_vectors_merge_and_arithmetic(tmp_path: Path) -> None:
    """Verify .hftv save/load SHA-256, pure-int multi-vector merge, blending & negation."""
    from hf_ai_modem.l4_codec.task_vectors import (
        TaskVectorInt8,
        extract_task_vector_from_torch,
        merge_task_vectors_int8,
    )

    torch.manual_seed(17)
    base_fp = HFRWKVTorch(vocab_size=320, d_model=32, d_ff=64, n_layers=2).eval()
    ft_fp = HFRWKVTorch(vocab_size=320, d_model=32, d_ff=64, n_layers=2).eval()
    ft_fp.load_state_dict(base_fp.state_dict())
    with torch.no_grad():
        for p in ft_fp.parameters():
            p.add_(0.02 * torch.randn_like(p))

    base_w = export_torch_to_int8(base_fp)
    tv = extract_task_vector_from_torch(base_fp, ft_fp, name="demo", r_layer=4, r_embed=6)
    p_tv = tmp_path / "demo.hftv"
    sha = tv.save(p_tv)
    tv2 = TaskVectorInt8.load(p_tv, expected_sha256=sha)

    # Pure-integer merge must be strictly deterministic and non-trivial
    m1 = merge_task_vectors_int8(base_w, [(256, tv2)])
    m2 = merge_task_vectors_int8(base_w, [(256, tv2)])
    assert np.array_equal(m1.embed_i8, m2.embed_i8)
    assert np.array_equal(m1.embed_scale_q16, m2.embed_scale_q16)
    assert not np.array_equal(m1.embed_i8, base_w.embed_i8)

    # Negation + addition cancels cleanly to zero delta
    m_cancel = merge_task_vectors_int8(base_w, [(128, tv2), (-128, tv2)])
    assert np.array_equal(m_cancel.embed_i8, base_w.embed_i8)

    # If trained task vectors exist locally, verify pinned JSON specialist improves over base!
    root = Path(__file__).resolve().parents[1]
    tv_json_p = root / "models" / "tv_json_telem.hftv"
    w_p = root / "models" / "hf_rwkv_l4_lite.hfrwkv"
    t_p = root / "models" / "tokenizer_bpe4k.json"
    if tv_json_p.exists() and w_p.exists() and t_p.exists():
        bw = HFRWKVWeightsInt8.load(w_p)
        tok = ByteBPETokenizer.load(t_p)
        tv_js = TaskVectorInt8.load(tv_json_p)
        wj = merge_task_vectors_int8(bw, [(256, tv_js)])
        js = b"\n".join(
            f'{{"ts":{1735420800+i*30},"call":"K6PGV","snr":{i:.1f},"ok":true}}'.encode()
            for i in range(12)
        )
        c_base = EmbeddedL4Codec(bw, tok, use_fast_weights=False)
        c_js = EmbeddedL4Codec(wj, tok, use_fast_weights=False)
        pkt = c_js.encode_compact(js)
        assert c_js.decode_compact(pkt) == js
        assert len(pkt) < len(c_base.encode_compact(js))
