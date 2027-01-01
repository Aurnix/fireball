"""Opt-in raw bytes survive WAV transport with no inferred filename or conversion."""
import base64
import gzip
import hashlib
import io
import json

import numpy as np
import pytest

from hf_ai_modem.hfbench import AUDIO_FS, FS, MODES, __main__ as cli, audio, binary, frames as wire, link


@pytest.mark.parametrize("mode", MODES)
def test_optional_file_is_byte_identical_after_a_selective_retry(mode):
    rng = np.random.default_rng(721)
    payload = gzip.compress(rng.bytes(2*wire.size(mode)), mtime=0)
    tx = link.generate(mode, seed=201, payload=payload)
    assert tx["frames"] == 3
    assert tx["file_bytes"] == len(payload) and tx["file_tag"] == hashlib.blake2s(payload, digest_size=16).hexdigest()
    clean = base64.b64decode(tx["wav_b64"])
    metadata = link.analyze(clean, mode)
    assert metadata["file_bytes"] == len(payload) and "file_b64" not in metadata
    pcm = audio.parse_wav(clean)[0][:, 0].copy()
    width = wire.codec(mode).samples(mode)*(AUDIO_FS//FS)
    start = AUDIO_FS//2 + width
    pcm[start:start+width] = 0
    partial = audio.wav_bytes(pcm)
    rx = link.analyze(partial, mode, include_file=True)
    assert not rx["complete"] and "file_b64" not in rx and "file_tag" not in rx
    ack = base64.b64decode(rx["reply_b64"])
    repair = link.receipt(ack, mode, 8, 201, payload=payload)
    assert repair["missing"] == [1]
    for wrong, seed in ((payload, 202), (payload[:-1], 201)):
        check = link.receipt(ack, mode, 8, seed, payload=wrong)
        assert not check["confirmed_frames"] and check["retry_b64"] is None
    r = link.analyze(base64.b64decode(repair["retry_b64"]), mode, earlier=[partial], include_file=True)
    assert r["complete"] and r["file_tag"] == tx["file_tag"]
    assert base64.b64decode(r["file_b64"], validate=True) == payload


@pytest.mark.parametrize("mode", MODES)
def test_exact_binary_boundaries(mode):
    n = wire.size(mode)
    assert binary.capacity(mode) == 64*n-28
    for count, frames in ((1, 1), (n-28, 1), (n-27, 2), (64*n-28, 64)):
        payload = bytes(count)
        data, info = binary.prepare(mode, 8, 12, payload)
        assert len(data) == n*frames and info["file_bytes"] == count
        assert binary.extract(data, mode) == (payload, info)
    for invalid in (bytes(0), bytes(64*n-27)):
        with pytest.raises(ValueError):
            binary.prepare(mode, 8, 12, invalid)
    with pytest.raises(ValueError):
        binary.prepare(mode, 8, -1, b"raw")


def test_reject_bad_envelope_and_noncanonical_padding():
    m = "sc256"
    blob, _ = binary.prepare(m, 8, 3, b"raw\x00")
    for bad in (blob[:9], blob[:-1], blob[:-1]+b"?", blob+bytes(wire.size(m)),
                blob[:12]+bytes(16)+blob[28:], blob[:4]+bytes(4)+blob[8:]):
        with pytest.raises(ValueError):
            binary.extract(bad, m)
    assert binary.extract(wire.source(m, 1, 3), m) == (None, {})


def test_file_cli_stdin_save_is_exclusive_and_never_saves_synthetic_bytes(monkeypatch, capsys, tmp_path):
    payload = bytes(range(256)) + b"\0"
    signal, receipt, target = [tmp_path/x for x in ("tx.wav", "reply.wav", "capture.bin")]

    class Input:
        buffer = io.BytesIO(payload)

    monkeypatch.setattr(cli.sys, "stdin", Input)
    assert cli.main(["generate", "--payload", "-", "--output", str(signal), "--json"]) == 0
    sent = json.loads(capsys.readouterr().out)
    rx = ["analyze", "--input", str(signal), "--file-output", str(target), "--json"]
    assert cli.main([*rx, "--reply-output", str(receipt)]) == 0
    found = json.loads(capsys.readouterr().out)
    assert target.read_bytes() == payload and "file_b64" not in found and "reply_b64" not in found
    assert found["file_tag"] == sent["file_tag"]
    target.write_bytes(b"existing")
    assert cli.main(rx) == 2 and target.read_bytes() == b"existing"
    capsys.readouterr()
    Input.buffer.seek(0)
    assert cli.main(["receipt", "--payload", "-", "--input", str(receipt), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["complete"]
    assert cli.main(["receipt", "--payload", "-", "--json"]) == 2
    capsys.readouterr()
    signal.write_bytes(base64.b64decode(link.generate(frames=1)["wav_b64"]))
    assert cli.main(rx) == 2 and target.read_bytes() == b"existing"
    assert "verified file" in json.loads(capsys.readouterr().out)["error"]
