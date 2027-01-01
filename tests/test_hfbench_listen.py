"""Offline listener tests with raw pipes and a simulated input callback."""
from contextlib import contextmanager
import base64
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from hf_ai_modem.hfbench import AUDIO_FS, audio, binary, frames, link, listen, record


@pytest.fixture(autouse=True)
def no_input(monkeypatch):
    monkeypatch.setattr(record, "_backend", lambda: pytest.fail("Unexpected device access"))


def _args(tmp_path, *source):
    return [*source, "--mode", "sc256", "--seconds", "6", "--json",
            "--reply-output", str(tmp_path / "reply.wav"),
            "--payload-output", str(tmp_path / "data.bin")]


def _render(n=1, seed=42, mode="sc256"):
    data = frames.source(mode, n, seed)
    tx = frames.render(data, mode, list(range(n)), frames.WAV_GUARD)
    return data, audio.to_pcm(tx)


def _command(tmp_path, seconds):
    args = _args(tmp_path, "--stdin")
    args[args.index("--seconds") + 1] = str(seconds)
    env = dict(os.environ, PYTHONPATH=str(Path(listen.__file__).resolve().parents[2]))
    return subprocess.Popen([sys.executable, "-m", "hf_ai_modem.hfbench.listen", *args],
                            env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE)


def test_command_returns_without_closing_pipe(tmp_path):
    data, pcm = _render()
    # Leave stdin open and send exactly through the 50 ms end guard, well
    # before the end of the reference WAV. A read-until-EOF loop would stall.
    with _command(tmp_path, 6) as proc:
        proc.stdin.write(pcm[:int(AUDIO_FS * 1.7)].tobytes())
        proc.stdin.flush()
        code = proc.wait(timeout=20)
        assert code == 0, (proc.stdout.read(), proc.stderr.read())
        r = json.loads(proc.stdout.read())
    assert r["complete"] and r["status"] == "complete" and r["missing"] == []
    assert r["reply_at_s"] == pytest.approx(1.7)
    assert r["audio_s"] == pytest.approx(1.7)
    assert r["tag"] == frames.tag(data).hex()
    assert (tmp_path / "data.bin").read_bytes() == data
    ack = (tmp_path / "reply.wav").read_bytes()
    assert link.receipt(ack, "sc256", 1, 42)["complete"]
    samples, rate = audio.parse_wav(ack)
    assert 1.25 < len(samples) / rate < 1.3


def test_stalled_open_pipe_times_out_without_output(tmp_path):
    with _command(tmp_path, 1) as proc:
        assert proc.wait(timeout=20) == 3
        r = json.loads(proc.stdout.read())
    assert r["status"] == "timeout" and not list(tmp_path.iterdir())


def test_output_created_while_listening_is_preserved(tmp_path, monkeypatch):
    _, pcm = _render()
    path = tmp_path / "reply.wav"

    def source():
        path.write_bytes(b"reserved")
        return io.BytesIO(pcm.tobytes())

    monkeypatch.setattr(listen, "_raw_input", source)
    assert listen.main(_args(tmp_path, "--stdin")) == 2
    assert path.read_bytes() == b"reserved"
    assert not (tmp_path / "data.bin").exists()


def test_partial_replies_for_only_received_frames(tmp_path, monkeypatch, capsys):
    _, pcm = _render(3)
    start = AUDIO_FS // 2
    size = frames.codec("sc256").samples("sc256") * 5
    pcm[start + size:start + 2 * size] = 0
    monkeypatch.setattr(listen, "_raw_input", lambda: io.BytesIO(pcm.tobytes()))
    assert listen.main(_args(tmp_path, "--stdin")) == 3
    r = json.loads(capsys.readouterr().out)
    assert r["status"] == "partial" and r["missing"] == [1]
    assert r["recovered_frames"] == 2 and not r["complete"]
    assert not (tmp_path / "data.bin").exists()
    ack = (tmp_path / "reply.wav").read_bytes()
    assert link.receipt(ack, "sc256", 3, 42)["missing"] == [1]


@pytest.mark.parametrize("case,code", [
    ("short", 3), ("silence", 3), ("odd", 2), ("wav", 2),
    ("ambiguous", 3), ("wrong_digest", 3),
])
def test_unusable_audio_never_creates_files(tmp_path, monkeypatch, capsys, case, code):
    data, pcm = _render(2)
    if case == "short":
        raw = pcm[:2*AUDIO_FS].tobytes()  # valid first frame, lost end of leg
    elif case == "silence":
        raw = bytes(12 * AUDIO_FS)
    elif case == "odd":
        raw = bytes(111)
    elif case == "wav":
        raw = audio.wav_bytes(pcm)
    elif case == "ambiguous":
        _, other = _render(2, seed=1)
        split = int(1.65 * AUDIO_FS)
        raw = np.r_[pcm[:split], other[split:]].tobytes()
    else:
        header = frames._HEADER.pack(b"F1", 3, 1, 0, 0, 1, bytes(8))
        bad = frames.codec("sc256").encode(header + data[:frames.size("sc256")], "sc256")
        raw = audio.to_pcm(np.pad(bad, frames.WAV_GUARD)).tobytes()
    monkeypatch.setattr(listen, "_raw_input", lambda: io.BytesIO(raw))
    assert listen.main(_args(tmp_path, "--stdin")) == code
    r = json.loads(capsys.readouterr().out)
    assert not list(tmp_path.iterdir())
    if case == "short":
        assert r["status"] == "eof" and r["recovered_frames"] == 1 and r["missing"] == [1]
    elif case == "ambiguous":
        assert r["status"] == "ambiguous"
    elif case == "wrong_digest":
        assert r["status"] == "invalid"


class FakeInput:
    class PortAudioError(Exception):
        pass

    class CallbackStop(Exception):
        pass

    class CallbackAbort(Exception):
        pass

    def __init__(self, problem):
        self.problem = problem
        self.data, samples = _render(mode="ofdm64")
        self.pcm = np.column_stack([np.zeros_like(samples), samples])
        self.closed = False

    def query_devices(self):
        return [dict(name="fake", max_input_channels=2, default_samplerate=48000, hostapi=0)]

    def query_hostapis(self):
        return [dict(name="offline")]

    def check_input_settings(self, **opts):
        assert opts == dict(device=0, channels=2, samplerate=48000, dtype="int16")

    @contextmanager
    def InputStream(self, *, blocksize, callback, finished_callback, latency, **opts):
        self.check_input_settings(**opts)
        assert blocksize == 960
        status = SimpleNamespace(input_overflow=self.problem == "overflow",
                                 input_underflow=self.problem == "underflow")
        try:
            for i in range(0, len(self.pcm) - blocksize, blocksize):
                buf = self.pcm[i:i + blocksize]
                if self.problem == "shape":
                    buf = buf[:, :1]
                callback(buf, len(buf), None, status)
        except (self.CallbackAbort, self.CallbackStop):
            pass
        finished_callback()
        try:
            yield
        finally:
            self.closed = True


@pytest.mark.parametrize("problem", [None, "overflow", "underflow", "shape"])
def test_selected_stereo_lane_and_callback_errors(tmp_path, monkeypatch, problem):
    sd = FakeInput(problem)
    monkeypatch.setattr(record, "_backend", lambda: sd)
    opts = _args(tmp_path, "--device", "0", "--confirm", "--channel", "right")
    opts[opts.index("sc256")] = "ofdm64"
    assert listen.main(opts) == (2 if problem else 0)
    assert sd.closed
    if problem:
        assert not list(tmp_path.iterdir())
    else:
        assert (tmp_path / "data.bin").read_bytes() == sd.data
        assert link.receipt((tmp_path / "reply.wav").read_bytes(), "ofdm64", 1, 42)["complete"]


@pytest.mark.parametrize("source", [
    [], ["--device", "0"], ["--device", "0", "--conf"], ["--device", "-1", "--confirm"],
    ["--stdin", "--confirm"], ["--stdin", "--channel", "right"], ["--stdin", "--device", "0"],
])
def test_input_authorization_before_device_query(tmp_path, source):
    assert listen.main(_args(tmp_path, *source)) == 2
    assert not list(tmp_path.iterdir())


def test_output_and_duration_validation_precede_device_access(tmp_path):
    opts = _args(tmp_path, "--device", "0", "--confirm")
    for key, value in [("--seconds", "0"), ("--seconds", "121"), ("--reply-output", "x.bin"),
                       ("--payload-output", "x.wav")]:
        args = opts.copy()
        args[args.index(key) + 1] = value
        assert listen.main(args) == 2
    for name in ("data.bin", "reply.wav"):
        path = tmp_path / name
        path.write_bytes(b"reserved")
        assert listen.main(opts) == 2
        assert path.read_bytes() == b"reserved"


def _file_args(root):
    args = _args(root, "--stdin")
    args[args.index("--payload-output")] = "--file-output"
    return args


def test_selective_file_repair_merges_only_matching_earlier_capture(tmp_path, monkeypatch, capsys):
    original = bytes(range(256)) * 8 + b"\0\0"
    tx = link.generate("sc256", seed=12, payload=original)
    pcm = audio.parse_wav(base64.b64decode(tx["wav_b64"]))[0][:, 0].copy()
    pcm[AUDIO_FS//2:AUDIO_FS//2 + 5*frames.codec("sc256").samples("sc256")] = 0
    earlier = tmp_path / "partial.wav"
    earlier.write_bytes(audio.wav_bytes(pcm))
    partial = link.analyze(earlier.read_bytes(), "sc256")
    retry = link.receipt(base64.b64decode(partial["reply_b64"]), "sc256", 8, 12, payload=original)
    assert retry["missing"] == [0]
    repair = audio.parse_wav(base64.b64decode(retry["retry_b64"]))[0]
    monkeypatch.setattr(listen, "_raw_input", lambda: io.BytesIO(repair.tobytes()))
    assert listen.main([*_file_args(tmp_path), "--earlier", str(earlier)]) == 0
    r = json.loads(capsys.readouterr().out)
    assert r["complete"] and r["prior_captures"] == 1 and not r["missing"]
    assert r["file_tag"] == tx["file_tag"] and r["file_bytes"] == len(original)
    assert not r["payload_output"] and Path(r["file_output"]).read_bytes() == original
    assert link.receipt(Path(r["reply_output"]).read_bytes(), "sc256", 8, 12, payload=original)["complete"]


@pytest.mark.parametrize("case", ["synthetic", "digest", "padding", "other_transfer"])
def test_file_mismatch_creates_neither_receipt_nor_data(tmp_path, monkeypatch, case):
    args = _file_args(tmp_path)
    blob, _ = binary.prepare("sc256", 8, 3, b"raw\0")
    if case == "synthetic":
        blob = frames.source("sc256", 1, 3)
    elif case == "digest":
        blob = blob[:12] + bytes(16) + blob[28:]
    elif case == "padding":
        blob = blob[:-1] + b"x"
    else:
        old = tmp_path / "earlier.wav"
        old.write_bytes(audio.wav_bytes(_render()[1]))
        args.extend(["--earlier", str(old)])
    pcm = audio.to_pcm(frames.render(blob, "sc256", [0], frames.WAV_GUARD))
    monkeypatch.setattr(listen, "_raw_input", lambda: io.BytesIO(pcm.tobytes()))
    assert listen.main(args) == 2
    assert not (tmp_path / "reply.wav").exists()
    assert not (tmp_path / "data.bin").exists()


def test_file_options_are_exclusive_and_limited_before_device_access(tmp_path):
    opts = _args(tmp_path, "--device", "0", "--confirm")
    assert listen.main([*opts, "--file-output", str(tmp_path / "file.bin")]) == 2
    assert listen.main(opts + ["--earlier", "missing.wav"] * 8) == 2
    assert not list(tmp_path.iterdir())
