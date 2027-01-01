"""Use the same unlabelled samples in recorded and live impulse recovery."""
import base64

import numpy as np
import pytest

from hf_ai_modem.hfbench import audio, binary, frames, link, live, stream


def test_repair_through_pcm_and_streaming_reply():
    blob = np.random.default_rng(987).bytes(10571)
    mode = "ofdm256"
    data, _ = binary.prepare(mode, 8, 730, blob)
    burst = frames.render(data, mode, list(range(6)), guard=frames.WAV_GUARD)
    pcm = link._path(burst, "skywave", 32, 731, 0., impulses_per_s=2., return_pcm=True)
    raw = audio.wav_bytes(pcm)
    normal = link.analyze(raw, mode)
    fixed = link.analyze(raw, mode, impulse_repair=True, include_file=True)
    assert "impulse_repair" not in normal
    assert not normal["complete"] and fixed["complete"]
    assert fixed["impulse_repaired_frames"] == 6-normal["recovered_frames"]
    assert base64.b64decode(fixed["file_b64"]) == blob
    rx = frames.Receiver(mode, impulse_repair=True)
    listener = live.Listener(rx)
    for offset in range(0, len(pcm), 960):
        if listener.push(pcm[offset:offset+960]):
            break
    assert listener.done and rx.verified(listener.key)
    assert listener.window.count < len(pcm)
    assert rx.impulse_repaired_frames == fixed["impulse_repaired_frames"]
    assert frames.read_receipt(rx.reply(listener.key), mode, frames.tag(data), 6) == set(range(6))


def test_wrong_mode_rejected_and_clean_endurance_still_works():
    for mode in ("ofdm64", "sc64", "sc256"):
        with pytest.raises(ValueError, match="ofdm256"):
            link.trial(mode, frames=1, impulse_repair=True)
    result = stream.endurance("ofdm256", channel="awgn", snr_db=40,
                              kib=4, impulses_per_s=0, impulse_repair=True)
    assert result["complete"] and result["impulse_repair"]
    assert result["impulse_repaired_frames"] == sum(
        r["impulse_repaired_frames"] for r in result["legs"]
    ) == 0
