"""OFDM acquisition and FEC regression checks at the sample boundary."""
import numpy as np
import pytest

from hf_ai_modem.hfbench import FS, fec, frames as wire, link, ofdm


@pytest.mark.parametrize("mode", (*ofdm.MODES, "ack"))
def test_code_checks_crc_and_does_not_need_fade_or_noise_inputs(mode):
    code = ofdm._code(mode)
    rng = np.random.default_rng(137)
    payload = rng.bytes(code.capacity)
    tx = code.encode(payload)
    original = np.zeros(len(tx)+1, np.uint8)
    original[code.order] = tx ^ code.mask
    assert not np.bitwise_xor.reduce(original[code.checks], axis=1).any()
    # Keep parity consistent nowhere in the decoder except via its graph.
    soft = (1.-2*tx)*8
    soft[rng.choice(len(tx), len(tx)//128, replace=False)] *= -.2
    assert code.decode(soft) == payload
    assert code.decode(np.zeros_like(soft)) is None
    with pytest.raises(ValueError):
        code.encode(payload+b"!")
    for bad in (soft[:-1], soft[:, None], np.full_like(soft, np.nan)):
        with pytest.raises(ValueError):
            code.decode(bad)


@pytest.mark.parametrize("bad", (7, 12))
def test_rejects_invalid_code_geometry(bad):
    with pytest.raises(ValueError):
        fec.build(bad)


@pytest.mark.parametrize("mode", (*ofdm.MODES, "ack"))
@pytest.mark.parametrize("hz", (-74, -40, -25, 0, 25, 52, 73))
def test_blind_acquisition_across_repetition_aliases(mode, hz):
    rng = np.random.default_rng(409)
    payload = rng.bytes(ofdm.capacity(mode))
    symbols = ofdm.encode(payload, mode)
    assert len(symbols) == ofdm.samples(mode)
    # Unknown leading silence, scale, carrier phase and offset.
    offset = int(rng.integers(510, 3210))
    tx = ofdm.shape(np.pad(symbols, (offset, 510)))
    y = .013*tx*np.exp(2j*np.pi*hz*np.arange(len(tx))/FS + 1.73j)
    frame, = ofdm.scan(y, mode)
    assert frame["payload"] == payload
    assert frame["start"] == offset
    assert abs(frame["cfo_hz"] - hz) < .12
    assert frame["evm_pct"] < 3


@pytest.mark.parametrize("mode", ofdm.MODES)
def test_wrong_mode_silence_or_bad_training_cannot_deliver(mode):
    rng = np.random.default_rng(777)
    payload = rng.bytes(ofdm.capacity(mode))
    x = ofdm.encode(payload, mode)
    other = next(m for m in ofdm.MODES if m != mode)
    assert not any(d["payload"] for d in ofdm.scan(x, other))
    assert not ofdm.scan(x[:-200], mode)
    assert not ofdm.scan(np.zeros_like(x), mode)
    assert not ofdm.scan(np.empty(0), mode)
    x[len(x)//4:] = 0
    bad, = ofdm.scan(x, mode)
    assert bad["payload"] is None and bad["evm_pct"] is None
    for invalid in (np.zeros((40, 2)), np.array([np.inf]), np.array([np.nan])):
        with pytest.raises(ValueError):
            ofdm.scan(invalid, mode)


def test_masked_burst_frame_order_and_blind_reply_timing():
    mode = "ofdm256"
    data = wire.source(mode, 7, 5)
    leg = wire.render(data, mode, [4, 0, 3])
    # Damage the first and last frames. Only slot 1 is left to time the return.
    size = ofdm.samples(mode)
    leg[:wire.GUARD+size] = 0
    leg[wire.GUARD+2*size:] = 0
    rx = wire.Receiver(mode)
    key = rx.ingest(leg)
    assert key == (wire.tag(data), 7)
    assert list(rx.groups[key]) == [0]
    assert rx.reply_after_sample == len(leg)
    ack = rx.reply(key)
    assert wire.read_receipt(ack, mode, key[0], 7) == {0}
    assert not wire.read_receipt(ack, mode, key[0], 5)
    assert not wire.read_receipt(ack, "sc256", key[0], 7)


def test_refinement_is_crc_gated_and_recovers_moderate_fades(monkeypatch):
    mode = "ofdm256"
    seed = 2500
    data = wire.source(mode, 12, seed)
    leg = wire.render(data, mode, list(range(12)))
    rx = link._path(leg, "moderate", 32, seed, 22.)
    code = ofdm._code(mode)
    calls = []
    original = ofdm._refine

    def refine(*args):
        calls.append(True)
        return original(*args)

    monkeypatch.setattr(ofdm, "_refine", refine)
    frames = ofdm.scan(rx, mode)
    assert calls and len(frames) >= 10
    assert sum(d["payload"] is not None for d in frames) >= 8
    for d in frames:
        if d["payload"] is None:
            continue
        tag, count, seq, slot, window, part = wire.unpack(d["payload"], mode)
        assert tag == wire.tag(data) and count == window == 12 and seq == slot
        assert part == data[seq*wire.size(mode):(seq+1)*wire.size(mode)]
        assert len(d["payload"]) == code.capacity
