"""Check long-campaign clock continuity and completed-file accounting."""
import csv
import importlib.util
import json
from pathlib import Path

import pytest

from hf_ai_modem.hfbench import link, stream


def _benchmark():
    file = Path(__file__).resolve().parents[1]/"benchmarks"/"hf_soak.py"
    spec = importlib.util.spec_from_file_location("hf_soak", file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_long_campaign_preserves_propagation_seed_and_clock(tmp_path, monkeypatch):
    expected = []
    real = link._path

    def observed(iq, profile, snr, seed, offset, *args, **options):
        expected.append((seed, offset, options.get("reverse", False)))
        return real(iq, profile, snr, seed, offset, *args, **options)

    monkeypatch.setattr(link, "_path", observed)
    module = _benchmark()
    folder = tmp_path/"campaign"
    module.main(["--output", str(folder), "--mode", "ofdm256", "--channel", "drift",
                 "--seed", "702", "--seconds", "6", "--kib", "1"])
    raw = json.loads((folder/"summary.json").read_text())
    rows = raw["rows"]
    assert len(rows) == 3 and raw["totals"]["complete"] == 3
    assert len(list(csv.DictReader((folder/"files.csv").read_text().splitlines()))) == 3
    assert len({row["tag"] for row in rows}) == 3
    assert len(expected) == 6 and all(seed == 702 for seed, _, _ in expected)
    for i, row in enumerate(rows):
        assert expected[2*i] == (702, row["start_s"], False)
        assert expected[2*i+1][2] and expected[2*i+1][1] > row["start_s"]
    assert rows[-1]["start_s"] < 6 <= raw["totals"]["seconds"]
    rows[1]["start_s"] = 0.
    with pytest.raises(ValueError, match="contiguous"):
        module.summary(rows)


def test_partial_hits_do_not_inflate_verified_file_rate():
    bench = _benchmark()
    a = stream.endurance(kib=1, channel="stable")
    b = dict(a, file=1, tag="b"*32, start_s=a["seconds"], confirmed_bytes=100,
             received_tag=None, complete=False, goodput_bps=800/a["seconds"])
    totals = bench.summary([dict(a, file=0), b])
    assert totals["goodput_bps"] == pytest.approx(8*1124/totals["seconds"])
    assert totals["intact_bps"] == pytest.approx(8*1024/totals["seconds"])
    assert totals["complete"] == 1
    with pytest.raises(ValueError, match="integrity"):
        bench.summary([dict(a, file=0, complete=False)])
    with pytest.raises(ValueError, match="Repeated"):
        bench.summary([dict(a, file=0), dict(a, file=1, start_s=a["seconds"])])


@pytest.mark.parametrize("bad", [-1, float("inf"), float("nan"), True])
def test_stream_rejects_invalid_start(bad):
    with pytest.raises(ValueError, match="starting time"):
        stream.endurance(kib=1, start_s=bad)
