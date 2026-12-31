"""Independent IQ receiver, FEC, channel impairments and throughput accounting."""

import numpy as np
import pytest

from hf_ai_modem.wideband import MODES, PROFILES, benchmark, coding, receive, transmit
from hf_ai_modem.wideband.modem import SYMBOL


@pytest.mark.parametrize("rate", ["1/2", "3/4", "5/6"])
def test_soft_decoding_corrects_errors_in_punctured_strips(rate):
    bits = np.random.default_rng(607).integers(0, 2, 65568, dtype=np.uint8)
    code = coding.encode(bits, rate)
    assert len(code) == coding.coded_size(len(bits), rate)
    soft = 1.0 - 2.0 * code
    soft[37::500] *= -1
    np.testing.assert_array_equal(coding.decode(soft, len(bits), rate), bits)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("size", [1, 61, 8192])
def test_receiver_needs_only_iq_and_sample_rate_profile(mode, size):
    payload = np.random.default_rng(21).bytes(size)
    tx = transmit(payload, "25k", mode)
    assert tx.dtype == np.complex64 and len(tx) % SYMBOL == 0
    assert np.count_nonzero(tx) > 0.9 * len(tx)
    # Introduce an unknown phase, a 2.5-subcarrier frequency offset,
    # a non-symbol-aligned arrival time and a delayed echo.
    samples = np.pad(np.convolve(tx, [0.2j, 0, 0, -0.065]), (573, 3))
    samples *= np.exp(-2j * np.pi * 312.5 * np.arange(len(samples)) / 32000)
    result = receive(samples, "25k")
    assert result.crc_ok and result.payload == payload
    assert result.mode == mode
    assert result.estimated_cfo_hz == pytest.approx(-312.5, abs=0.01)


def test_damaged_burst_never_returns_partial_or_unchecked_bytes():
    tx = transmit(bytes(range(256)) * 10, "1m", "16qam")
    assert receive(tx, "2m").error == "header"
    assert receive(tx[:-SYMBOL], "1m").error == "truncated"
    assert receive(np.zeros_like(tx), "1m").error == "sync"
    assert receive(np.full_like(tx, np.nan), "1m").error == "invalid_iq"
    corrupt = tx.copy()
    corrupt[3 * SYMBOL : 4 * SYMBOL] = 0
    assert receive(corrupt, "1m").error == "header"
    corrupt = tx.copy()
    corrupt[4 * SYMBOL :] = 0
    result = receive(corrupt, "1m")
    assert result.sync_ok and result.header_ok and result.error == "crc"
    assert not result.crc_ok and result.payload is None


@pytest.mark.parametrize("channel", ["awgn", "multipath"])
def test_verified_rates_include_all_samples(channel):
    payload = np.random.default_rng(42).bytes(8192)
    rows = benchmark(payload, channel=channel, cfo_hz=275)["rows"]
    assert len(rows) == 3 * len(PROFILES)
    for row in rows:
        assert row["verified"] and row["sync_ok"] and row["header_ok"] and row["crc_ok"]
        assert row["measured_snr_db"] == pytest.approx(row["snr_db"], abs=0.2)
        assert row["estimated_cfo_hz"] == pytest.approx(275, abs=row["occupied_hz"] / 10000)
        assert row["sample_rate_hz"] == row["occupied_hz"] * 1.28
        assert row["occupied_99_hz"] == pytest.approx(row["occupied_hz"], rel=0.06)
        assert row["samples"] == (row["payload_symbols"] + 4) * SYMBOL
        assert row["seconds"] == row["samples"] / row["sample_rate_hz"]
        assert row["net_bps"] == 8 * len(payload) / row["seconds"]
        assert row["bytes_per_second"] == row["net_bps"] / 8
        assert row["overhead_pct"] == pytest.approx(100 * (1 - row["net_bps"] / row["gross_bps"]))
    fastest = rows[-1]
    assert fastest["bytes_per_second"] > 1_000_000


def test_failed_decode_counts_zero_goodput_and_pn_whitens_repeated_bytes():
    rows = benchmark(bytes(4096), profiles=("2m",), snrs=(-20, 30), mode="64qam")["rows"]
    assert not rows[0]["verified"] and rows[0]["error"]
    assert rows[0]["seconds"] > 0
    assert rows[0]["net_bps"] == rows[0]["bytes_per_second"] == 0
    assert rows[1]["verified"] and rows[1]["papr_db"] < 14
