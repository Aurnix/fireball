"""Reproduce the +20 dB PHY reference, then measure complete passband sessions.

    python benchmarks/bench_reference.py

Each line is a JSON result. All tests use AWGN, 2.4 kHz, raw binary bytes
and simulated airtime. The reference alone uses the published neural RX
and 7% time allowance. Sessions use the default daemon RX, real control
frames in software, and an acknowledged disconnect. No hardware or L4.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hf_ai_modem.cli import build_parser, run_loopback
from hf_ai_modem.constants import SCFDE_PROFILES
from hf_ai_modem.l1_sim import add_awgn_snr2500
from hf_ai_modem.l2_phy.cnn_denoiser import QRNExciser1DCNN
from hf_ai_modem.l2_phy.cnn_equalizer import TurboEqualizer2DCNN
from hf_ai_modem.modem import make_ldpc_for_mcs, run_scfde_ir_harq_loopback


def reference() -> dict:
    """Repeat the final point in bench_snr_sweep_2400.py before L4 scaling."""
    snr, mcs, trials = 20.0, 10, 5
    profile = SCFDE_PROFILES["scfde_2400"]
    size = make_ldpc_for_mcs(mcs, profile=profile).k_bits // 8 - 6
    denoiser = QRNExciser1DCNN.load(ROOT / "models" / "hf_cnn_denoiser.hfcnn")
    equalizer = TurboEqualizer2DCNN.load(ROOT / "models" / "hf_cnn_equalizer.hfcnn")
    passed = 0
    versions = []
    for trial in range(trials):
        rng = np.random.default_rng(5000 + mcs * 100 + int((snr + 30) * 10) + trial)
        msg = rng.bytes(size)

        def channel(iq, rv, index=trial):
            noise = np.random.default_rng(99000 + index * 41 + rv * 11 + int((snr + 30) * 100))
            return add_awgn_snr2500(iq, snr, rng=noise)

        result = run_scfde_ir_harq_loopback(
            msg, mcs_id=mcs, channel_fn=channel, profile=profile, max_rvs=3,
            clip_papr_db=5.6, denoiser=denoiser, equalizer=equalizer, turbo_iters=0,
        )
        if result.ok and result.payload == msg:
            passed += 1
        versions.append(result.rv_used)
    duration = profile.subframe_duration_s * 1.07 * (sum(versions) / trials)
    return {
        "test": "phy", "snr_db": snr, "mcs": mcs, "pass": passed == trials,
        "passed": passed, "trials": trials, "rv_used": versions, "payload_bytes": size,
        "subframe_s": profile.subframe_duration_s, "assumed_s": duration,
        "raw_bps": (passed / trials) * size * 8 / duration,
    }


def main() -> int:
    phy = reference()
    print(json.dumps(phy, allow_nan=False), flush=True)
    failed = not phy["pass"]
    seed = 42
    for size, burst in [(938, 1), (24675, 5)]:
        message = np.random.default_rng(seed).bytes(size)
        args = build_parser().parse_args([
            "loopback", "--snr", "20", "--burst", str(burst), "--seed", str(seed),
            "--no-l4", "--fast-control",
        ])
        for fixed in (None, 10):
            args.fixed_mcs = fixed
            row = {"test": "session", "seed": seed, "fixed_mcs": fixed, "app_bytes": size, "burst": burst}
            try:
                row.update(run_loopback(args, message))
                if fixed is not None and set(row["mcs"]) != {fixed}:
                    raise RuntimeError("Session did not use the requested fixed MCS")
                row["data_bps"] = row["wire_bytes"] * 8 / row["data_s"]
            except (RuntimeError, ValueError, OSError, OverflowError) as exc:
                row.update({"pass": False, "error": str(exc)})
                failed = True
            print(json.dumps(row, allow_nan=False), flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
