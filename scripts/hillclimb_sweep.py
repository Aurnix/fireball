#!/usr/bin/env python3
"""Fan-out dispatcher + watchdog for hf-l4-hillclimb screens (Modal deployed app).

Reads a candidate list (JSON array of cfg dicts), spawns `run_candidate` on the deployed
`hf-l4-hillclimb` app (all at once; Modal queues past the 10-container GPU concurrency cap),
waits for every candidate, merges the result rows into data/hillclimb/ledger.jsonl and
prints a comparison table.

Watchdog behaviour (added 12/30):
  - per-call deadline: `--call-timeout` seconds (0 = auto from token budget: screens 1500 s,
    60M-token-class 2400 s, full 172M-token runs 5400 s). On timeout the FunctionCall is
    cancelled with terminate_containers=True.
  - retries: `--retries N` respawn attempts for any failed/timed-out candidate (default 1).
  - heartbeat thread prints `[watchdog]` progress every `--heartbeat` seconds (default 120).
  - failures never crash the sweep: they are printed, appended to data/hillclimb/errors.jsonl,
    and reported as ERROR rows in the final table.

Usage (from repo root):
  ./.venv/Scripts/python.exe scripts/hillclimb_sweep.py --configs data/hillclimb/pilot_v1.json
  ./.venv/Scripts/python.exe scripts/hillclimb_sweep.py --configs cfg.json --no-wait
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path

import modal

APP_NAME = "hf-l4-hillclimb"
FUNC_NAME = "run_candidate"
REPO = Path(__file__).resolve().parents[1]
LEDGER = REPO / "data" / "hillclimb" / "ledger.jsonl"
ERRORL = REPO / "data" / "hillclimb" / "errors.jsonl"


def load_ledger() -> dict[str, dict]:
    rows: dict[str, dict] = {}
    if LEDGER.exists():
        for line in LEDGER.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
                rows[r["run_id"]] = r
            except Exception:
                continue
    return rows


def save_ledger(rows: dict[str, dict]) -> None:
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(rows.values(), key=lambda r: (r.get("created_at", ""), r.get("run_id", "")))
    LEDGER.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in ordered), encoding="utf-8")


def _auto_timeout(cfg: dict) -> float:
    tokens = int(cfg.get("steps", 2500)) * int(cfg.get("batch_size", 48)) * int(cfg.get("seq_len", 256))
    if tokens <= 40_000_000:
        return 1500.0
    if tokens <= 60_000_000:
        return 2400.0
    return 5400.0


def print_table(rows: list[dict]) -> None:
    hdr = f"{'run_id':<22} {'steps':>5} {'lr':>8} {'D':>4} {'FF':>4} {'L':>2} {'bs':>3} {'qat':>5} {'val_bpb':>8} {'x':>5} {'wall':>7} {'tok/s':>7} {'status'}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        if "error" in r:
            print(f"{r.get('run_id','?'):<22} ERROR: {r['error'][:120]}")
            continue
        c = r["cfg"]
        print(
            f"{r['run_id']:<22} {c['steps']:>5} {c['lr']:>8.1e} {c['d_model']:>4} {c['d_ff']:>4} {c['n_layers']:>2} "
            f"{c['batch_size']:>3} {c['qat_frac']:>5.2f} {r['val_bpb']:>8.4f} {8.0/r['val_bpb']:>5.2f} "
            f"{r['wall_secs']:>6.0f}s {r['tok_per_s']/1e3:>6.1f}k ok"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", required=True, help="JSON array of cfg dicts")
    ap.add_argument("--no-wait", action="store_true", help="spawn only, do not wait for results")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--call-timeout", type=float, default=0.0,
                    help="per-call watchdog deadline in seconds (0 = auto from token budget)")
    ap.add_argument("--retries", type=int, default=1, help="respawn attempts on failure/timeout")
    ap.add_argument("--heartbeat", type=float, default=120.0, help="seconds between [watchdog] progress lines")
    args = ap.parse_args()

    cfgs = json.loads(Path(args.configs).read_text(encoding="utf-8"))
    if isinstance(cfgs, dict):
        cfgs = [cfgs]
    print(f"[dispatch] {len(cfgs)} candidate(s) from {args.configs}", flush=True)
    if args.dry_run:
        for c in cfgs:
            print(json.dumps(c))
        return

    fn = modal.Function.from_name(APP_NAME, FUNC_NAME)
    t0 = time.time()
    handles = []
    for cfg in cfgs:
        h = fn.spawn(cfg)
        handles.append((cfg, h))
    print(f"[dispatch] spawned {len(handles)} call(s) in {time.time()-t0:.1f}s; waiting...", flush=True)
    if args.no_wait:
        for cfg, h in handles:
            print(h.object_id)
        return

    results: list[dict] = []
    stop = threading.Event()

    def _heartbeat() -> None:
        while not stop.wait(max(5.0, args.heartbeat)):
            print(
                f"[watchdog] elapsed={time.time()-t0:.0f}s done={len(results)}/{len(handles)} "
                f"pending={len(handles)-len(results)}",
                flush=True,
            )

    hb = threading.Thread(target=_heartbeat, daemon=True)
    hb.start()

    for i, (cfg, h) in enumerate(handles, 1):
        tag = cfg.get("tag") or "?"
        attempts = 0
        while True:
            timeout = args.call_timeout if args.call_timeout > 0 else _auto_timeout(cfg)
            try:
                row = h.get(timeout=timeout)
                results.append(row)
                print(
                    f"[{i}/{len(handles)}] {row['run_id']}: val_bpb={row['val_bpb']:.4f} "
                    f"({8.0/row['val_bpb']:.2f}x) wall={row['wall_secs']:.0f}s tok/s={row['tok_per_s']/1e3:.1f}k",
                    flush=True,
                )
                break
            except Exception as e:  # noqa: BLE001
                kind = "TIMEOUT" if isinstance(e, TimeoutError) or "Timeout" in type(e).__name__ else "ERROR"
                print(f"[{i}/{len(handles)}] {kind} {tag}: {type(e).__name__}: {e} (attempt {attempts + 1})", flush=True)
                try:
                    h.cancel(terminate_containers=True)
                except Exception:  # noqa: BLE001
                    pass
                if attempts >= args.retries:
                    results.append({"run_id": f"{tag}-ERROR", "cfg": cfg, "error": f"{type(e).__name__}: {e}"})
                    break
                attempts += 1
                print(f"[{i}/{len(handles)}] retry {attempts}/{args.retries} for {tag}", flush=True)
                h = fn.spawn(cfg)

    stop.set()

    ok = [r for r in results if "error" not in r]
    errs = [r for r in results if "error" in r]
    if ok:
        rows = load_ledger()
        for r in ok:
            rows[r["run_id"]] = r
        save_ledger(rows)
        print(f"[dispatch] ledger updated: {LEDGER} ({len(rows)} rows)", flush=True)
    if errs:
        ERRORL.parent.mkdir(parents=True, exist_ok=True)
        with ERRORL.open("a", encoding="utf-8") as f:
            for r in errs:
                f.write(json.dumps(r, sort_keys=True) + "\n")
        print(f"[dispatch] {len(errs)} error row(s) appended: {ERRORL}", flush=True)
    print()
    print_table(results)
    print(f"\n[dispatch] total wall {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
