#!/usr/bin/env python3
"""10-lane LLM proposer for the hf-l4-hillclimb screen loop.

Each lane is a persona; all lanes see the same ledger (data/hillclimb/ledger.jsonl) and
must return exactly one candidate cfg as JSON, inside the search bounds. Writes
data/hillclimb/round_<N>.json ready for scripts/hillclimb_sweep.py.

Usage:
  ./.venv/Scripts/python.exe scripts/hillclimb_agents.py --round 1
  ./.venv/Scripts/python.exe scripts/hillclimb_agents.py --round 1 --model deepseek/deepseek-v4.1-flash-1214
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LEDGER = REPO / "data" / "hillclimb" / "ledger.jsonl"
OUT_DIR = REPO / "data" / "hillclimb"

TOKEN_BUDGET = 48 * 256 * 2500  # 30.72M tokens — the fixed screen budget
SEQ_LEN = 256

BOUNDS = {
    "lr": (2e-4, 4e-3),
    "qat_frac": (0.0, 0.35),
    "d_model": (128, 384),
    "d_ff": (256, 1024),
    "n_layers": (3, 10),
    "batch_size": (16, 64),
    "seed": (0, 9999),
}

# SPEC 0x01 Embedded LM-AC envelope: 2M–6M params, <8 MB INT8 weights, ≤8 ms/tok ARMv7.
PARAM_LIMIT = 5_970_000  # slight margin under the 6M spec cap
PARAM_FLOOR = 2_000_000


def estimate_params(d: int, ff: int, nl: int) -> int:
    """Exact-ish HF-RWKV param estimate: V*D + nl*(2*D*F + 6*D^2).
    Matches the trainer: default (256,512,6) -> 4,980,736 est vs 4,997,376 actual."""
    return 4096 * d + nl * (2 * d * ff + 6 * d * d)

LANES: list[tuple[str, str]] = [
    ("lr-hunter", "You only tune the learning-rate and seed knobs. Look at the ledger's lr effect and probe near its best region."),
    ("arch-smith", "You only vary architecture (d_model, d_ff, n_layers). Hold lr at the ledger's best-known value."),
    ("qat-shrink", "You vary qat_frac (and optionally small lr tweaks). Lower qat_frac = less time in fake-quant; find what the score actually prefers."),
    ("batch-optimizer", "You vary batch_size at the same token budget (steps are derived automatically) and tune lr for that batch size (linear/sqrt scaling)."),
    ("greedy-mutator", "Take the single best config on the ledger and mutate exactly ONE knob by a small step (10-30%)."),
    ("diversity-seeker", "Propose a config clearly different from everything on the ledger (far from the leaders) while staying in bounds."),
    ("seed-lottery", "Keep the best-known config and change only the seed. You are probing run-to-run noise."),
    ("small-is-fast", "You bet on leaner models (fewer params; faster tokens/s) — try one lean config."),
    ("big-swing", "You bet on a bigger model within bounds."),
    ("wildcard", "Free choice within bounds; reason from what the ledger says has NOT been tried."),
]

SYSTEM = (
    "You are one of ten optimization agents hillclimbing a tiny language-model codec for HF radio "
    "(HF-RWKV; default d_model=256, d_ff=512, n_layers=6, ~5.0M params, vocab 4096).\n"
    "Each experiment trains a fresh model from scratch for a fixed token budget of 30.72M tokens "
    "(steps = 30,720,000 / (batch_size * 256)) on the same balanced corpus, then scores val_bpb "
    "(bits/byte on a fixed held-out slice) — LOWER IS BETTER. This is a SCREEN run; the winner is "
    "later confirmed at the full 172M-token budget (14,000 steps at batch 48).\n"
    "Bounds: lr 0.0002..0.004; qat_frac 0.0..0.35; d_model 128..384 (multiple of 32); "
    "d_ff 256..1024 (multiple of 64, >= d_model); n_layers 3..10; batch_size 16..64 (multiple of 8); "
    "seed 0..9999.\n"
    "HARD SIZE LIMIT (SPEC 0x01 embedded LM-AC envelope 2M-6M params): "
    "params = 4096*d_model + n_layers*(2*d_model*d_ff + 6*d_model^2) must be <= 6,000,000. "
    "The default 256/512/6 is 5.0M; d_model=320 (7.5M) and n_layers=8 (6.3M) are OVER budget and not eligible. "
    "Pilot findings: screen val_bpb improved monotonically with lr up to 2.4e-3; qat_frac 0.10-0.28 had no effect; "
    "qat slicing is invisible to the screen metric (best checkpoint lands at the last step); smaller batch (32, more steps at equal tokens) "
    "slightly better than 48, batch 64 worse; seed noise is tiny (seed101 = 1.8791 vs 1.8795).\n"
    "Return ONLY a JSON object with keys lr, qat_frac, d_model, d_ff, n_layers, batch_size, seed, "
    "and a one-sentence \"why\". No markdown fences."
)


def _api_key() -> str:
    k = os.environ.get("OPENROUTER_API_KEY")
    if k:
        return k
    env = Path(os.environ.get("LOCALAPPDATA", "")) / "hermes" / ".env"
    for line in env.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("OPENROUTER_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("OPENROUTER_API_KEY not found")


def load_ledger() -> list[dict]:
    rows = []
    if LEDGER.exists():
        for line in LEDGER.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
    rows.sort(key=lambda r: r.get("val_bpb", 99))
    return rows


def ledger_table(rows: list[dict]) -> str:
    hdr = f"{'run_id':<20} {'steps':>5} {'lr':>8} {'D':>4} {'FF':>4} {'L':>2} {'bs':>3} {'qat':>5} {'seed':>5} {'val_bpb':>8}"
    lines = [hdr]
    for r in rows[:40]:
        c = r.get("cfg", {})
        lines.append(
            f"{r['run_id']:<20} {c.get('steps', 0):>5} {c.get('lr', 0):>8.2e} {c.get('d_model', 0):>4} "
            f"{c.get('d_ff', 0):>4} {c.get('n_layers', 0):>2} {c.get('batch_size', 0):>3} "
            f"{c.get('qat_frac', 0):>5.2f} {c.get('seed', 0):>5} {r.get('val_bpb', 9):>8.4f}"
        )
    return "\n".join(lines)


def call_model(model: str, key: str, prompt: str) -> str:
    for attempt in range(3):
        req = urllib.request.Request(
            "https://openrouter.ai/api/v1/chat/completions",
            data=json.dumps(
                {
                    "model": model,
                    "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                    "temperature": 0.8,
                    "max_tokens": 4000,
                    "reasoning": {"effort": "low"},
                }
            ).encode(),
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=180) as r:
            out = json.loads(r.read())
        msg = out["choices"][0]["message"]
        content = msg.get("content") or msg.get("reasoning") or ""
        if isinstance(content, str) and content.strip():
            return content
        time.sleep(2)
    raise RuntimeError("empty completion after 3 tries")


def _parse_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError(f"no JSON object in response: {text[:200]!r}")
    return json.loads(m.group(0))


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def sanitize(raw: dict, tag: str) -> dict:
    lr = _clamp(float(raw.get("lr", 1.2e-3)), *BOUNDS["lr"])
    qat = _clamp(float(raw.get("qat_frac", 0.18)), *BOUNDS["qat_frac"])
    dm = int(round(_clamp(float(raw.get("d_model", 256)), *BOUNDS["d_model"]) / 32) * 32)
    dff = int(round(_clamp(float(raw.get("d_ff", 512)), *BOUNDS["d_ff"]) / 64) * 64)
    dff = max(dff, dm)
    nl = int(round(_clamp(float(raw.get("n_layers", 6)), *BOUNDS["n_layers"])))
    # Keep the proposal inside the 0x01 embedded envelope (≤6M params):
    # shrink d_ff first, then layers, then width.
    while estimate_params(dm, dff, nl) > PARAM_LIMIT and dff - 64 >= max(256, dm):
        dff -= 64
    while estimate_params(dm, dff, nl) > PARAM_LIMIT and nl > 3:
        nl -= 1
    while estimate_params(dm, dff, nl) > PARAM_LIMIT and dm > 192:
        dm -= 32
        dff = max(dff, dm)
    bs = int(round(_clamp(float(raw.get("batch_size", 48)), *BOUNDS["batch_size"]) / 8) * 8)
    seed = int(round(_clamp(float(raw.get("seed", 2027)), *BOUNDS["seed"])))
    steps = max(200, round(TOKEN_BUDGET / (bs * SEQ_LEN)))
    return {
        "steps": steps,
        "batch_size": bs,
        "seq_len": SEQ_LEN,
        "d_model": dm,
        "d_ff": dff,
        "n_layers": nl,
        "lr": lr,
        "seed": seed,
        "qat_frac": qat,
        "tag": tag,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--model", default="deepseek/deepseek-v4.1-flash-1214")
    ap.add_argument("--lanes", type=int, default=10)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    key = _api_key()
    rows = load_ledger()
    scr = [r for r in rows if r.get("tokens") == TOKEN_BUDGET]
    full = [r for r in rows if r.get("tokens", 0) > TOKEN_BUDGET]
    table = ledger_table(scr)
    full_table = ledger_table(full)
    out_path = OUT_DIR / f"round_{args.round:02d}.json"

    def one(lane: tuple[str, str]):
        name, instruction = lane
        prompt = (
            f"SCREEN results (2,500 steps / 30.72M tokens — this is the instrument you are scored on), best first:\n{table}\n\n"
            f"FULL-BUDGET confirmations (14,000 steps / 172M tokens, ground truth where known), best first:\n{full_table}\n\n"
            "Calibration (12/30, all 9 screen->full pairs): screen rank vs full rank Spearman rho = 0.88 — usable predictor, not perfect. "
            "Where they disagreed: ff768 ranked 4th on screen but 2nd at full; bs32 fell 5th->7th; at full, bs48 base (1.6276) beat both "
            "bs32 (1.6416) and bs64 (1.6381). LR gains held: lr 2.4e-3 is the best known full config (1.6021) and the screen lr curve was "
            "still improving at the top of the sweep (2.4e-3 was the highest tested; bounds allow up to 4e-3).\n\n"
            f"Your lane: {name}\n{instruction}\n\n"
            f"Propose your next experiment as the JSON object now."
        )
        raw = None
        last_err = None
        for _ in range(3):
            try:
                raw = _parse_json(call_model(args.model, key, prompt))
                break
            except Exception as e:  # noqa: BLE001
                last_err = e
                time.sleep(2)
        if raw is None:
            print(f"[agents] WARN lane {name} failed: {last_err}", flush=True)
            return {"lane": name, "cfg": None, "why": f"ERROR {last_err}", "raw": {}}
        cfg = sanitize(raw, f"r{args.round}-{name}")
        return {"lane": name, "cfg": cfg, "why": str(raw.get("why", ""))[:300], "raw": raw}

    with ThreadPoolExecutor(max_workers=min(10, args.lanes)) as ex:
        results = list(ex.map(one, LANES[: args.lanes]))

    proposals = []
    for r in results:
        c = r["cfg"]
        if c is None:
            print(f"{r['lane']:<22} SKIPPED: {r['why']}")
            continue
        proposals.append(c)
        print(
            f"{c['tag']:<22} steps={c['steps']:<5} lr={c['lr']:.2e} D={c['d_model']:<3} FF={c['d_ff']:<4} "
            f"L={c['n_layers']:<2} bs={c['batch_size']:<2} qat={c['qat_frac']:.2f} seed={c['seed']:<4} | {r['why']}"
        )

    if args.dry_run:
        return
    out_path.write_text(json.dumps(proposals, indent=1), encoding="utf-8")
    print(f"\n[agents] wrote {out_path} ({len(proposals)} candidates)")
    print(f"next: ./.venv/Scripts/python.exe scripts/hillclimb_sweep.py --configs {out_path.as_posix()}")


if __name__ == "__main__":
    main()
