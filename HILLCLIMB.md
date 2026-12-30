# L4 v2 hillclimb — session report (2026-12-30)

**Status: complete, NOT promoted.** The FP32-val winner failed the INT8 export gate, so
`models/hf_rwkv_l4_lite.hfrwkv` and `models/MANIFEST.json` are unchanged (original v2 base,
sha256 `d43f452c…`). All numbers below come from `data/hillclimb/ledger.jsonl` (67 rows:
52 screen runs + 15 full-budget runs), the per-candidate blobs in the Modal volume
`hf-ai-modem:/l4v2/candidates/`, and the evidence logs in `data/hillclimb/`.

---

## TL;DR

- 10-lane LLM-agent hillclimb over the L4 v2 training recipe on Modal A10 GPUs
  (5 agent rounds + pilot + calibration; ≈$18–19 of the $30 Starter credit;
  63,150 GPU-seconds of measured run time; 67 candidate containers).
- **FP32 held-out metric improves a lot**: fixed-eval baseline 1.6276 → **1.5684 bpb**
  (−0.0592 bpb, −3.64% rel; 4.92× → 5.10×) with
  `d_model=256, d_ff=832, n_layers=6, lr=3.9e-3, bs=48, seed=2027, qat_frac=0.18`
  (screen metric: 1.8795 → 1.7708).
- **But the exported pure-INT8 codec got worse, not better**: `bench_compression.py`
  grew on every case except the 76-byte chat example (prose 175→195 B, code 155→184 B,
  Winlink 114→137 B, QSO 113→129 B, JSON 152→180 B), and the integer-CDF bpb on val
  slices is worse on 5/5 slices (mean 1.727 → 2.026).
- Root cause (established experimentally): the **Q12 int16 activation clamp**
  (`_clamp_i16`, ±8.0, plus the squared-ReLU k² clamp) saturates with the high-LR weights.
  Dequantized-FP32 of the same blob is *better* than old on every slice, and removing
  the clamp (int64 simulation) flips the comparison in the new model's favour
  (slice off=100000: old 2.0639 vs new 2.4713 clamped → old 1.9696 vs new 1.9361 unclamped).
  QAT only fake-quantizes **weights**, never the activation clamp — the training metric
  never saw it.
- The only hillclimb candidate not hurt by the clamp: **`ff768 @ lr 1.2e-3`**
  (FP32 1.6062; int8 7-slice mean −0.045 vs old; bench mixed). Not promoted.

---

## 1. Starting point (baseline = L4 v2, `models.l4_embedded_0x01`)

| field | value |
|---|---|
| arch | HF-RWKV-INT8 (Token-Shifted RG-LRU + ReLU² ChannelMix + RMSNorm) |
| dims | d_model 256, d_ff 512, n_layers 6, vocab 4096 |
| params / blob | 4,997,376 · 5,106,248 B (4.87 MiB) |
| sha256 | `d43f452c9023e9ac5aefc8583fa7d49aeddff44e3dddeebb07a2c2e66566e8f2` |
| val_bpb_fp32 (published) | 1.6324 |
| tokenizer | `models/tokenizer_bpe4k.json` (sha `951fbbd4…`), 2.7153 bytes/token on val |
| recipe | 14,000 steps · bs 48 · seq 256 · AdamW(0.9/0.95, wd 0.02) · lr 1.2e-3 · warmup 400 · cosine to 4% floor · QAT (per-row symmetric fake-quant STE) on weights in the final 18% · seed 2027 |
| data | `data/train_balanced_v2_4096.npy` (244.8M tokens) / `data/val_balanced_v2_4096.npy` (4.70M tokens) |
| SPEC 0x01 envelope | 2M–6M params, <8 MB weights, ≤8 ms/token ARMv7 |

Param count estimate used by the search (validated vs measured): `4096·D + L·(2·D·F + 6·D²)`
(default → 4.98M est vs 4,997,376 actual, −0.3%).

### Metrics

- **fixed-eval val_bpb** — the hillclimb metric for every number in this doc:
  mean cross-entropy over 30 fixed batches (B=48, T=256) drawn from
  `val_balanced_v2_4096.npy` with `np.random.default_rng(4242)`, converted as
  `(CE_nats / ln2) / 2.7153`. Same batches for every candidate.
  (The published 1.6324 and our 1.6276 differ only because the original trainer drew eval
  batches from the same rng as training sampling.)
- **screen** — 2,500 steps × bs 48 × seq 256 = 30.72M tokens, ≈7.6 min on A10.
  Other batch sizes get `steps = round(30.72e6 / (bs·256))` to keep tokens equal.
- **full** — 14,000 steps × bs 48 = 172.03M tokens, ≈44 min on A10.
- **int8 bpb** — bits/byte from `HFRWKVInt8Model.next_cdf()` (the actual integer CDF the
  coder uses) over 512-token val slices: `scripts/int8_bpb_eval.py <blob> 512 <offset>`,
  ≈5 s per slice. **dequant-FP32 bpb** — same slices after dequantizing the INT8 weights
  to float: `scripts/int8_dequant_eval.py <blob> 512 <offset>`.
- compression `×` = 8 / bpb.

---

## 2. Harness (new, untracked scripts)

| file | role |
|---|---|
| `scripts/modal_hillclimb.py` | Modal app `hf-l4-hillclimb`: `run_candidate(cfg)` — trains from scratch, evaluates on the fixed batches, exports the pure-INT8 blob + result JSON to the volume. A10, `max_containers=10`, `timeout=5400`, `retries=1`. |
| `scripts/hillclimb_sweep.py` | Dispatcher + watchdog: spawns a cfg list, waits (120 s `[watchdog]` heartbeat, per-call deadline auto from token budget, cancel+respawn once on timeout/error, `data/hillclimb/errors.jsonl`), merges rows into `data/hillclimb/ledger.jsonl`. |
| `scripts/hillclimb_agents.py` | 10-lane LLM proposer (deepseek-v4.1-flash via OpenRouter, ~$0.0001/call): sees screen + full tables and the calibration memo, returns one cfg per lane inside bounds/≤5.97M params, skips configs already in the ledger. |
| `scripts/int8_bpb_eval.py` | Pure-INT8 CDF bpb over an N-token val slice (the gate metric). |
| `scripts/int8_dequant_eval.py` | Dequantize `.hfrwkv` → `HFRWKVTorch`, eval bpb (slice or fixed batches) — separates weight-quant error from integer-activation error. |

- Modal volume `hf-ai-modem` mounted at `/data`:
  `/l4v2/{tokenizer_bpe4k.json, train_4096.npy, val_4096.npy, zstd_hf_dict.bin}`;
  candidates at `/l4v2/candidates/<run_id>.{hfrwkv,json}`, `run_id = <tag>-<sha8(cfg)>`.
- cfg keys: `steps, batch_size, seq_len, d_model, d_ff, n_layers, lr, seed, qat_frac, tag`.
- bounds (agent prompt + sanitize): lr 2e-4–4e-3; qat_frac 0–0.35; d_model 128–384 (/32);
  d_ff 256–1024 (/64, ≥ d_model); n_layers 3–10; batch 16–64 (/8); seed 0–9999;
  params ≤5.97M (`estimate_params`).
- lanes: lr-hunter, arch-smith, qat-shrink, batch-optimizer, greedy-mutator,
  diversity-seeker, seed-lottery, small-is-fast, big-swing, wildcard.
- per-round proposals: `data/hillclimb/round_0*.json`; as-run lists:
  `pilot_v1.json`, `calib_v1.json`, `round_03_combined.json`, `round_04_combined.json`,
  `round_05_confirms.json`.
- cost: A10 = $0.99/hr; 63,150 GPU-s wall = 17.5 h ⇒ ≈$17.4 + container startup ⇒ ≈$18–19.

---

## 3. Results

### 3.1 Pilot (screen, 15 configs + base)

| cfg | val_bpb | notes |
|---|---|---|
| lr 2.4e-3 | 1.8101 | best screen of the pilot |
| lr 2.0e-3 | 1.8221 | |
| d320 / ff640 | 1.8253 | **out of spec** (7.47M params) |
| lr 1.6e-3 | 1.8450 | |
| ff768 | 1.8563 | 5.78M params ✓ |
| L8 | 1.8599 | **out of spec** (6.31M params) |
| bs32 (3,750 steps) | 1.8703 | equal tokens |
| seed101 | 1.8791 | noise probe |
| base = repro = qat10 = qat28 | 1.8795 | repro identical to 4 dp + identical blob sha |
| bs64 (1,875 steps) | 1.9127 | equal tokens |
| lr 8e-4 | 1.9477 | |
| d192 / ff384 | 1.9559 | 3.01M params; 89k tok/s |
| lr 6e-4 | 2.0087 | |

Readings: training is deterministic (repro == base exactly); seed noise ±0.0004 at this LR;
LR improves monotonically up to 2.4e-3 (ceiling of what was tried); **qat_frac 0.10/0.18/0.28
are identical on the FP32 metric** (best checkpoint is always the last step; the QAT tail
does not move FP32 val_bpb → QAT knobs are invisible to this metric); bs32 slightly better
than bs48 on screen, bs64 worse; bigger arch helps (ff768) but d320/L8 are outside
the 6M-param envelope.

### 3.2 Calibration — does the screen rank predict the full run? Yes, ρ = 0.883

9 configs, screen (2.5k) vs full (14k), same fixed eval:

| cfg | screen | full | rank s→f |
|---|---|---|---|
| lr 2.4e-3 | 1.8101 | **1.6021** | 1→1 |
| ff768 | 1.8563 | 1.6062 | 4→2 |
| lr 2.0e-3 | 1.8221 | 1.6063 | 2→3 |
| lr 1.6e-3 | 1.8450 | 1.6139 | 3→4 |
| base (lr 1.2e-3) | 1.8795 | 1.6276 | 6→5 |
| bs64 | 1.9127 | 1.6381 | 7→6 |
| bs32 | 1.8703 | 1.6416 | 5→7 |
| lr 6e-4 | 2.0087 | 1.6857 | 9→8 |
| d192 | 1.9559 | 1.7052 | 8→9 |

Spearman ρ = 0.8833 (n=9, t≈4.99, df=7, two-sided p≈0.0016). Disagreements: ff768 gained
a rank at full (capacity gains grow with budget); bs32/bs64 both lost to bs48 at full.
Screens are a usable proxy; confirm winners at full.

### 3.3 Agent rounds (screen bests; full lists in the round JSON files)

| round | best | cfg | note |
|---|---|---|---|
| R1 | 1.7838 `r1-wildcard` | lr 3.0e-3 + ff768 | 6/10 beat the 1.8101 prior best |
| R2 | 1.7779 `r2-lr-hunter` | lr 3.4e-3 + ff768 | 3.3e-3 → 1.7790; seed3141 → 1.7823 |
| R3 | 1.7750 `r3-greedy-mutator` | lr 3.9e-3 + ff768 | 3.6e-3 → 1.7763; seed1234@3.4 → 1.7753 |
| R4 | 1.7708 `r4-big-swing` | lr 3.9e-3 + ff832 (5.96M) | 3.8e-3 + ff832 → 1.7711; 4.0e-3 → 1.7745 |

Other round-4 screen results: r4-seed-lottery (3.9/ff768, seed 7777) 1.7729;
r4-arch-smith (3.4/ff832) 1.7746; r4-qat-shrink (3.9/ff768, qat 0.0) 1.7750
(= 3.9/ff768 exactly); m4-D288-ff448 1.7812; m4-L7-ff448 1.7870; r4-small 1.8069;
r4-diversity 1.8149. Round 4 added two hand-added probes (m4-*) to test depth/width shapes.

### 3.4 Full-budget ladder (all 15 full runs)

| cfg | lr | d_ff | val_bpb | × |
|---|---|---|---|---|
| ff832 | 3.9e-3 | 832 | **1.5684** | 5.10 |
| ff832 | 3.4e-3 | 832 | 1.5704 | 5.09 |
| ff768 | 3.9e-3 | 768 | 1.5726 | 5.09 |
| ff768 | 3.4e-3 | 768 | 1.5749 | 5.08 |
| ff768 | 3.0e-3 | 768 | 1.5773 | 5.07 |
| ff768 | 2.4e-3 | 768 | 1.5815 | 5.06 |
| default | 2.4e-3 | 512 | 1.6021 | 4.99 |
| ff768 | 1.2e-3 | 768 | 1.6062 | 4.98 |
| default | 2.0e-3 | 512 | 1.6063 | 4.98 |
| default | 1.6e-3 | 512 | 1.6139 | 4.96 |
| default (base) | 1.2e-3 | 512 | 1.6276 | 4.92 |
| bs64 | 1.2e-3 | 512 | 1.6381 | 4.88 |
| bs32 | 1.2e-3 | 512 | 1.6416 | 4.87 |
| default | 6e-4 | 512 | 1.6857 | 4.75 |
| d192 | 1.2e-3 | 384 | 1.7052 | 4.69 |

(all bs48/seed2027/qat0.18 except bs32=21000 steps, bs64=10500 steps, d192=D192/FF384.)

Best blob: `full-ff832-lr39-f9e6459e.hfrwkv` — 6,096,968 B, 5,980,416 params,
sha256 `1b9628aa9bb4f8ce2cecb6188857b7f71f67d2dfe97c16a7d3b13a6a10f4a844`.

Ladder summary: base 1.6276 → +lr2.4 1.6021 → +ff768 1.5815 → lr3.0 1.5773 →
lr3.4 1.5749 → lr3.9 1.5726 → ff832@3.4 1.5704 → ff832@3.9 **1.5684**.
Relative gain −0.0592 bpb / −3.64% (4.92× → 5.10×).

### 3.5 Negative results

- batch changes at full budget: bs32 1.6416, bs64 1.6381 both worse than bs48 1.6276.
- depth/shape: L7 D256/FF448 1.7870 (screen); D192 L7 FF768 1.8149 (bs40); D288 FF448
  1.7812; D224 FF512 1.807–1.814; D288 FF512 at lr 2.4 → 1.7919 screen / bs40 3.0 → 1.7898.
- qat_frac 0.0/0.10/0.18/0.22/0.28: no measurable effect on the FP32 metric (identical
  to 4 dp where compared).
- seed variation: ±0.0004 at lr 1.2e-3, ±0.002–0.003 at lr ≥3e-3 (seed1234 1.7753 vs
  seed2027 1.7779 at 3.4/ff768) — later-round gains are at the noise scale.
- lr 4.0e-3: 1.7745 (screen) — flat vs 3.9 (1.7750).

---

## 4. The INT8 gate failure (why this was not promoted)

### 4.1 What was done

Downloaded `full-ff832-lr39-f9e6459e.hfrwkv` from the volume (sha matches ledger), backed
up the old base (`data/hillclimb/hf_rwkv_l4_lite_old_v2_ff512.hfrwkv`), swapped it into
`models/hf_rwkv_l4_lite.hfrwkv`, ran `benchmarks/bench_compression.py` before/after
(`bench_before_promotion.txt`, `bench_after_promotion.txt`), then the int8 slice evals
below. Reverted the file after the gate failed (sha `d43f452c…` restored, MANIFEST untouched).

### 4.2 `bench_compression.py` — old vs round-5 winner

| case | old v2 | ff832@3.9 |
|---|---|---|
| 1-Sent HF Chat (76 B) | 42 B (1.81×) | 42 B (1.81×) |
| Winlink Email (429 B) | 114 B (3.76×) | **137 B** (3.13×) |
| English Prose (792 B) | 175 B (4.53×) | **195 B** (4.06×) |
| Python Code (587 B) | 155 B (3.79×) | **184 B** (3.19×) |
| JSON Telemetry (313 B) | 152 B (2.06×) | **180 B** (1.74×) |
| Random Binary (512 B) | 513 B (1.00×) | 513 B (1.00×) |
| 4-Turn Stateful QSO | 113 B (2.65×) | **129 B** (2.33×) |

(One more bench exists for `cal-ff768`: `bench_cal_ff768.txt` — mixed, see §4.6.)

### 4.3 int8 bpb on val slices — old vs the full confirms (5 slices × 512 tokens)

| offset | old (ff512 @1.2) | ff768@2.4 | ff768@3.0 | ff768@3.4 | ff832@3.9 |
|---|---|---|---|---|---|
| 0 | 1.2320 | 1.1155 | 1.2133 | 1.2219 | 1.2729 |
| 100,000 | 2.0639 | 2.1956 | 2.2542 | 2.3115 | 2.4713 |
| 500,000 | 2.4350 | 2.7540 | 2.8804 | 2.9030 | 2.9254 |
| 1,000,000 | 1.8170 | 1.8754 | 1.9489 | 2.0454 | 2.1754 |
| 2,000,000 | 1.0856 | 1.1177 | 1.1995 | 1.2162 | 1.2827 |
| **mean** | **1.7267** | 1.8116 | 1.8993 | 1.9396 | 2.0255 |

(slice 0 is the outlier where ff768@2.4 is much better; on the other four slices every
hillclimb config is worse than old, and worse with higher LR.)

### 4.4 Dequantized-FP32 on the same 5 slices — every candidate beats old

| offset | old | ff768@2.4 | ff768@3.4 | ff832@3.9 |
|---|---|---|---|---|
| 0 | 1.2150 | 1.0710 | 1.1024 | 1.0735 |
| 100,000 | 1.9546 | 1.9101 | 1.9125 | 1.9197 |
| 500,000 | 2.2952 | 2.2580 | 2.2418 | 2.2422 |
| 1,000,000 | 1.7128 | 1.6574 | 1.6786 | 1.6554 |
| 2,000,000 | 1.0347 | 0.9786 | 0.9748 | 0.9801 |
| **mean** | **1.6425** | 1.5750 | 1.5820 | 1.5742 |

⇒ the weights themselves are genuinely better; the loss appears only in the integer
activation path (the int8 − dequant gap grows from ~0.08 for old to ~0.45 for ff832@3.9).

### 4.5 The clamp experiment (root cause)

- Instrumented `_clamp_i16` saturation over the first 80 tokens: old 127 / 1,175,552
  clamped elements (0.011%); ff832@3.9 1,539 / 1,332,992 (0.115%) — 10× more.
- Monkeypatched `_clamp_i16` to do no clamping (int64 values kept) and reran slice
  off=100000: old 2.0639 → 1.9696; ff832@3.9 2.4713 → **1.9361** — the new model wins
  once the clamp is gone.
- Sources of clamping in the int8 path: `_clamp_i16` on residual adds (Q12 int16, ±8.0),
  `_rmsnorm_q12` output, `_embed_q12`, token-shift, **and the squared-ReLU k² term**:
  float `k = clamp(relu(x), max=4).pow(2)` can reach 16.0, but int8 stores `k_sq` in
  Q12 int16 → clamps at 7.999 (k > 2.83). High-LR weights push activations/ReLU into
  these limits.
- QAT (`_ste_quant_weight`) only fake-quantizes **weights** (per-row symmetric); it never
  simulates the activation clamp or Q12 activation rounding — so the training objective
  is blind to this failure mode.

### 4.6 The one candidate the clamp doesn't hurt

`cal-ff768-…` = d_ff 768 at the original lr 1.2e-3 (val_bpb 1.6062): int8 7-slice mean
1.5204 vs old 1.5657 (**−0.0453**; better on 6 of 7 offsets, one tie) — offsets 0, 100k,
500k, 1e6, 2e6, 3e6, 4e6. Bench mixed: HF chat 39 vs 42 B, prose 172 vs 175 B, QSO
stateful 109 vs 113 B (better); Winlink 116 vs 114, code 159 vs 155, JSON 155 vs 152
(slightly worse). Not promoted.

---

## 5. Current repo state (what changed / what did not)

- `models/hf_rwkv_l4_lite.hfrwkv` — **unchanged** (old v2 base; sha verified after revert).
- `models/MANIFEST.json` — **unchanged**.
- No commit. New untracked files: the 5 scripts in §2.
- `data/hillclimb/` (gitignored): `ledger.jsonl` (67 rows), round JSONs, 3 bench logs,
  local copies of 9 blobs (old base + 6 full-confirm blobs + cal-ff768/lr24/lr16).
- All candidate blobs remain in the Modal volume (`hf-ai-modem:/l4v2/candidates/`).

---

## 6. Open questions for reviewers

1. **Is the Q12 int16 activation clamp the entire int8 gap?** The no-clamp simulation
   (int64) flips the comparison at one slice; a decomposition across all slices/configs
   between (a) residual-clamp saturation, (b) the k² clamp, (c) Q12 activation rounding,
   (d) Q8 logit quantization is not done yet.
2. **Fix options, cheapest first:**
   a. *Clamp-aware QAT* — add the integer-path clamps (activation ±8.0 Q12, k² @ 8.0,
      maybe Q12 rounding) to `HFRWKVTorch`'s fake-quant forward, retrain the winning
      config at full budget (~44 min, ~$0.75), re-gate with `int8_bpb_eval.py`.
   b. *Widen the integer dynamic range* — Q11 activations (±16), int32 activations, or
      per-block scaling. Bigger change: normative integer path, C99 parity, LUTs (spec).
   c. Keep the current base, or promote `ff768 @ lr 1.2e-3` (marginal, bench mixed).
3. **Should the loop gate on int8 from the start?** `int8_bpb_eval.py` is ~5 s per
   512-token slice, and the trainer already writes each candidate's blob → screen metric
   should be int8 slice mean over ≥5 offsets (paired vs old on the same slices), FP32
   val_bpb secondary.
4. **Is the 5×512-slice estimator stable enough?** Slice-to-slice spread is large
   (content-dominated). Paired per-slice comparisons (candidate vs old on the same slice)
   are much tighter than raw slice means. A paired bootstrap over more offsets would be
   cleaner.
5. **QAT-frac blind spot** — QAT knobs are invisible to the FP32 metric; any future QAT
   search needs the int8 gate as its metric.
6. **Untested candidates** — `ff832 @ lr 1.2e-3` (clamp-safe regime), low-LR D288 combos,
   and clamp-aware QAT retrains.

---

## 7. Reproduce / verify

```bash
cd hf-ai-modem
# ledger quick look (67 rows: 52 screens, 15 fulls)
python - <<'EOF'
import json
rows=[json.loads(l) for l in open("data/hillclimb/ledger.jsonl") if l.strip()]
print(len(rows), sum(r["tokens"]==30720000 for r in rows), sum(r["tokens"]==172032000 for r in rows))
EOF

# int8 gate: a single slice (fast, ~5 s) — use several offsets for the real picture
./.venv/Scripts/python.exe scripts/int8_bpb_eval.py data/hillclimb/hf_rwkv_l4_lite_old_v2_ff512.hfrwkv 512 100000
./.venv/Scripts/python.exe scripts/int8_bpb_eval.py data/hillclimb/full-ff832-lr39-f9e6459e.hfrwkv 512 100000

# dequant-FP32 on the same slice
./.venv/Scripts/python.exe scripts/int8_dequant_eval.py data/hillclimb/full-ff832-lr39-f9e6459e.hfrwkv 512 100000

# bench gate (swap, run, restore)
cp models/hf_rwkv_l4_lite.hfrwkv /tmp/old.hfrwkv
cp data/hillclimb/full-ff832-lr39-f9e6459e.hfrwkv models/hf_rwkv_l4_lite.hfrwkv
./.venv/Scripts/python.exe benchmarks/bench_compression.py
cp /tmp/old.hfrwkv models/hf_rwkv_l4_lite.hfrwkv   # or data/hillclimb/hf_rwkv_l4_lite_old_v2_ff512.hfrwkv

# training (Modal): deploy app, run a sweep, generate next round
./.venv/Scripts/python.exe -m modal deploy scripts/modal_hillclimb.py
./.venv/Scripts/python.exe scripts/hillclimb_sweep.py --configs data/hillclimb/pilot_v1.json
./.venv/Scripts/python.exe scripts/hillclimb_agents.py --round 5
```

## 8. Artifact index

- `data/hillclimb/ledger.jsonl` — all 67 result rows (cfg, val_bpb, n_params, wall, tok/s,
  hfrwkv sha256/bytes, device …).
- `data/hillclimb/{pilot_v1,calib_v1,round_01..04,round_03_combined,round_04_combined,round_05_confirms}.json`
- `data/hillclimb/bench_before_promotion.txt`, `bench_after_promotion.txt`, `bench_cal_ff768.txt`
- local blobs: `hf_rwkv_l4_lite_old_v2_ff512.hfrwkv` (old base),
  `full-{lr24,lr30,lr34}-ff768-*.hfrwkv`, `full-ff768-lr39-*.hfrwkv`,
  `full-ff832-{lr34,lr39}-*.hfrwkv`, `cal-ff768-*.hfrwkv`, `cal-{lr16,lr24}-*.hfrwkv`
- Modal volume `hf-ai-modem:/l4v2/candidates/` — every candidate blob + JSON.
