# Fireball

**Fireball** is an open-source, AI-powered HF connected-mode ARQ digital protocol designed to operate inside a standard **2.4 kHz SSB passband** (with optional **2.7 kHz Wide-SSB** `< 2.8 kHz` FCC cap and **500 Hz / 1.2 kHz / 100 Hz** narrowband fallback), spanning **−26 dB** to **+27 dB** SNR in one unified modem.

First-class targets: **Xiegu X6100 / OpenX6X00** (standalone ARMv7 Cortex-A7 NEON) as well as PC, Raspberry Pi 5, and companion-offload stations.

> **FCC 47 CFR § 97.309(a)(4) Reproducibility:** Every normative on-air weight file, tokenizer, LUT, `zstd` dictionary, and domain task vector is publicly released and pinned by exact SHA-256 in [`models/MANIFEST.json`](models/MANIFEST.json). The normative L4 semantic codec uses **100% pure-integer fixed-point arithmetic** (`int8 × int8/int16 → int32` + LUT exp/softmax, zero floats), guaranteeing bit-identical CDFs across `x86_64`, `ARM64`, and `ARMv7`.

---

## Highlights (v0.2 Python Reference)

- **L4 — Deterministic Pure-Integer Semantic Codec (`src/hf_ai_modem/l4_codec/`):**
  - `5.00M`-parameter (`4.87 MiB` pure INT8) **HF-RWKV-INT8** (`d=256, d_ff=512, L=6`) trained on a 681 MB balanced public corpus (`FineWeb-Edu`, Enron emails, `OASST2`, `CommitPackFT` + `github-code-clean`, `ham/dsp/electronics/aviation/outdoors/unix.stackexchange`, live public NOAA NWS marine/METAR bulletins).
  - **64-bit integer range coder** + **Integer CopyCache** + **Deterministic Online Fast Weights** (NNCP-style pure-integer test-time adaptation — zero extra bits on air, bit-exact TX↔RX) + **Pure-Integer Low-Rank Task Vectors (`.hftv`)** supporting weight-space blending and negation at zero extra inference FLOPs.
  - Lossless `0x00 RAW` fallback (1-byte overhead, zero expansion on incompressible/random binary) and `0x02/0x03 zstd` (+32 KB HF dictionary) fast fallback.
- **L3 — FEC, Interleaving & IR-HARQ (`src/hf_ai_modem/l3_link/`):**
  - Rate-compatible **5G-NR BG2 QC-LDPC**, **CRC-16/32**, **OSD-2** short-block decoder, **5-subframe selective IR-HARQ** with cross-subframe time interleaving, and compact 2-byte `CSITelemetry` covering 14 monotonic MCS rungs (`MCS −2 .. +11`).
- **L2 — Dual-Regime Hybrid PHY (`src/hf_ai_modem/l2_phy/`):**
  - **Regime A (UW-SC-FDE, MCS `0..11`):** CP-Chu CAZAC Unique Word, `500 Hz` / `1.2 kHz` / `2.4 kHz` / `2.7 kHz` / `2.7 kHz-LOS` profiles, Gray `π/2-BPSK` through `256-QAM`, soft-clip PAPR limiter (`3.6–7.0 dB` PAPR vs. `11.7 dB` OFDM, `−147 dBc` OOB), FAP multipath sync, Cauchy QRN blanker, noise-whitened FDE, plus **Phase 4 INT8 1D-CNN QRN/QRM Exciser** (`24.8k` params) and **2D-CNN Turbo Equalizer** (`27.6k` params) trained on real Xiegu X6100 off-air 40m/80m captures.
  - **Regime B (Deep Floor, MCS `−2/−1`):** `100 Hz` constant-envelope `0 dB` PAPR continuous-phase 16/32-FSK with 2D Costas blind sync and 1–4 slot energy-domain stacking down to `−26 dB`.

---

## Measured Performance (`≤ 2.4 kHz` SSB BW, AWGN, v0.2)

Measured end-to-end across all 4 layers (`benchmarks/bench_snr_sweep_2400.py`, 5 trials/point, ~7% ARQ turnaround overhead included; full session-net incl. connect handshake ≈ `×0.78`):

| $\text{SNR}_{2500}$ | MCS | BW | Pass (Avg RV) | **Random Binary (`1.0×`)** | **Winlink (`3.0×`)** | **Python (`4.55×`)** | **Prose (`4.76×`)** | **JSON+TV (`9.28×`)** |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **−24 dB** | −2 *(32-FSK)* | 100 Hz | 5/5 (1.0×) | **3.8 bps** | 11 bps | 17 bps | 18 bps | 36 bps |
| **−20 dB** | −1 *(16-FSK)* | 100 Hz | 5/5 (1.0×) | **6.9 bps** | 21 bps | 32 bps | 33 bps | 64 bps |
| **−10 dB** | 0 *(BPSK)* | 500 Hz | 5/5 (1.4×) | **40.8 bps** | 121 bps | 186 bps | 195 bps | 379 bps |
| **−8 dB** | 0 *(BPSK)* | 500 Hz | 5/5 (1.0×) | **57.2 bps** | 170 bps | 260 bps | 273 bps | 531 bps |
| **−5 dB** | 1 *(BPSK)* | 1.2 kHz | 5/5 (1.0×) | **245 bps** | 727 bps | 1.11 kbps | 1.17 kbps | 2.27 kbps |
| **−3 dB** | 2 *(BPSK)* | 2.4 kHz | 5/5 (1.2×) | **419 bps** | 1.24 kbps | 1.90 kbps | 1.99 kbps | 3.88 kbps |
| **0 dB** | 3 *(QPSK)* | 2.4 kHz | 5/5 (1.0×) | **1.11 kbps** | 3.31 kbps | 5.07 kbps | 5.30 kbps | 10.34 kbps |
| **+3 dB** | 4 *(QPSK)* | 2.4 kHz | 5/5 (1.0×) | **1.69 kbps** | 5.04 kbps | 7.72 kbps | 8.08 kbps | 15.75 kbps |
| **+5.5 dB** | 5 *(8-PSK)* | 2.4 kHz | 5/5 (1.0×) | **2.35 kbps** | 6.98 kbps | 10.70 kbps | 11.20 kbps | 21.83 kbps |
| **+8.5 dB** | 6 *(16-APSK)* | 2.4 kHz | 5/5 (1.0×) | **3.08 kbps** | 9.17 kbps | 14.04 kbps | 14.70 kbps | 28.65 kbps |
| **+12 dB** | 7 *(16-APSK)* | 2.4 kHz | 5/5 (1.0×) | **3.90 kbps** | 11.59 kbps | 17.75 kbps | 18.58 kbps | 36.22 kbps |
| **+15 dB** | 8 *(32-APSK)* | 2.4 kHz | 5/5 (1.0×) | **5.40 kbps** | 16.04 kbps | 24.57 kbps | 25.72 kbps | 50.14 kbps |
| **+18 dB** | 9 *(64-QAM)* | 2.4 kHz | 5/5 (1.0×) | **6.22 kbps** | 18.49 kbps | 28.31 kbps | 29.64 kbps | 57.78 kbps |
| **+20 dB** | 10 *(64-QAM)* | 2.4 kHz | 5/5 (1.0×) | **7.21 kbps** | 21.43 kbps | 32.82 kbps | 34.35 kbps | 66.97 kbps |

- **2.7 kHz Wide-SSB (`< 2.8 kHz` FCC cap):** MCS 10 reaches **9.25–9.80 kbps raw** (`~44–47 kbps` prose) at `+20.5 dB`, and MCS 11 (`256-QAM`, LOS / 6m FM) reaches **13.08 kbps raw** (`~62 kbps` prose / `~121 kbps` JSON) at `+27 dB`.
- **Real X6100 Off-Air Captures & HF Fading:** 80m night QRN (`+3 dB`, 20/20 subframes): `699 bps` raw (`~3.3 kbps` prose); 40m SSB QRM (`+7 dB`, 20/20): `1,040 bps` raw; ITU Watterson Poor 2 ms / 1 Hz (`+5 dB`, 5 s interleaved): `612 bps` raw.

---

## Quickstart

```bash
git clone https://github.com/Aurnix/fireball.git
cd fireball
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[codec,dev]"

# Download SHA-256-verified INT8 weights (~7.3 MB) from GitHub Release v0.2.0
python scripts/download_models.py

# Run full 32-test determinism, PHY, LDPC/OSD, Neural RX & L4 suite
python -m pytest -v

# Run live benchmarks
python benchmarks/bench_compression.py
python benchmarks/bench_task_vectors.py
python benchmarks/bench_snr_sweep_2400.py
```

---

## Repository Layout

- [`SPEC.md`](SPEC.md) — Protocol specification & architecture
- [`models/MANIFEST.json`](models/MANIFEST.json) — SHA-256 pins & public release URLs for all normative artifacts
- `src/hf_ai_modem/` — Python reference implementation (`l1_sim/`, `l2_phy/`, `l3_link/`, `l4_codec/`, `io/`, `modem.py`)
- `scripts/` — Training, NAS corpus builder, task-vector extraction, and model download scripts
- `benchmarks/` — Reproducible compression, task-vector, PHY, and full SNR sweep benchmarks
- `tests/` — 32 unit & end-to-end loopback tests

## Status & Next Milestones

- **Done:** Phases 1–4 complete in Python (L4 v2 INT8 RWKV + Fast Weights + Task Vectors, 14-rung zero-gap PHY, 5G-NR LDPC + OSD-2 + 5 s interleaving, Phase 4 INT8 CNN RX trained on real X6100 IQ).
- **Next:** Live connected-mode ARQ soundcard/`rigctld` daemon & two-station over-the-air verification, followed by Phase 5 C99 + ARMv7 NEON port for standalone Xiegu X6100 deployment.

## License

MIT — see [`LICENSE`](LICENSE).
