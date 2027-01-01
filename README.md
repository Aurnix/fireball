# Fireball

**[2.7 kHz HF bench](docs/HF_BENCH.md)** measures uncompressed payload through a two-way PCM modem, including decoded receipts, switching, fades and retries. Run `python -m hf_ai_modem.hfbench trial --mode sc256 --channel skywave --snr 32` for a short simulation. The [results](docs/HF_RESULTS.md) distinguish scheduled throughput from paced file tests. Hardware measurements are still pending. Use the WAV tools or [receive-only listener](docs/HF_LISTEN.md) for an independent test. This experimental protocol leaves the normal Network and Direct modes unchanged.

**[Fireball Network](NETWORK.md)** adds persistent callsign mail, direct messages, public channels, attachments and destination receipts. Start with two local stations, then try [resumable HF](NETWORK_RESUME.md), [wideband IQ](docs/WIDEBAND.md), a [folder courier](NODE.md) or a [trusted IP mailbox](NETWORK_SERVER.md). The Network guide includes a complete offline exercise, Skywave setup notes and benchmark commands. No L4 weights or mail account are required.

**Experimental airtime branch** · [Fast controls, loss recovery and reproducible benchmarks](AIRTIME.md). Use `loopback --fast-control --no-l4 --json` to try the simulated link. Standard controls remain the default.

For a single short payload, [Direct packet](DIRECT_PACKET.md) combines the address and data in one transmission and requests one receipt. Try `python -m hf_ai_modem.cli loopback --packet --no-l4 --snr 20 --fixed-mcs 10 --payload-bytes 938 --json`. This experimental CLI mode runs in software loopback only.

Add `--variable-burst` to shorten the final Direct slot in 50 ms steps. [Variable bursts](VARIABLE_BURST.md) explains packet sizes, compatibility and timing. Try 190 bytes for a four-block example at MCS 10.

Add `--combined-burst` alongside `--packet --variable-burst` to send the request and data under one preamble. [Combined bursts](COMBINED_BURST.md) describes the 272 ms saving per attempt, verified receipts, full-slot fallback and fading results.

Use `--compact-receipt` with the combined format to halve the reply to 150 ms. [Compact receipts and turnaround](COMPACT_RECEIPT.md) explains the optional `--turnaround-ms` simulation setting, the one-second target, and how to reproduce the measurements. Direct packet loopback retains its 550 ms default.

**Fireball** is an open-source, AI-powered HF connected-mode ARQ digital protocol designed to operate inside a standard **2.4 kHz SSB passband** (with optional **2.7 kHz Wide-SSB** `< 2.8 kHz` FCC cap and **500 Hz / 1.2 kHz / 100 Hz** narrowband fallback), spanning **−26 dB** to **+27 dB** SNR in one unified modem.

First-class targets: **Xiegu X6100 / OpenX6X00** (standalone ARMv7 Cortex-A7 NEON) as well as PC, Raspberry Pi 5, and companion-offload stations.

> **FCC 47 CFR § 97.309(a)(4) Reproducibility:** Every normative on-air weight file, tokenizer, LUT, `zstd` dictionary, and domain task vector is publicly released and pinned by exact SHA-256 in [`models/MANIFEST.json`](models/MANIFEST.json). The normative L4 semantic codec uses **100% pure-integer fixed-point arithmetic** (`int8 × int8/int16 → int32` + LUT exp/softmax, zero floats), guaranteeing bit-identical CDFs across `x86_64`, `ARM64`, and `ARMv7`.

---

## Highlights (v0.2 Python Reference)

- **L4 — Deterministic Pure-Integer Semantic Codec (`src/hf_ai_modem/l4_codec/`):**
  - `5.00M`-parameter (`4.87 MiB` pure INT8) **HF-RWKV-INT8** (`d=256, d_ff=512, L=6`) trained on a 681 MB balanced public corpus (`FineWeb-Edu`, Enron emails, `OASST2`, `CommitPackFT` + `github-code-clean`, `ham/dsp/electronics/aviation/outdoors/unix.stackexchange`, live public NOAA NWS marine/METAR bulletins).
  - **64-bit integer range coder** + **Integer CopyCache** + **Pure-Integer LZP Match Model** + **Deterministic Online Fast Weights** (NNCP-style pure-integer test-time adaptation — zero extra bits on air, bit-exact TX↔RX) + **Pure-Integer Low-Rank Task Vectors (`.hftv`)** supporting weight-space blending and negation at zero extra inference FLOPs.
  - Lossless `0x00 RAW` fallback (1-byte overhead, zero expansion on incompressible/random binary) and `0x02/0x03 zstd` (+32 KB HF dictionary) fast fallback.
- **L3 — FEC, Interleaving & IR-HARQ (`src/hf_ai_modem/l3_link/`):**
  - Rate-compatible **5G-NR BG2 QC-LDPC** (200-iter anytime BP horizon), **CRC-16/32**, **OSD-2** short-block decoder, **5-subframe selective IR-HARQ** with cross-subframe time interleaving, and compact 2-byte `CSITelemetry` covering 14 monotonic MCS rungs (`MCS −2 .. +11`).
- **L2 — Dual-Regime Hybrid PHY (`src/hf_ai_modem/l2_phy/`):**
  - **Regime A (UW-SC-FDE, MCS `0..11`):** CP-Chu CAZAC Unique Word, `500 Hz` / `1.2 kHz` / `2.4 kHz` / `2.7 kHz` / `2.7 kHz-LOS` profiles, Gray `π/2-BPSK` through `256-QAM`, soft-clip PAPR limiter (`3.6–7.0 dB` PAPR vs. `11.7 dB` OFDM, `−147 dBc` OOB), FAP multipath sync, Cauchy QRN blanker, **Empirical-Bayes LMMSE UW channel smoother** with peak-guarded sparse tap gating & CSI-error-aware noise-whitened MMSE FDE, plus **Phase 4 INT8 1D-CNN QRN/QRM Exciser** (`24.8k` params) and **2D-CNN Turbo Equalizer** (`27.6k` params) trained on real Xiegu X6100 off-air 40m/80m captures.
  - **Regime B (Deep Floor, MCS `−2/−1`):** `100 Hz` constant-envelope `0 dB` PAPR continuous-phase 16/32-FSK with 2D Costas blind sync and 1–4 slot energy-domain stacking down to `−26 dB`.

---

## Measured Performance (`≤ 2.4 kHz` SSB BW, AWGN, v0.2)

Measured end-to-end across all 4 layers (`benchmarks/bench_snr_sweep_2400.py`, 19/19 points `5/5`, ~7% ARQ turnaround overhead included; full session-net incl. connect handshake ≈ `×0.78`):

| $\text{SNR}_{2500}$ | MCS | BW | Pass (Avg RV) | **Random Binary (`1.00×`)** | **Winlink (`3.04×`)** | **Python (`4.66×`)** | **Prose (`4.74×`)** | **JSON+TV (`10.25×`)** |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **−24 dB** | −2 *(32-FSK)* | 100 Hz | 5/5 (1.0×) | **3.8 bps** | 11.6 bps | 17.8 bps | 18.1 bps | 39.2 bps |
| **−20 dB** | −1 *(16-FSK)* | 100 Hz | 5/5 (1.0×) | **6.9 bps** | 21.1 bps | 32.4 bps | 32.9 bps | 71.2 bps |
| **−12 dB** | 0 *(BPSK)* | 500 Hz | 5/5 (1.8×) | **31.8 bps** | 96.6 bps | 148 bps | 151 bps | 326 bps |
| **−10 dB** | 0 *(BPSK)* | 500 Hz | 5/5 (1.2×) | **47.6 bps** | 145 bps | 222 bps | 226 bps | 489 bps |
| **−8 dB** | 0 *(BPSK)* | 500 Hz | 5/5 (1.0×) | **57.2 bps** | 174 bps | 267 bps | 271 bps | 587 bps |
| **−6 dB** | 1 *(BPSK)* | 1.2 kHz | 5/5 (1.2×) | **204 bps** | 620 bps | 951 bps | 967 bps | 2.09 kbps |
| **−5 dB** | 1 *(BPSK)* | 1.2 kHz | 5/5 (1.0×) | **245 bps** | 743 bps | 1.14 kbps | 1.16 kbps | 2.51 kbps |
| **−3 dB** | 2 *(BPSK)* | 2.4 kHz | 5/5 (1.0×) | **502 bps** | 1.53 kbps | 2.34 kbps | 2.38 kbps | 5.15 kbps |
| **0 dB** | 3 *(QPSK)* | 2.4 kHz | 5/5 (1.0×) | **1.11 kbps** | 3.38 kbps | 5.20 kbps | 5.28 kbps | 11.42 kbps |
| **+3 dB** | 4 *(QPSK)* | 2.4 kHz | 5/5 (1.0×) | **1.69 kbps** | 5.15 kbps | 7.91 kbps | 8.05 kbps | 17.39 kbps |
| **+5.5 dB** | 5 *(8-PSK)* | 2.4 kHz | 5/5 (1.0×) | **2.35 kbps** | 7.14 kbps | 10.97 kbps | 11.15 kbps | 24.10 kbps |
| **+8.5 dB** | 6 *(16-APSK)* | 2.4 kHz | 5/5 (1.0×) | **3.08 kbps** | 9.38 kbps | 14.40 kbps | 14.64 kbps | 31.64 kbps |
| **+12 dB** | 7 *(16-APSK)* | 2.4 kHz | 5/5 (1.0×) | **3.90 kbps** | 11.85 kbps | 18.20 kbps | 18.51 kbps | 39.99 kbps |
| **+15 dB** | 8 *(32-APSK)* | 2.4 kHz | 5/5 (1.0×) | **5.40 kbps** | 16.41 kbps | 25.20 kbps | 25.62 kbps | 55.36 kbps |
| **+18 dB** | 9 *(64-QAM)* | 2.4 kHz | 5/5 (1.0×) | **6.22 kbps** | 18.91 kbps | 29.03 kbps | 29.52 kbps | 63.80 kbps |
| **+20 dB** | 10 *(64-QAM)* | 2.4 kHz | 5/5 (1.0×) | **7.21 kbps** | 21.92 kbps | 33.65 kbps | 34.22 kbps | 73.94 kbps |

- **2.7 kHz Wide-SSB (`< 2.8 kHz` FCC cap):** MCS 10 reaches **9.25–9.80 kbps raw** (`~44–46 kbps` prose) at `+20.5 dB`, and MCS 11 (`256-QAM`, LOS / 6m FM) reaches **13.08 kbps raw** (`~62 kbps` prose / `~134 kbps` JSON) at `+27 dB`.
- **Real X6100 Off-Air Captures & HF Fading:** 80m night QRN (`+3 dB`, 20/20 subframes): `699 bps` raw (`~3.3 kbps` prose); 40m SSB QRM (`+7 dB`, 20/20): `1,040 bps` raw; ITU Watterson Poor 2 ms / 1 Hz (`+5 dB`, 5 s interleaved): `612 bps` raw.

---

## Quickstart

```bash
git clone https://github.com/Aurnix/fireball.git
cd fireball
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[audio,codec,dev]"

# Download SHA-256-verified INT8 weights (~7.3 MB) from GitHub Release v0.2.0
python scripts/download_models.py

# Run full 69-test determinism, PHY, LDPC/OSD, Neural RX, L4 & live ARQ daemon suite
python -m pytest -v

# List soundcards & run a two-station 48 kHz live-audio ARQ loopback session
fireball devices
fireball loopback --snr 10 --payload-bytes 1536 --burst 1

# Start live soundcard + Hamlib rigctld ARQ daemon (TCP TNC on 127.0.0.1:8300/8301)
fireball daemon --call K6PGV --in-dev "USB" --out-dev "USB" --rigctld 127.0.0.1:4532 --cwid

# Run live benchmarks
python benchmarks/bench_compression.py
python benchmarks/bench_task_vectors.py
python benchmarks/bench_snr_sweep_2400.py
python benchmarks/bench_live_session.py
```

---

## Repository Layout

- [`SPEC.md`](SPEC.md) — Protocol specification & architecture
- [`ROADMAP.md`](ROADMAP.md) — Prioritized next steps & agent handoff (items 1–5)
- [`models/MANIFEST.json`](models/MANIFEST.json) — SHA-256 pins & public release URLs for all normative artifacts
- `src/hf_ai_modem/` — Python reference implementation (`l1_sim/`, `l2_phy/`, `l3_link/`, `l4_codec/`, `arq/`, `io/`, `cli.py`, `modem.py`)
- `scripts/` — Training, NAS corpus builder, task-vector extraction, and model download scripts
- `benchmarks/` — Reproducible compression, task-vector, PHY, SNR sweep, and live whole-session benchmarks
- [`HILLCLIMB.md`](HILLCLIMB.md) — L4 hillclimb session report (2026-12-30): Modal harness, screen→full calibration, agent rounds, INT8 gate failure analysis
- `tests/` — 69 unit & end-to-end loopback / live-daemon tests

## Status & Next Milestones

- **Done:** Phases 1–4 complete in Python (L4 v2 INT8 RWKV + CopyCache + LZP + Fast Weights + Task Vectors, 14-rung zero-gap PHY, 5G-NR LDPC + OSD-2 + 5 s interleaving, Phase 4 INT8 CNN RX trained on real X6100 IQ) **plus live soundcard / OpenX6X00 `/run/ardop.sock` + Hamlib `rigctld` connected-mode ARQ daemon, TCP TNC server, and `fireball` CLI**.
- **Next:** See [`ROADMAP.md`](ROADMAP.md) — (1) Fast-ACK + live Deep Floor + lost-ACK hardening, (2) real PC ↔ X6100 hardware bench test & Pat/Winlink interop, (3) L4 v0.3 INT8 kernel unlock (`−0.135 bpb`), (4) Phase 5 C99 + ARMv7 NEON standalone X6100 port, (5) `0x04` L4-Full & `0x05` neural image codec.

## License

MIT — see [`LICENSE`](LICENSE).
