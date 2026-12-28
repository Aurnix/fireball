# hf-ai-modem

Open-source, AI-powered HF connected-mode ARQ digital protocol operating inside a standard **2.4 kHz SSB passband (300–2700 Hz)**, spanning **−27 dB (100 Hz Narrowband Deep Floor)** to **+20 dB (2400 Hz UW-SC-FDE)**, designed for both **Xiegu X6100 (OpenX6X00)** standalone operation and PC/Pi 5/companion-offload setups.

See [`SPEC.md`](SPEC.md) for the complete v0.2 specification, unified MCS ladder (−2 through 6), 5 s / 15 s / 60 s throughput estimates, and phased implementation plan.

## Quickstart

```bash
python3 -m pytest -v
python3 benchmarks/bench_phy.py --table
```

## Architecture Summary

| Layer | Responsibility | Key Components |
|---|---|---|
| **L4** | Deterministic integer semantic codec | 64-bit integer range coder, `0x00` raw, `0x01` Embedded INT8 LM-AC (X6100), `0x02/0x03` zstd (+HF dict), `0x04` Full LM-AC (PC/companion) |
| **L3** | Link layer, FEC & HARQ | 5G NR BG2 LDPC, selective 5-subframe IR-HARQ + bitmap ACK, OSD-1/2, 2–4 slot Deep stacking |
| **L2** | Dual-regime hybrid PHY | **Regime A (−10..+20 dB):** UW-SC-FDE (8-sym Chu UW, RRC α=0.20, APSK) + INT8 1D/2D-CNN turbo RX<br>**Regime B (−12..−27 dB):** 100 Hz constant-envelope 16-FSK (0 dB PAPR, flat fading) |
| **L1** | Baseband I/O & channel sim | 9.6 kHz complex baseband, Watterson + SSB filter + CFO/SFO + QRN + X6100 `/run/ardop.sock` |

## Current Status

Scaffolded against **v0.2 spec** with working:
- Authoritative waveform & MCS geometry (`src/hf_ai_modem/constants.py`)
- Bit-exact 64-bit integer range coder & framing (`src/hf_ai_modem/l4_codec/`)
- Chu CAZAC Unique Word, RRC pulse shaper, APSK constellations, PAPR meter (`src/hf_ai_modem/l2_phy/sc_fde_tx.py`)
- 100 Hz continuous-phase 16-FSK Deep Floor modulator (`src/hf_ai_modem/l2_phy/deep_floor.py`)
- Cauchy heavy-tail QRN blanker + noise-whitened FDE scaffolding (`src/hf_ai_modem/l2_phy/classical_rx.py`)
- Watterson / SSB / QRN simulator scaffolding (`src/hf_ai_modem/l1_sim/`)
- Determinism & geometry test suites (`tests/`)
