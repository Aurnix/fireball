# Project Specification: Open-Source AI-Powered HF Digital Mode (v0.2)

## 1. Mission & Objectives

Build a 100% open-source, high-speed HF connected-mode ARQ digital protocol designed to operate inside a standard **2.4 kHz SSB voice passband (300–2700 Hz)**, spanning the entire HF dynamic range from **−27 dB (Super-FT8 weak-signal territory)** up to **+20 dB (high-speed data)** in one unified modem.

First-class target: **Xiegu X6100 / OpenX6X00** (Allwinner A33, 4× Cortex-A7 @ 1.008 GHz, 32-bit ARMv7 NEON, 512 MB DDR3, no GPU) alongside PC, Raspberry Pi 5, and phone/laptop companion-offload setups.

### Primary Goals
* **Outperform incumbents** (PACTOR-4, VARA HF, ARDOP, JS8Call) in low-PAPR RF resilience, non-Gaussian QRN/QRM survival, and effective semantic throughput — zero proprietary hardware, zero paywalled speed caps.
* **Regulatory Compliance (FCC 47 CFR § 97.309(a)(4), § 97.119, 2.8 kHz HF Data Cap):**
  * All source code, framing specifications, and model weights (pinned by SHA-256 hash) are publicly documented and cross-platform bit-exact via an integer reference implementation.
  * Station callsign ID is **always** transmitted outside L4 compression (plaintext robust header and/or automatic CW ID on session close).
  * Occupied bandwidth strictly $\le 2.4\text{ kHz}$ (compliant with the post-2024 FCC 2.8 kHz HF data rule).
* **Dual Deployment Targets (Capability-Negotiated at Link Setup):**
  * **Standalone X6100 (field / off-grid):** Full L1–L3 + **L4-Lite** (2M–6M param integer RWKV/GRU) running natively on idle Cores 2–3 in `< 35 MB` RSS via OpenX6X00's `/run/ardop.sock` + `rigctld`.
  * **PC / Pi 5 / Companion-Split:** X6100 runs L1–L3 natively as a smart TNC; laptop/phone/Pi 5 runs **L4-Full** (`SmolLM2-135M` / `RWKV-169M` integer-deterministic) over TCP/KISS for maximum 8–10× semantic compression.

---

## 2. System Architecture (4-Layer Hybrid Stack)

Use deterministic classical DSP where it is already near-optimal (sync, framing, LDPC/OSD, narrowband FSK) and neural networks strictly where classical HF DSP breaks down (source compression, correlated QRN/QRM excision, and severe multipath/turbo equalization).

```text
+-------------------------------------------------------------------+
| L4: Deterministic Integer Semantic Source Codec (Negotiated)      |
|   - 0x00: Raw uncompressed (zero-expansion binary guard)          |
|   - 0x01: Embedded LM-AC (2M–6M INT8/INT32 RWKV/GRU, X6100-native)|
|   - 0x02: zstd raw binary fallback                                |
|   - 0x03: zstd + pinned HF/Winlink/JSON shared dictionary         |
|   - 0x04: Full LM-AC (SmolLM2-135M/RWKV-169M INT8, PC/Companion)  |
|   - 0x05: Neural latent image codec (v0.3 / ~400–700 B photos)    |
|   * Stateful deterministic sliding QSO session context            |
+-------------------------------------------------------------------+
| L3: Link Layer, FEC & Selective IR-HARQ                           |
|   - 5G NR BG2 Quasi-Cyclic LDPC (rate-compatible 1/5 to 5/6)      |
|   - Multi-subframe bursts (1.5–5.0 s) + per-subframe ACK bitmap   |
|   - Incremental Redundancy HARQ (RV0–RV3 soft LLR combining)      |
|   - Multi-slot soft-LLR / power stacking on Deep Floor (2–4 slots)|
|   - Asymmetric per-direction MCS + 2-byte CSI telemetry in ACKs   |
|   - Linear-CRC OSD-1/2 fallback on headers, ACKs & marginal frames|
+-------------------------------------------------------------------+
| L2: Dual-Regime Hybrid PHY (UW-SC-FDE + Narrowband Deep Floor)    |
|   [Regime A: Wide/Mid/Narrow UW-SC-FDE — −10 dB to +20 dB]        |
|   - BW Profiles: 2400 Hz (1920 Bd), 1200 Hz (960 Bd), 500 Hz (400)|
|   - TX: 8-sym Chu Unique Word + 88 data = 50.0 ms block (2400 Hz) |
|         RRC α=0.20 + optional iterative soft-clip PAPR limiter    |
|         MCS 0–6: Walsh-BPSK -> π/2-BPSK -> π/4-QPSK ->            |
|                  16-APSK -> 32-APSK -> 64-APSK                    |
|   - RX Stage 0: Preamble sync + continuous UW CFO & SFO tracking  |
|   - RX Stage 1: 1D-CNN QRN/QRM Exciser (INT8 depthwise-sep)       |
|   - RX Stage 2: Noise-whitened FDE + 2D-CNN Equalizer/LLR Demapper|
|                 (2–3 turbo iterations with LDPC extrinsic LLRs)   |
|                                                                   |
|   [Regime B: Narrowband Deep Floor — −12 dB to −27 dB]            |
|   - BW Profile: 100 Hz constant-envelope 16-FSK (6.25 Hz tones,   |
|     160 ms/sym, 0.0 dB PAPR, flat-fading — zero equalizer needed) |
|   - MCS -1 (−12 to −21 dB): 15 s frame, 16-FSK + BG2 R 1/2 + OSD-2|
|   - MCS -2 (−21 to −27 dB): 15 s frame, 16-FSK + BG2 R 1/3 + OSD-2|
|     + 2–4 slot coherent/power stacking (30–60 s integration)      |
+-------------------------------------------------------------------+
| L1: Baseband I/O & Realistic Channel Harness                      |
|   - 9.6 kHz complex baseband (exact 5× oversampling @ 1920 Bd)    |
|   - ITU-R F.1487 Watterson + 300–2700 Hz SSB filter tilt/GD +     |
|     CFO (±50 Hz) + SFO (±100 ppm) + Middleton Class-A QRN +       |
|     real off-air X6100 IQ/audio captures                          |
|   - Live I/O: X6100 `/run/ardop.sock` (SOCK_SEQPACKET) +          |
|     `rigctld` (127.0.0.1:4532) | Desktop soundcard + KISS/Pat TCP |
+-------------------------------------------------------------------+
```

---

## 3. Waveform Geometry & Unified MCS Ladder

All SNR figures are standardized to **$\text{SNR}_{2500\text{ Hz}}$** (WSJT-X / VARA HF convention).

### 3.1 Regime A — UW-SC-FDE (2400 Hz Profile: −10 dB to +20 dB)
* **Symbol rate:** $f_s = 1920\text{ sym/s}$, RRC $\alpha = 0.20 \Rightarrow 2304\text{ Hz}$ occupied BW centered at $1500\text{ Hz}$ ($348\text{–}2652\text{ Hz}$, leaving $48\text{ Hz}$ skirt margin inside 300–2700 Hz).
* **Block ($N = 96$ symbols = 50.0 ms exact):**
  * **12-symbol Cyclic-Prefixed Chu Unique Word:** `[chu8[-4:], chu8]` ($4$-sym multipath prefix + $8$-sym Chu CAZAC $e^{j\pi k^2 / 8}$). Exact **0.0 dB PAPR**, flat spectrum, **6.25 ms** cyclic guard, and **100% ISI-free 8-tap channel impulse response estimation** up to 2.08 ms multipath every 50 ms (plus continuous CFO/SFO tracking).
  * **84 payload symbols** per block (87.5% raw symbol efficiency, zero separate pilot blocks).
* **5.0-Second Standard Burst:**
  * Sync preamble (~71 ms 2× PN-modulated Chu-64 for zero range-Doppler ambiguity) + Plaintext Robust Header (~125 ms) + closing UW (6.25 ms) = ~205 ms.
  * **95 payload blocks (4.75 s) = 7,980 payload symbols**, partitioned into **5 independent LDPC sub-frames** (19 blocks = 0.95 s = 1,596 symbols each, per-subframe CRC-32).
  * With X6100 T/R turnaround (~150 ms × 2) + ~250 ms robust ACK ≈ 550 ms overhead → **~90% sustained airtime efficiency**.
* **Narrower SC-FDE Profiles (QRM dodge / PSD boost):**
  * `1200 Hz`: $f_s = 960\text{ sym/s}$ (1152 Hz BW, +3.0 dB in-band PSD).
  * `500 Hz`: $f_s = 400\text{ sym/s}$ (480 Hz BW, **+6.8 dB** in-band PSD for crowded 30 m/40 m bands).

### 3.2 Regime B — Narrowband Deep Floor (100 Hz Profile: −12 dB to −27 dB)
* **Why switch regimes below −10 dB:** At −20 dB in 2500 Hz, per-symbol SNR at 1920 Bd is −18.8 dB and an 8-symbol UW integrates to −9.8 dB — too buried for multipath channel estimation. Concentrating 5–10 W into **100 Hz** boosts in-band SNR by **+14 dB**, eliminates PAPR (**0.0 dB**), and stays narrower than HF's coherence bandwidth (flat fading → zero equalizer).
* **Waveforms (both strictly 100 Hz BW, 0.0 dB PAPR, 14.4 s RF inside a 15.0 s slot):**
  * **`MCS -1` (−12 to −21 dB):** Continuous-phase **16-FSK**, $\Delta f = 6.25\text{ Hz}$, $T_s = 160\text{ ms}$ (12 Costas sync + 78 data = 312 coded bits, `K = 128`, 13 B payload).
  * **`MCS -2` (−21 to −27 dB):** Continuous-phase **32-FSK**, $\Delta f = 3.125\text{ Hz}$, $T_s = 320\text{ ms}$ (6 sync + 39 data = 195 coded bits, `K = 80`, 7 B payload; doubling integration + 32-ary orthogonal modulation buys +2.3 dB inside the exact same 100 Hz BW).
* **CRC-16 + BP-Assisted OSD-2 + Neyman-Pearson Power Stacking:**
  * Unresolved frames accumulate `(n_data, M)` matched-filter **tone power matrices** across **2–4 slots (30–60 s)** *before* exact `logsumexp` LLR extraction, with an out-of-sample parity z-score gate ($z \ge 3.2$) eliminating CRC-16 OSD false decodes down to **−26 / −27 dB**.
* **Hysteresis Handoff:** Drop `MCS 0 → MCS -1` when CSI reports $\text{SNR}_{2500} < -10\text{ dB}$ or after 2 failed MCS 0 bursts; climb `MCS -1 → 500 Hz SC-FDE` when $\text{SNR}_{2500} > -8\text{ dB}$.

### 3.3 Unified Performance Table (AWGN Reference, $\text{SNR}_{2500\text{ Hz}}$)

| MCS | Regime & BW | Min SNR | Modulation & Rate | Frame | Raw Payload | Raw Rate | X6100 L4-Lite (~5.5×) | PC/Comp L4-Full (~8.5×) |
|---|---|---|---|---|---|---|---|---|
| **−2** | Deep 100 Hz (4-slot) | −27 dB | 16-FSK + BG2 R 1/3 + Stack | 60 s | **11–20 B** | 1.8–2.7 bps | **~60–110 B** | **~95–170 B** |
| **−2** | Deep 100 Hz (2-slot) | −25 dB | 16-FSK + BG2 R 1/3 + Stack | 30 s | **11 B** | 3.2–4.2 bps | **~60 B** | **~95 B** |
| **−2** | Deep 100 Hz (1-slot) | −22 dB | 16-FSK + BG2 R 1/3 + OSD-2 | 15 s | **11 B** | 6.0 bps | **~60 B** | **~95 B** |
| **−1** | Deep 100 Hz (1-slot) | −20 dB | 16-FSK + BG2 R 1/2–2/3 + OSD-2 | 15 s | **18–24 B** | 10–13 bps | **~100–135 B** | **~155–205 B** |
| **0** | SC-FDE 2400 Hz | −10 dB | $\pi/2$-BPSK + 4× Walsh + R 1/3 | 5 s | **75 B** | 108 bps* | **~375 B** | **~600 B** |
| **1** | SC-FDE 2400 Hz | −5 dB | $\pi/2$-BPSK + 2× rep + R 1/3 | 5 s | **162 B** | 233 bps* | **~810 B** | **~1.3 kB** |
| **2** | SC-FDE 2400 Hz | 0 dB | $\pi/4$-QPSK + R 2/5 | 5 s | **808 B** | 1.16 kbps* | **~4.4 kB** | **~6.9 kB** |
| **3** | SC-FDE 2400 Hz | +5 dB | $\pi/4$-QPSK + R 2/3 | 5 s | **1.36 kB** | 1.97 kbps* | **~7.5 kB** | **~11.6 kB** |
| **4** | SC-FDE 2400 Hz | +10 dB | 16-APSK (4+12) + R 2/3 | 5 s | **2.76 kB** | 3.97 kbps* | **~15.2 kB** | **~23.5 kB** |
| **5** | SC-FDE 2400 Hz | +15 dB | 32-APSK (4+12+16) + R 3/4 | 5 s | **3.89 kB** | 5.61 kbps* | **~21.4 kB** | **~33.1 kB** |
| **6** | SC-FDE 2400 Hz | +20 dB | 64-APSK + R 5/6 | 5 s | **5.20 kB** | 7.49 kbps* | **~28.6 kB** | **~44.2 kB** |

*\*Sustained ARQ rate including ~550 ms X6100 T/R turnaround + ACK per 5.0 s burst. Expect ~1 MCS tier lower on Watterson Moderate fading (1 ms, 0.5 Hz Doppler), with IR-HARQ recovering fade dips.*

---

## 4. Repository Structure

```text
hf-ai-modem/
├── SPEC.md                         # This v0.2 specification
├── README.md
├── pyproject.toml
├── models/
│   └── MANIFEST.json               # Pinned model weights & SHA-256 hashes
├── src/hf_ai_modem/
│   ├── constants.py                # Unified MCS (-2..6), BW profiles & burst geometry
│   ├── l4_codec/
│   │   ├── range_coder.py          # Bit-exact 64-bit integer range coder (24-bit CDF)
│   │   ├── framing.py              # Codec IDs 0x00..0x05, zstd fallback, QSO context
│   │   └── llm_arith.py            # Integer-only fixed-point LM arithmetic coder
│   ├── l3_link/
│   │   ├── ldpc.py                 # 5G NR BG2 LDPC + CRC-16/32 + OSD-1/2
│   │   └── harq.py                 # Selective IR-HARQ, CSI telemetry, Deep stacker
│   ├── l2_phy/
│   │   ├── sc_fde_tx.py            # UW-SC-FDE TX, Chu UW, RRC, APSK, PAPR meter
│   │   ├── deep_floor.py           # 100 Hz 16-FSK Deep Floor TX/RX (-12..-27 dB)
│   │   ├── classical_rx.py         # Cauchy QRN blanker, CFO/SFO sync, whitened FDE
│   │   ├── cnn_denoiser.py         # Stage 1: INT8 1D-CNN QRN/QRM exciser
│   │   └── cnn_equalizer.py        # Stage 2: INT8 2D-CNN turbo equalizer & LLRs
│   ├── l1_sim/
│   │   ├── watterson.py            # ITU-R F.1487 + SSB filter tilt + CFO/SFO
│   │   └── noise_mixer.py          # SNR_2500 AWGN + Middleton Class-A + X6100 IQ
│   └── io/
│       └── x6100_ardop_sock.py     # OpenX6X00 /run/ardop.sock + rigctld adapter
├── benchmarks/
│   ├── bench_compression.py        # Bits/byte vs zstd across 3 corpora
│   └── bench_phy.py                # SNR_2500 sweep (-27 to +20 dB) & burst tables
└── tests/
    ├── test_determinism.py         # Cross-run bit-exactness on 100 payloads
    └── test_geometry.py            # Chu UW CAZAC, APSK PAPR, MCS & burst math
```

---

## 5. Phased Implementation Plan

Execute sequentially. Do not advance until every phase's acceptance criteria pass.

### Phase 1: Cross-Platform Bit-Exact Integer L4 Codec (`l4_codec/`)
* **Hard Determinism Rule:** Floating-point PyTorch is forbidden for normative CDF generation. Implement an **integer-only reference kernel** (`int8` weights × `int8/int16` activations → `int32` accumulators + fixed-point LUT `exp`/LayerNorm/softmax) producing 24-bit integer CDFs with minimum floor `1` per symbol.
* **Codecs:**
  * `0x00` Raw uncompressed guard (guarantees ≤ 1-byte overhead on random/already-compressed data).
  * `0x01` Embedded LM-AC: 2M–6M param INT8 RWKV or 4k-subword GRU (`< 8 MB` weights, `≤ 8 ms/tok` on ARMv7 Cortex-A7 NEON, `< 1.55 bits/byte` on prose/code).
  * `0x02` `zstd`, `0x03` `zstd` + pinned 64 KB HF/Winlink/JSON shared dictionary.
  * `0x04` Full LM-AC (`SmolLM2-135M` / `RWKV-169M` integer-quantized) for PC/companion.
* **Session Context:** Deterministic sliding window (512–1024 verified tokens) with explicit sequence-numbered `RESYNC` frames.
* **Acceptance:** Bit-exact round-trip across x86_64 and ARMv7 (`qemu-arm` / live X6100) on 100 diverse payloads.

### Phase 2: Realistic HF + Radio Channel Harness (`l1_sim/`)
* Standardize all metrics to **$\text{SNR}_{2500\text{ Hz}}$**.
* ITU-R F.1487 Watterson (AWGN, Good 0.5 ms/0.1 Hz, Moderate 1.0 ms/0.5 Hz, Poor 2.0 ms/1.0 Hz) + **300–2700 Hz SSB filter** edge rolloff/group delay + **CFO (±50 Hz)** + **SFO (±100 ppm)** + Middleton Class-A QRN + real off-air X6100 IQ/audio captures (`/mnt/siglab_captures/`).
* **Acceptance:** `bench_phy.py` outputs full −27 dB to +20 dB SNR sweeps.

### Phase 3: Classical Dual-Regime PHY + 5G NR BG2 LDPC + Selective IR-HARQ (`l2_phy/`, `l3_link/`)
* **UW-SC-FDE TX/RX:** 2400/1200/500 Hz profiles, 8-sym Chu UW, RRC α=0.20, APSK ladder (MCS 0–6), iterative soft-clip PAPR limiter (`IMD < -35 dBc`), continuous UW CFO/SFO tracking, **Cauchy heavy-tail QRN blanker**, **per-bin noise-whitened sparse MMSE FDE**.
* **Narrowband Deep Floor TX/RX (`deep_floor.py`):** 100 Hz continuous-phase 16-FSK (`MCS -1/-2`), Costas sync, coherent/non-coherent LLR extraction, OSD-2, and 2–4 slot soft stacking.
* **FEC/HARQ:** 5G NR BG2 LDPC (RV0–RV3), per-subframe CRC-32 + bitmap ACK, asymmetric MCS + 2-byte CSI telemetry.
* **Acceptance:** TX PAPR `< 3.8 dB` (PSK), `< 5.5 dB` (16/32-APSK w/ soft-clip), `0.0 dB` (Deep 16-FSK); clean decode under ±100 ppm SFO and SSB tilt; Deep Floor decodes cleanly to −21 dB (1-slot) and −26 dB (4-slot) with zero false decodes.

### Phase 4: Neural RX Upgrades & Turbo Iteration (`cnn_denoiser.py`, `cnn_equalizer.py`)
* **Strict Baseline Rule:** Neural stages MUST beat Phase 3's **Cauchy-blanked + noise-whitened** classical RX on real off-air X6100 QRN/QRM captures.
* **Stage 1 (`cnn_denoiser.py`):** Depthwise-separable INT8 residual 1D-CNN (`< 60k` params) excising correlated lightning bursts and adjacent CW/SSB/FT8 QRM.
* **Stage 2 (`cnn_equalizer.py`):** Depthwise-separable INT8 2D-CNN (`< 120k` params) taking UW channel estimates + complex FDE residuals + optional **LDPC extrinsic LLRs** (2–3 turbo iterations on CRC failure) → BCE-calibrated LLRs.
* **Acceptance:** Stage 1 adds `≥ 1.5–2.0 dB` over Cauchy-blanked classical RX on real off-air QRN/QRM; Stage 2 + turbo adds `≥ 1.5 dB` on Watterson Poor; combined C/NEON INT8 inference stays `< 25 ms` per 50 ms block on one X6100 Cortex-A7 core.

### Phase 5: C99/NEON X6100 Daemon & OpenX6X00 Integration
* Port L2/L3/L4-Lite to pure C99 + ARMv7 NEON (reusing `siglab_cnn.c`'s zero-alloc INT8 Conv engine, `libfftw3f` + `/mnt/fftw_wisdom`, `turbo_deep.c`'s Cauchy blanker + OSD-2, and NEON `int8` min-sum LDPC).
* Ship `/usr/bin/hf-ai-modem` speaking `/run/ardop.sock` (`SOCK_SEQPACKET`) + `rigctld`, KISS/TCP, Pat/Winlink transport hook, and companion TCP offload for L4-Full.
* **X6100 Budget:** `< 35 MB` RSS, pinned to Cores 2–3, `x6100_gui` waterfall locked `≥ 98%`.

---

## 6. Hard Engineering Rules
1. **Integer-Only L4 Normative Path:** Never rely on floating-point matmul/softmax for arithmetic coding across architectures.
2. **Plaintext Station ID:** Callsigns never enter L4 compression (FCC § 97.119).
3. **Never Discard Failed Sub-Frames:** Always accumulate soft LLRs into the HARQ/stacking buffer (and run turbo-equalization + OSD-2 before requesting RV1).
4. **Measure PAPR + IMD + SFO Every TX/RX Change:** Enforce `< -35 dBc` out-of-band mask and `±100 ppm` clock drift in CI.
5. **Beat the Strong Classical Baseline:** Neural RX stages only merge when beating Cauchy blanking + noise-whitened sparse MMSE on real off-air X6100 captures.
