# Fireball Roadmap & Next Steps (Agent Handoff)

**Baseline commit:** `035168c` (`main` @ `github.com/Aurnix/fireball`)  
**Test status:** `python -m pytest -v` → **69/69 passed, 0 warnings** (`tests/` across 8 files).  
**Measured ≤ 2.4 kHz AWGN baseline (`035168c`):**
- Burst-net (+7% T/R): `3.8 bps @ −24 dB` → `31.8 bps @ −12 dB` → `1.11 kbps @ 0 dB` → `3.09 kbps @ +9 dB` → `5.40 kbps @ +15 dB` → `7.21 kbps @ +21 dB` (L4 v2 multipliers: Winlink `3.04×`, Python `4.66×`, Prose `4.74×`, JSON+TV `10.25×`).
- Live 48 kHz whole-session (`FireballDaemon`, blind RX, connect → transfer → disconnect): `23.6 bps @ −9 dB` → `365 bps @ 0 dB` → `1.48 kbps @ +6 dB` → `2.66 kbps @ +12 dB` → `3.94 kbps @ +18 dB` → `4.73 kbps @ +21 dB` raw (`22.4 kbps` effective prose).

---

## 1. Live Daemon Speed & Coverage Polish (Quick Wins)

**Goal:** Close the gap between burst-net and live whole-session throughput, extend the live daemon down to −26 dB, and harden MCS/profile transitions against dropped ACKs.

### 1a. Adaptive Fast-ACK (`≥ 0 dB`)
- **Problem:** Every `ACK`/`NACK` currently transmits a `1.65 s` 500 Hz (`scfde_500`, 15 blocks) control burst even at `+21 dB`, consuming ~25% of total session air time.
- **Target files:** `src/hf_ai_modem/arq/frames.py`, `src/hf_ai_modem/arq/detector.py`, `src/hf_ai_modem/arq/session.py`
- **Design:**
  - Add a compact `scfde_2400` 4-block (`~300 ms`) BPSK fast-control burst (`NRBG2LDPC(144, 336)` + CRC-16 + OSD-2) carrying the exact same 16-byte `ControlFrame`.
  - Use fast-ACK automatically when `rx_mcs >= 3` (`SNR ≥ 0 dB`) while keeping `CON_REQ`/`CON_ACK` and sub-0 dB `ACK`/`NACK` on 500 Hz.
  - Watch both `scfde_500` control and fast-ACK on the TX station while awaiting `ACK`.
- **Target metric:** `+21 dB` live whole-session raw `4.73 kbps → ≥ 5.7 kbps` on `benchmarks/bench_live_session.py` (past PACTOR-4 & ARDOP Burst whole-session raw).

### 1b. Wire Regime B Deep Floor (`MCS −2/−1`) into `FireballDaemon`
- **Problem:** `FireballDaemon` currently clamps connected Regime A ARQ at `MCS 0` (500 Hz, `~−10 dB` control floor). `src/hf_ai_modem/l2_phy/deep_floor.py` (`100 Hz` 16/32-FSK, `−26 dB`) is only wired in `modem.py`.
- **Target files:** `src/hf_ai_modem/arq/detector.py`, `src/hf_ai_modem/arq/session.py`, `src/hf_ai_modem/l2_phy/deep_floor.py`
- **Design:**
  - Add a streaming 100 Hz 2D Costas Deep Floor watcher (or scheduled slot-aligned RX mode) for `MCS −1/−2` frames (`encode_compact` L4 framing, `DeepSlotStacker` 1–4 slot combining).
  - Honor `recommend_mcs` hysteresis (`< −10 dB` enter Deep Floor, `> −8 dB` return to SC-FDE) cleanly inside `FireballDaemon`.
- **Verification:** Add two-station 48 kHz loopback test at `−18 dB` and `−22 dB` AWGN in `tests/test_live_arq_daemon.py`.

### 1c. Tighten Live MCS Adaptation & Lost-ACK Profile Safety
- **Problem 1:** At `+15 dB` AWGN, blind SNR EMA + `1.0 dB` margin held `FireballDaemon` at `MCS 7` (`2.58 kbps`) instead of stepping cleanly to `MCS 8` (`32-APSK`). Calibrate `estimate_snr_2500_from_diag` against RRC equivalent noise bandwidth (`fs_sym` vs `occupied_bw_hz`) and check `recommend_mcs` thresholds against live passband SNR.
- **Problem 2:** If an `ACK` that switches profiles (e.g. `scfde_1200 ↔ scfde_2400`) is lost on the air, TX retries on the old profile while RX has switched its single `_data_watcher` to the new profile.
- **Fix:** Allow `StreamingPreambleDetector` to keep the previous data watcher active alongside the new watcher for one turn after a profile-changing `ACK` (clearing it as soon as a valid burst arrives on the new profile; re-ACKing duplicate windows cleanly).
- **Verification:** Add a deterministic dropped-ACK test across a `1200 Hz → 2400 Hz` MCS step-up in `tests/test_live_arq_daemon.py`.

---

## 2. Real Hardware Bench Test & Pat/Winlink Interop

**Goal:** Validate live RF transmission and reception between two real stations (PC ↔ Xiegu X6100) and expose standard Winlink client compatibility.

- **Bench progression:**
  1. Audio loopback cable / virtual cable between two `fireball daemon` instances (`--in-dev` / `--out-dev` + real `rigctld`).
  2. Dummy-load RF test (5 W on 40m/20m USB): verify SSB filter tilt handling, ALC headroom (`--tx-gain` tuning), PTT relay lead/tail (`tx_lead_ms`/`tx_tail_ms`), and FCC § 97.119 CW ID audio.
  3. Live over-the-air two-station HF QSO & whole-session throughput capture.
- **Client interop (`src/hf_ai_modem/io/tnc_server.py`):**
  - Add an optional **KISS-over-TCP** framing mode (`0xC0` FEND / `0xDB` FESC) and/or **Pat/Winlink ARDOP/VARA command-dialect shim** on top of `FireballTNCServer` so Pat/Winlink Express can drive Fireball directly.
- **Checklist:** Verify zero PTT lockups on `SIGINT`/`SIGTERM`, dropped `rigctld` sockets, and `tx_watchdog_s` expiry.

---

## 3. L4 v0.3 INT8 Kernel Unlock (`−0.135 bpb` / +8.5% Compression)

**Context:** See [`HILLCLIMB.md`](HILLCLIMB.md) for full experimental data and root-cause analysis. The Modal hillclimb improved FP32 `1.6276 → 1.5684 bpb` and dequantized INT8 weights `1.6425 → 1.5742 bpb`, but high-LR activations clipped on `_clamp_i16` in the v0.2 pure-INT8 kernel (which also hides a `+0.049 bpb` `ln_out` clamp leak on the currently shipped `old_v2` base).

- **Decision gate (confirm with user before breaking `v0.2.0` wire parity):**
  - **Path B (recommended — bump normative kernel to `v0.3`):**
    1. In `src/hf_ai_modem/l4_codec/rwkv_int8.py`, keep 3 transient vectors (`res`, `k_sq_q12`, `x_out`) in `int32` instead of `_clamp_i16` (no `.hfrwkv` binary format or LUT change; recovers `+0.066 bpb` on `old_v2` and `+0.434 bpb` on `ff832@3.9`, landing at **`1.5914 bpb` pure-INT8** vs `1.7267 bpb` shipped = **−0.135 bpb**).
    2. Remove the redundant Q16 `1` floor in `EXP_NEG_LUT` (currently caps pure-LM token probability at `94.1%` / `0.087 bits/tok`).
    3. Normalize `IntegerFastWeights` step sizes (`lr_m`, `lr_w`) by `embed_scale`/`ln_out_gamma` so high-LR models gain from Fast Weights instead of regressing.
    4. Verify X6100 ARMv7 `≤ 8.0 ms/token` DRAM bandwidth budget before promoting `ff832` (+19.4% weight traffic vs `ff512`).
    5. Re-extract all 4 `.hftv` domain task vectors (`scripts/train_task_vectors.py`), re-pin SHA-256s in `models/MANIFEST.json`, and cut GitHub Release `v0.3.0`.
  - **Path A (alternative — keep strict `v0.2.0` wire compatibility):**
    - Patch `scripts/modal_hillclimb.py` (`_eval_bpb` with `qat=True`, STE ±8 clamps + overflow penalty from step 1, `k ≤ √8`, no `weight_decay` on 1D norms/biases, `<BOS>=256` framing on a slice of windows, save `.pt` checkpoints), fix `scripts/hillclimb_agents.py` canonical dedupe/stale-memo bugs, gate screens on **INT8 + FastWeights**, retrain, and re-extract `.hftv` files.

---

## 4. Phase 5 — C99 + ARMv7 NEON Port (Standalone X6100 & Fast PC Core)

**Goal:** Eliminate pure-Python L4 latency (~25 ms/tok today → `≤ 8 ms/tok` on X6100 Cortex-A7, `< 1 ms/tok` on PC) and ship standalone `/usr/bin/hf-ai-modem` for OpenX6X00 Turbo.

- **Scope:**
  1. **L4-Lite C99 + NEON core (`hf_rwkv_int8.c`, `range_coder.c`, `bpe.c`, `copy_cache.c`, `match_model.c`, `fast_weights.c`, `task_vectors.c`):**
     - `vmlal_s8` / `vpadalq_s16` INT8 GEMV kernels, exact bit-for-bit match against Python `HFRWKVInt8Model` + `IntegerArithmeticEncoder/Decoder`.
     - Optional `ctypes`/`cffi` Python binding so desktop `fireball daemon` automatically gets `< 1 ms/tok` L4 speed too!
  2. **L2/L3 C99 + NEON (`sc_fde.c`, `deep_floor.c`, `ldpc_bg2.c`, `osd2.c`, `cnn_rx_int8.c`):**
     - Reuse FFTW / Cauchy blanker / INT8 Conv patterns from `x6100-turbo`.
  3. **OpenX6X00 live transport (`ardop_sock.c` + `rigctld.c`):**
     - Native Linux `AF_UNIX` `SOCK_SEQPACKET` client to `/run/ardop.sock` + `127.0.0.1:4532` `rigctld`.
- **Mandatory acceptance gates (`SPEC.md`):**
  - Cross-arch bit-exact L4 round-trip parity (`x86_64` Python ↔ `ARMv7` C99 across 100 payloads, identical SHA-256).
  - X6100 resource budget: `< 35 MB` RSS, `≤ 8 ms/tok` L4, pinned to Cortex-A7 Cores 2–3, `x6100_gui` waterfall frame rate `≥ 98%`.

---

## 5. `SPEC.md` v0.3 Codec Slots (`0x04` & `0x05`)

- **`0x04` L4-Full (Companion/PC Offload):**
  - Pure-integer deterministic 135M–169M LM (same fixed-point range-coder contract) for PC/companion stations over TCP/KISS, targeting `~8–10×` general prose compression while remaining interoperable via `CodecID` negotiation.
- **`0x05` Neural Latent Image Codec:**
  - Ultra-low-bitrate HF photo mode targeting `~400–700 B` per color image (`3–10 s` on air at 0 to +10 dB SNR), cleanly framed behind `CodecID.IMAGE_LATENT = 0x05`.

---

## Key Invariants & Pitfalls for Future Agents

- **Always run `python -m pytest -v`** (69+ tests) and `benchmarks/bench_live_session.py` before committing PHY/ARQ changes.
- **Scale invariance in `classical_rx.py`:** Live soundcard IQ arrives at arbitrary AF gain (`0.02..1.0`, not unit RMS `1.0`). Never introduce absolute noise-variance floors — always scale relative to `sig_pow_ref`.
- **Quiet-lead PSD (`classical_rx.py`):** `quiet_end` must back off past `preamble + tx_lead_syms (16/32) + 16` symbols so `soft_clip_papr` circular FFT residuals in `lead_silence` never contaminate `psd_quiet`.
- **Multi-subframe UW-comb (`classical_rx.py:_notch_cw_for_sync`):** On 5-second bursts (`95` blocks), periodic UWs form a coherent comb scaling as $\sqrt{T}$. Never hardcode a fixed `4.5×` FFT notch threshold for bursts $> 1.1\text{ s}$ — preserve `test_5s_multiframe_64qam_does_not_self_notch_uw_comb`.
- **Blind RX regression guard:** Always test PHY changes with `known_noise_var=None` (`test_scfde_blind_rx_noise_estimation_across_regimes`).
- **Never block ARQ `ACK` on L4 decode:** Keep `l4_codec.encode_framed()` outside `FireballDaemon._lock` and `decode_framed()` on the background `_l4_decode_loop` worker thread.
