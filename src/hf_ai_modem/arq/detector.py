"""Real-time streaming Schmidl-Cox + PN-Chu preamble detector for Fireball ARQ."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import lfilter

from hf_ai_modem.arq.frames import (
    COMPACT_RECEIPT_PROFILE,
    ControlFrame,
    CONTROL_BLOCKS,
    CONTROL_PROFILE,
    FAST_CONTROL_BLOCKS,
    FAST_CONTROL_PROFILE,
    resolve_arq_profile,
)
from hf_ai_modem.constants import BASEBAND_FS_HZ, SCFDEProfile
from hf_ai_modem.l2_phy.classical_rx import _notch_cw_for_sync
from hf_ai_modem.l2_phy.sc_fde_tx import (
    _preamble_half_seq,
    resolve_scfde_profile,
    rrc_taps,
)


@dataclass
class DetectedBurst:
    """Complete captured burst slice ready for demodulation/decoding."""

    profile_name: str
    is_control: bool
    iq: np.ndarray
    est_cfo_hz: float
    metric: float
    sample_index: int
    packet_header: ControlFrame | None = None


def pre_guard_samples(profile: SCFDEProfile | str) -> int:
    """Pre-preamble quiet guard included before the PN-Chu start (feeds quiet-lead PSD)."""
    prof = resolve_arq_profile(profile)
    return (prof.preamble_cp_len + 40) * prof.sps


def post_guard_samples(profile: SCFDEProfile | str) -> int:
    """Post-burst guard after closing UW (covers RRC tail + SFO drift margin)."""
    prof = resolve_arq_profile(profile)
    return (prof.rrc_span_syms + 16) * prof.sps


def expected_burst_len(profile: SCFDEProfile | str, n_blocks: int) -> int:
    """Exact sample length emitted by StreamingPreambleDetector for (profile, n_blocks)."""
    prof = resolve_arq_profile(profile)
    body_syms = 2 * prof.preamble_half_len + n_blocks * prof.block_syms + prof.uw_syms
    return pre_guard_samples(prof) + body_syms * prof.sps + post_guard_samples(prof)


@dataclass
class _PendingCapture:
    start_idx: int
    burst_len: int
    est_cfo_hz: float
    metric: float
    packet_header: ControlFrame | None = None


class _ProfileWatcher:
    """Per-profile streaming RRC matched filter, Schmidl-Cox gate, and PN-Chu confirmer."""

    def __init__(
        self,
        profile: SCFDEProfile,
        n_blocks: int,
        *,
        is_control: bool,
        fs_hz: int = BASEBAND_FS_HZ,
        max_cfo_hz: float = 75.0,
        sc_thresh: float = 0.06,
        rho2_thresh: float = 0.16,
        p2m_thresh: float = 4.5,
    ) -> None:
        self.profile = profile
        self.n_blocks = int(n_blocks)
        self.is_control = is_control
        self.fs_hz = fs_hz
        self.sps = profile.sps
        self.half_len = profile.preamble_half_len
        self.L = self.half_len * self.sps
        self.cfo_period = fs_hz / float(self.L)
        self.max_cfo_hz = max_cfo_hz
        self.sc_thresh = sc_thresh
        self.rho2_thresh = rho2_thresh
        self.p2m_thresh = p2m_thresh

        self.pre_guard = pre_guard_samples(profile)
        self.burst_len = expected_burst_len(profile, self.n_blocks)

        taps = rrc_taps(
            sps=profile.sps,
            alpha=profile.rrc_alpha,
            span_symbols=profile.rrc_span_syms,
        )
        self.mf_delay = len(taps) - 1
        self.mf_taps = (taps[::-1] / np.float32(np.sqrt(profile.sps))).astype(np.float32)
        self.inband_half = 0.5 * profile.occupied_bw_hz

        pn = _preamble_half_seq(self.half_len).astype(np.complex128)
        self.ref_syms = np.concatenate([pn, pn])
        self.ref_energy = float(len(self.ref_syms))
        self.ref_up = np.zeros(2 * self.L, dtype=np.complex128)
        self.ref_up[0 : self.L : self.sps] = pn
        self.ref_up[self.L : 2 * self.L : self.sps] = pn

        # Search margins around Schmidl-Cox plateau peak (in samples)
        self.pad_left = 18 * self.sps
        self.pad_right = 18 * self.sps
        self.peak_win = (profile.preamble_cp_len + 14) * self.sps
        self.reject_step = 8 * self.sps

        self.zi = np.zeros(len(self.mf_taps) - 1, dtype=np.complex128)
        self.mf_buf = np.zeros(0, dtype=np.complex64)
        self.mf_base = 0
        self.scan_pos = 0
        self.cooldown_until = 0
        self.pending: _PendingCapture | None = None

    def reset(self) -> None:
        self.zi = np.zeros(len(self.mf_taps) - 1, dtype=np.complex128)
        self.mf_buf = np.zeros(0, dtype=np.complex64)
        self.mf_base = 0
        self.scan_pos = 0
        self.cooldown_until = 0
        self.pending = None

    def push_chunk(self, iq_chunk: np.ndarray) -> None:
        if len(iq_chunk) == 0:
            return
        mf_out, self.zi = lfilter(self.mf_taps, 1.0, iq_chunk.astype(np.complex128), zi=self.zi)
        mf_c64 = mf_out.astype(np.complex64)
        if len(self.mf_buf) == 0:
            self.mf_buf = mf_c64
        else:
            self.mf_buf = np.concatenate([self.mf_buf, mf_c64])

    def _confirm_pn_chu(
        self, d_peak_global: int, cfo_sc: float
    ) -> tuple[bool, int, float, float]:
        """Stage 2 coherent PN-Chu confirmation over symbol-spaced phases & CFO aliases."""
        seg_start = d_peak_global - self.pad_left
        seg_end = d_peak_global + 2 * self.L + self.pad_right
        rel_lo = seg_start - self.mf_base
        rel_hi = seg_end - self.mf_base
        if rel_lo < 0 or rel_hi > len(self.mf_buf):
            return False, d_peak_global, cfo_sc, 0.0

        seg_raw = self.mf_buf[rel_lo:rel_hi]
        seg = _notch_cw_for_sync(
            seg_raw, fs_hz=self.fs_hz, inband_half_hz=self.inband_half
        ).astype(np.complex128)
        # For a given candidate timing the carrier phase at the first symbol
        # multiplies the correlation by a unit phasor. Only relative phase
        # matters for its magnitude, so apply the CFO to the reference once
        # per alias, and correlate all sample phases in one batched product.
        max_k = max(2, int(np.ceil(self.max_cfo_hz / max(self.cfo_period, 1.0))))
        cfos = cfo_sc + np.arange(-max_k, max_k + 1) * self.cfo_period
        cfos = cfos[np.abs(cfos) <= self.max_cfo_hz + self.cfo_period]
        if not cfos.size:
            return False, d_peak_global, cfo_sc, 0.0
        n_ref = len(self.ref_syms)
        t_ref = np.arange(n_ref) * (self.sps / self.fs_hz)
        refs = np.exp(-2j * np.pi * cfos[:, None] * t_ref) * self.ref_syms.conj()
        phases = seg.reshape(-1, self.sps)
        windows = np.lib.stride_tricks.sliding_window_view(phases, n_ref, axis=0)
        corr = windows @ refs.T  # [symbol offset, sample phase, CFO alias]
        # Rotation preserves energy. A single prefix sum covers all aliases.
        cs = np.zeros((len(phases) + 1, self.sps))
        np.cumsum(phases.real**2 + phases.imag**2, axis=0, out=cs[1:])
        win_e = cs[n_ref:] - cs[:-n_ref]
        rho2 = (corr.real**2 + corr.imag**2) / np.maximum(
            self.ref_energy * win_e[:, :, None], 1e-18
        )
        idx = int(np.argmax(rho2))
        best_off, alias = divmod(idx, len(cfos))
        best_cfo = float(cfos[alias])
        best_rho2 = float(rho2.flat[idx])
        if best_rho2 < self.rho2_thresh:
            return False, d_peak_global, best_cfo, best_rho2
        if self.profile == COMPACT_RECEIPT_PROFILE:
            # A noise trigger one half early can correlate with a single
            # repetition and truncate the only data block. Require coherent
            # contributions from both halves before starting a capture.
            symbols = seg[best_off : best_off + 2 * self.L : self.sps]
            halves = (symbols * refs[alias]).reshape(2, self.half_len).sum(axis=1)
            a, b = np.abs(halves)
            if min(a, b) < 0.35 * max(a, b):
                return False, d_peak_global, best_cfo, best_rho2

        # Check normalized coherent correlation AND peak-to-median ratio
        rho_amp = np.sqrt(rho2[:, :, alias])
        med = float(np.median(rho_amp))
        p2m = float(np.sqrt(max(best_rho2, 0.0))) / max(med, 1e-9)
        if p2m < self.p2m_thresh:
            return False, d_peak_global, best_cfo, best_rho2

        # Fine CFO polish (+/- 2.0 Hz in 0.5 Hz steps) + local timing polish (+/- sps)
        win_lo = max(0, best_off - self.sps)
        win_hi = min(len(seg) - 2 * self.L, best_off + self.sps)
        seg_f = seg[win_lo : win_hi + 2 * self.L]
        t_f = np.arange(len(seg_f), dtype=np.float64) / self.fs_hz
        fine_cfo = best_cfo
        fine_off = best_off
        fine_sc = -1.0
        for dc in (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0):
            cand = best_cfo + dc
            derot = seg_f * np.exp(-1j * 2.0 * np.pi * cand * t_f)
            c = np.abs(np.correlate(derot, self.ref_up, mode="valid"))
            idx = int(np.argmax(c))
            sc = float(c[idx])
            if sc > fine_sc:
                fine_sc = sc
                fine_cfo = cand
                fine_off = win_lo + idx

        mf_idx = seg_start + fine_off
        return True, mf_idx, fine_cfo, best_rho2

    def scan_for_triggers(self) -> list[_PendingCapture]:
        """Scan newly buffered MF samples with Schmidl-Cox + Stage 2 PN-Chu confirmation."""
        if self.pending is not None:
            return []

        created: list[_PendingCapture] = []
        mf_end = self.mf_base + len(self.mf_buf)
        # Ensure we always have pad_left behind d and 2*L + pad_right + peak_win ahead of d
        need_right = 2 * self.L + self.pad_right + self.peak_win
        scan_start = max(self.scan_pos, self.cooldown_until, self.mf_base + self.pad_left)
        scan_end = mf_end - need_right
        if scan_end <= scan_start:
            return created

        # Compute vectorized Schmidl-Cox over [scan_start .. scan_end + peak_win]
        sc_len = (scan_end + self.peak_win) - scan_start
        rel_s = scan_start - self.mf_base
        win = self.mf_buf[rel_s : rel_s + sc_len + 2 * self.L].astype(np.complex128)
        prod = np.conj(win[: sc_len + self.L]) * win[self.L : sc_len + 2 * self.L]
        cs_p = np.empty(len(prod) + 1, dtype=np.complex128)
        cs_p[0] = 0.0
        np.cumsum(prod, out=cs_p[1:])
        P = cs_p[self.L : self.L + sc_len] - cs_p[:sc_len]

        pwr = win.real * win.real + win.imag * win.imag
        cs_r = np.empty(len(pwr) + 1, dtype=np.float64)
        cs_r[0] = 0.0
        np.cumsum(pwr, out=cs_r[1:])
        R = 0.5 * (
            (cs_r[self.L : self.L + sc_len] - cs_r[:sc_len])
            + (cs_r[2 * self.L : 2 * self.L + sc_len] - cs_r[self.L : self.L + sc_len])
        )
        p_mag2 = P.real * P.real + P.imag * P.imag
        # Floor R against tiny startup zeros (e.g. exact zero padding before stream starts)
        metric = p_mag2 / np.maximum(R * R, 1e-12)
        energy_floor = 1e-9 * max(float(np.max(R)), 1.0)
        metric = np.where(R > energy_floor, metric, 0.0)

        n_main = scan_end - scan_start
        pos = 0
        while pos < n_main:
            # Fast skip to next sample exceeding Stage 1 Schmidl-Cox threshold
            hits = np.flatnonzero(metric[pos:n_main] >= self.sc_thresh)
            if len(hits) == 0:
                pos = n_main
                break
            d_hit = pos + int(hits[0])
            # Pick local plateau peak inside [d_hit .. d_hit + peak_win]
            pk_rel = d_hit + int(np.argmax(metric[d_hit : d_hit + self.peak_win]))
            d_peak_global = scan_start + pk_rel
            cfo_sc = float(np.angle(P[pk_rel]) * self.fs_hz / (2.0 * np.pi * self.L))

            ok, mf_idx, est_cfo, rho2 = self._confirm_pn_chu(d_peak_global, cfo_sc)
            if ok:
                raw_fine_idx = mf_idx - self.mf_delay
                start_idx = raw_fine_idx - self.pre_guard
                # Cooldown past preamble + burst body so internal UWs never re-trigger
                self.cooldown_until = mf_idx + (
                    2 * self.half_len + self.n_blocks * self.profile.block_syms
                ) * self.sps - self.pre_guard
                # Resume after this burst even if the chunk holds several short replies.
                self.scan_pos = self.cooldown_until
                cap = _PendingCapture(
                    start_idx=start_idx,
                    burst_len=self.burst_len,
                    est_cfo_hz=est_cfo,
                    metric=rho2,
                )
                self.pending = cap
                created.append(cap)
                return created

            # Rejected by Stage 2: advance modestly so a real burst right after noise isn't missed
            pos = max(d_hit + self.reject_step, pk_rel + 1)

        self.scan_pos = scan_start + pos
        return created

    def min_needed_mf(self) -> int:
        ref = max(self.scan_pos, self.cooldown_until)
        return max(self.mf_base, ref - self.pad_left)

    def min_needed_raw(self) -> int:
        if self.pending is not None:
            return max(0, self.pending.start_idx)
        # Keep enough raw IQ behind scan_pos/cooldown_until so a trigger at the next step has pre_guard
        ref_mf = max(self.scan_pos, self.cooldown_until) - self.pad_left - self.sps
        return max(0, ref_mf - self.mf_delay - self.pre_guard)

    def trim_mf(self) -> None:
        # A pending capture's cooldown can extend beyond the current input.
        # Never move the next chunk's time origin past the samples received.
        keep_from = min(self.mf_base + len(self.mf_buf), self.min_needed_mf())
        drop = keep_from - self.mf_base
        if drop > 0:
            self.mf_buf = self.mf_buf[drop:].copy()
            self.mf_base = keep_from


class StreamingPreambleDetector:
    """Watch 500 Hz control, optional fast control and the active data profile.

    Accepts arbitrary-sized 9600 Hz complex64 chunks via `feed()`, runs low-CPU Schmidl-Cox
    periodicity gating on the RRC-matched-filtered stream followed by coherent PN-Chu
    matched-filter confirmation, and emits complete guard-padded `DetectedBurst` slices.
    """

    def __init__(
        self,
        *,
        fs_hz: int = BASEBAND_FS_HZ,
        max_cfo_hz: float = 75.0,
        sc_thresh_control: float = 0.055,
        sc_thresh_data: float = 0.065,
        rho2_thresh: float = 0.16,
        p2m_thresh: float = 4.5,
    ) -> None:
        self.fs_hz = fs_hz
        self.max_cfo_hz = max_cfo_hz
        self.sc_thresh_control = sc_thresh_control
        self.sc_thresh_data = sc_thresh_data
        self.rho2_thresh = rho2_thresh
        self.p2m_thresh = p2m_thresh

        self._ctrl_watcher = _ProfileWatcher(
            CONTROL_PROFILE,
            CONTROL_BLOCKS,
            is_control=True,
            fs_hz=fs_hz,
            max_cfo_hz=max_cfo_hz,
            sc_thresh=sc_thresh_control,
            rho2_thresh=rho2_thresh,
            p2m_thresh=p2m_thresh,
        )
        self._data_watcher: _ProfileWatcher | None = None
        self._fast_watcher: _ProfileWatcher | None = None
        self._receipt_watcher: _ProfileWatcher | None = None
        self._combined_watcher: _ProfileWatcher | None = None
        self._packet_call: str | None = None
        self._raw_buf = np.zeros(0, dtype=np.complex64)
        self._raw_base = 0
        self._raw_end = 0

    def _arm_control_watcher(self, profile: SCFDEProfile, blocks: int) -> _ProfileWatcher:
        watcher = _ProfileWatcher(
            profile, blocks, is_control=True, fs_hz=self.fs_hz,
            max_cfo_hz=self.max_cfo_hz, sc_thresh=self.sc_thresh_control,
            rho2_thresh=self.rho2_thresh, p2m_thresh=self.p2m_thresh,
        )
        watcher.mf_base = watcher.scan_pos = watcher.cooldown_until = self._raw_end
        return watcher

    def set_fast_control(self, enabled: bool) -> None:
        """Independently arm short 2.4 kHz replies without disturbing ongoing captures."""
        if not enabled:
            self._fast_watcher = None
        elif self._fast_watcher is None:
            self._fast_watcher = self._arm_control_watcher(FAST_CONTROL_PROFILE, FAST_CONTROL_BLOCKS)

    def set_compact_receipts(self, enabled: bool) -> None:
        """Independently arm the one-block receipt watcher while a receipt is expected."""
        if not enabled:
            self._receipt_watcher = None
        elif self._receipt_watcher is None:
            self._receipt_watcher = self._arm_control_watcher(COMPACT_RECEIPT_PROFILE, 1)

    def set_combined_packets(self, callsign: str | None) -> None:
        """Listen for self-describing Direct bursts only on packet stations."""
        from . import packet

        self._packet_call = callsign
        if callsign is None:
            self._combined_watcher = None
        elif self._combined_watcher is None:
            watcher = _ProfileWatcher(
                packet.COMBINED_PROFILE, packet.COMBINED_HEADER_BLOCKS, is_control=False,
                fs_hz=self.fs_hz, max_cfo_hz=self.max_cfo_hz, sc_thresh=self.sc_thresh_control,
                rho2_thresh=self.rho2_thresh, p2m_thresh=self.p2m_thresh,
            )
            watcher.mf_base = watcher.scan_pos = watcher.cooldown_until = self._raw_end
            self._combined_watcher = watcher

    def set_expected_data(self, profile_name: str | None, n_blocks: int | None) -> None:
        """Configure optional secondary data profile/length watcher for connected sessions."""
        if profile_name is None or n_blocks is None:
            self._data_watcher = None
            return
        prof = resolve_scfde_profile(profile_name)
        if n_blocks <= 0:
            raise ValueError(f"n_blocks must be positive, got {n_blocks}")
        # Avoid duplicate emission when data matches the exact control profile & length
        if prof.name == CONTROL_PROFILE.name and int(n_blocks) == CONTROL_BLOCKS:
            self._data_watcher = None
            return
        # Low-SNR 500 Hz data uses the sensitive control threshold
        sc_thr = self.sc_thresh_control if prof.name == "scfde_500" else self.sc_thresh_data
        self._data_watcher = _ProfileWatcher(
            prof,
            int(n_blocks),
            is_control=False,
            fs_hz=self.fs_hz,
            max_cfo_hz=self.max_cfo_hz,
            sc_thresh=sc_thr,
            rho2_thresh=self.rho2_thresh,
            p2m_thresh=self.p2m_thresh,
        )
        # Align new watcher with current stream position if added mid-stream
        self._data_watcher.mf_base = self._raw_end
        self._data_watcher.scan_pos = self._raw_end
        self._data_watcher.cooldown_until = self._raw_end

    def reset(self) -> None:
        """Clear stream buffers, filter state, and pending captures (e.g. after TX completes)."""
        self._raw_buf = np.zeros(0, dtype=np.complex64)
        self._raw_base = 0
        self._raw_end = 0
        for watcher in self._watchers():
            watcher.reset()

    def _watchers(self) -> list[_ProfileWatcher]:
        return [w for w in (self._ctrl_watcher, self._fast_watcher, self._receipt_watcher,
                            self._data_watcher, self._combined_watcher) if w is not None]

    def _extract_burst(self, w: _ProfileWatcher) -> DetectedBurst | None:
        cap = w.pending
        if cap is None:
            return None
        need_end = cap.start_idx + cap.burst_len
        if self._raw_end < need_end:
            return None

        if cap.start_idx >= 0:
            rel_s = cap.start_idx - self._raw_base
            rel_e = rel_s + cap.burst_len
            iq = self._raw_buf[rel_s:rel_e].copy()
            sample_idx = cap.start_idx
        else:
            pad_n = -cap.start_idx
            rel_e = need_end - self._raw_base
            iq = np.zeros(cap.burst_len, dtype=np.complex64)
            iq[pad_n:] = self._raw_buf[0:rel_e]
            sample_idx = 0

        w.pending = None
        prefix = w is self._combined_watcher and cap.packet_header is None
        if prefix:
            from . import packet

            # Initial slice ends at the UW after the two coded header blocks.
            # Extend this SAME capture so no body samples are lost, even when
            # the input chunk already contains the whole transmission.
            frame = packet.decode_combined_header(iq)
            if frame is None or frame.dst_call != self._packet_call or frame.src_call == self._packet_call:
                return None
            extra = packet.request_blocks(frame) * w.profile.block_syms * w.sps
            cap.burst_len += extra
            cap.packet_header = frame
            w.cooldown_until += extra
            w.scan_pos = w.cooldown_until
            w.pending = cap
        return DetectedBurst(
            profile_name=w.profile.name,
            is_control=w.is_control or prefix,
            iq=iq,
            est_cfo_hz=cap.est_cfo_hz,
            metric=cap.metric,
            sample_index=sample_idx,
            packet_header=cap.packet_header,
        )

    def feed(self, iq_chunk: np.ndarray) -> list[DetectedBurst]:
        """Feed a contiguous chunk of 9600 Hz complex baseband IQ and return completed bursts."""
        chunk = np.asarray(iq_chunk, dtype=np.complex64).reshape(-1)
        if len(chunk) > 0:
            if len(self._raw_buf) == 0:
                self._raw_buf = chunk.copy()
            else:
                self._raw_buf = np.concatenate([self._raw_buf, chunk])
            self._raw_end += len(chunk)
            for w in self._watchers():
                w.push_chunk(chunk)

        emitted: list[DetectedBurst] = []
        for w in self._watchers():
            # Repeatedly drain pending captures & scan remainder of chunk (handles multi-burst chunks)
            while True:
                if w.pending is not None:
                    burst = self._extract_burst(w)
                    if burst is None:
                        if w.pending is not None:
                            break
                        # Invalid or foreign header. Resume scanning the chunk.
                        continue
                    emitted.append(burst)
                    if w.pending is not None:
                        continue
                new_caps = w.scan_for_triggers()
                if not new_caps:
                    break

        # Trim rolling buffers safely past every watcher's cursor and pending capture
        watchers = self._watchers()
        for w in watchers:
            w.trim_mf()
        keep_raw = min(w.min_needed_raw() for w in watchers)
        drop_raw = keep_raw - self._raw_base
        if drop_raw > 0:
            self._raw_buf = self._raw_buf[drop_raw:].copy()
            self._raw_base = keep_raw

        emitted.sort(key=lambda b: b.sample_index)
        return emitted
