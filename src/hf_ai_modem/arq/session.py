"""Connected-mode HF ARQ state machine and live audio/PTT daemon for Fireball.

Orchestrates:
  - Continuous 48 kHz (or radio-native) real passband audio RX via StreamingPassbandDDC
  - Real-time StreamingPreambleDetector watching 500 Hz control + active DATA profile
  - Connected-mode ARQ handshake: CON_REQ / CON_ACK / DATA / ACK / NACK / DISC_REQ / DISC_ACK / PING / PONG
  - Selective multi-subframe IR-HARQ (1..5 subframes per burst) with cross-subframe interleaving
    and soft mother-LLR accumulation across retransmissions (never discards LLRs)
  - Closed-loop MCS adaptation via 2-byte CSITelemetry in every CON_ACK/ACK/NACK
  - Optional pure-integer L4 semantic compression (EmbeddedL4Codec + QSOContextSession)
  - Failsafe PTT control via RigctldClient (or NullPTTController) + FCC § 97.119 CW ID timer
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
import queue
import struct
import threading
import time
from typing import Callable

import numpy as np

from hf_ai_modem.arq.detector import DetectedBurst, StreamingPreambleDetector
from hf_ai_modem.arq.frames import (
    CONTROL_BLOCKS,
    CONTROL_PROFILE,
    FAST_CONTROL_BLOCKS,
    FAST_CONTROL_PROFILE,
    DATA_FLAG_EOF,
    DATA_FLAG_L4_COMPRESSED,
    DATA_FLAG_MULTI_SF,
    DATA_HDR_SIZE,
    ControlFrame,
    ControlFrameType,
    decode_control_burst,
    encode_control_burst,
    estimate_snr_2500_from_diag,
    pack_data_subframe,
    unpack_data_subframe,
)
from hf_ai_modem.constants import (
    BASEBAND_FS_HZ,
    MCS_TABLE,
    PASSBAND_CENTER_HZ,
    SCFDE_PROFILES,
    SCFDEProfile,
    X6100_TURNAROUND_S,
)
from hf_ai_modem.io.audio_dsp import (
    StreamingPassbandDDC,
    baseband_to_passband,
    generate_cwid_audio,
)
from hf_ai_modem.io.rigctld import NullPTTController, PTTController
from hf_ai_modem.io.soundcard import AudioBackend
from hf_ai_modem.l2_phy.classical_rx import rx_demod_scfde_burst
from hf_ai_modem.l2_phy.sc_fde_tx import sc_fde_tx_burst
from hf_ai_modem.l3_link.harq import CSITelemetry, recommend_mcs
from hf_ai_modem.l3_link.interleaver import deinterleave_llrs, interleave_bits
from hf_ai_modem.l3_link.ldpc import NRBG2LDPC
from hf_ai_modem.modem import (
    SCFDE_BP_MAX_ITER,
    _pack_with_crc32,
    _unpack_and_check_crc32,
    make_ldpc_for_mcs,
    scfde_profile_for_mcs,
)


class ARQState(str, Enum):
    IDLE = "IDLE"
    CALLING = "CALLING"
    CONNECTED = "CONNECTED"
    DISCONNECTING = "DISCONNECTING"


BW_TO_MAX_MCS: dict[int, int] = {
    500: 0,
    1200: 1,
    2400: 10,
    2700: 11,
}

# CON_REQ flags byte layout:
#   bits 0..2: requested burst_subframes (1..5)
#   bit 3:     use_l4 requested
_CON_FLAG_L4 = 0x08
# Reserved bit ignored by v0.2 peers. A short CON_ACK confirms both ends.
_CON_FLAG_FAST = 0x10
_NACK_FLAG_POLL_REPLY = 0x80  # low two bits carry the next redundancy version


def _burst_seconds(profile: SCFDEProfile, n_blocks: int) -> float:
    """Length on air, excluding detector-only guard samples and relay time."""
    lead_and_tail = 24 if profile.sps >= 20 else 48
    symbols = (lead_and_tail + profile.preamble_cp_len + 2 * profile.preamble_half_len
               + n_blocks * profile.block_syms + profile.uw_syms + profile.rrc_span_syms)
    return symbols / profile.fs_sym


def _encode_con_flags(burst_subframes: int, use_l4: bool, fast: bool = False) -> int:
    bsf = max(1, min(5, int(burst_subframes)))
    return (bsf & 0x07) | (_CON_FLAG_L4 if use_l4 else 0) | (_CON_FLAG_FAST if fast else 0)


def _decode_con_flags(flags: int) -> tuple[int, bool]:
    bsf = flags & 0x07
    if bsf < 1 or bsf > 5:
        bsf = 1
    return bsf, bool(flags & _CON_FLAG_L4)


_SCRAMBLER_CACHE: dict[int, np.ndarray] = {}


def _data_scrambler(n_bits: int) -> np.ndarray:
    """Deterministic PHY bit whitening sequence (prevents DC tones on zero-padded/short payloads)."""
    arr = _SCRAMBLER_CACHE.get(n_bits)
    if arr is None:
        arr = np.random.default_rng(0xF14EBA11).integers(0, 2, size=n_bits, dtype=np.uint8)
        _SCRAMBLER_CACHE[n_bits] = arr
    return arr


def load_default_l4_codec(models_dir: Path | None = None):
    """Load pinned v0.2 EmbeddedL4Codec (+ HF zstd dictionary) if present on disk."""
    from hf_ai_modem.l4_codec import ByteBPETokenizer, EmbeddedL4Codec, HFRWKVWeightsInt8

    if models_dir is None:
        models_dir = Path(__file__).resolve().parents[3] / "models"
    w_path = models_dir / "hf_rwkv_l4_lite.hfrwkv"
    t_path = models_dir / "tokenizer_bpe4k.json"
    if not (w_path.exists() and t_path.exists()):
        return None
    weights = HFRWKVWeightsInt8.load(w_path)
    tok = ByteBPETokenizer.load(t_path)
    dict_path = models_dir / "hf_zstd.dict"
    hf_dict = dict_path.read_bytes() if dict_path.exists() else None
    return EmbeddedL4Codec(
        weights,
        tok,
        use_copy_cache=True,
        use_fast_weights=True,
        use_match_model=True,
        hf_dict=hf_dict,
    )


def load_default_neural_rx(models_dir: Path | None = None) -> tuple[object | None, object | None]:
    """Load Phase 4 INT8 1D-CNN denoiser + 2D-CNN equalizer if present on disk."""
    from hf_ai_modem.l2_phy.cnn_denoiser import QRNExciser1DCNN
    from hf_ai_modem.l2_phy.cnn_equalizer import TurboEqualizer2DCNN

    if models_dir is None:
        models_dir = Path(__file__).resolve().parents[3] / "models"
    dn_path = models_dir / "hf_cnn_denoiser.hfcnn"
    eq_path = models_dir / "hf_cnn_equalizer.hfcnn"
    dn = QRNExciser1DCNN.load(dn_path) if dn_path.exists() else None
    eq = TurboEqualizer2DCNN.load(eq_path) if eq_path.exists() else None
    return dn, eq


@dataclass
class DaemonConfig:
    """Runtime configuration for a Fireball live soundcard/rigctld ARQ station."""

    callsign: str = "N0CALL"
    max_bw_hz: int = 2400                  # 500, 1200, 2400, or 2700 Hz
    center_hz: float = PASSBAND_CENTER_HZ  # 1500 Hz nominal SSB passband center
    tx_gain: float = 0.35                  # Safe non-ALC audio drive (0..0.90)
    tx_lead_ms: float = 70.0               # PTT-to-audio lead-in (radio relay settle + quiet-lead PSD)
    tx_tail_ms: float = 85.0               # Audio-to-PTT-off tail (covers post-guard + RRC tail)
    turnaround_s: float = X6100_TURNAROUND_S  # Modeled turnaround for simulated-air metrics
    burst_subframes: int = 5               # Subframes per data burst (1..5; 5 = 5 s burst)
    use_l4: bool = True                    # Enable L4 pure-integer semantic compression
    use_neural_rx: bool = False            # Optional Phase 4 INT8 CNN denoiser/equalizer
    enable_cwid: bool = False              # FCC § 97.119 CW ID on close / every 10 min
    cwid_interval_s: float = 600.0
    cwid_wpm: float = 20.0
    connect_timeout_s: float = 6.0
    ack_timeout_s: float = 8.0
    disc_timeout_s: float = 5.0
    max_connect_retries: int = 5
    max_data_rvs: int = 4
    max_disc_retries: int = 3
    fixed_mcs: int | None = None           # Pin MCS (for bench testing); None = adaptive
    snr_margin_db: float = 1.0
    read_chunk_ms: float = 40.0            # Audio RX polling block duration
    simulated_turnaround: bool = True      # Count turnaround_s in simulated air_time_s
    realtime_pacing: bool = True           # Sleep tx_lead/tx_tail in wall time (False for fast loopback)
    fast_control: bool = False             # Opt-in capability, not a forced rate
    packet_mode: bool = False              # Dedicated raw packet station, separate from connected ARQ
    packet_token_start: int | None = None  # Repeatable offline tests only
    packet_retry_mcs: int | None = None    # Optional lower rate after a missed receipt
    variable_burst: bool = False           # Shorten the final codeword of a Direct packet
    combined_burst: bool = False           # Carry the request in the data waveform
    compact_receipt: bool = False          # Request a one-block receipt on combined attempts


@dataclass
class SessionMetrics:
    """Cumulative session statistics (supports Winlink-style whole-session net bps)."""

    session_start_mono: float = 0.0
    connected_mono: float = 0.0
    disconnected_mono: float = 0.0
    tx_app_bytes: int = 0
    tx_wire_bytes: int = 0
    rx_app_bytes: int = 0
    rx_wire_bytes: int = 0
    tx_data_bursts: int = 0
    rx_data_bursts: int = 0
    tx_control_bursts: int = 0
    rx_control_bursts: int = 0
    tx_subframes_sent: int = 0
    tx_subframes_acked: int = 0
    air_tx_s: float = 0.0
    air_rx_s: float = 0.0
    air_turnaround_s: float = 0.0
    air_tx_data_s: float = 0.0
    air_rx_data_s: float = 0.0
    fast_controls: int = 0
    ack_polls: int = 0
    disconnect_acked: bool = False
    packet_attempts: int = 0
    packet_combined_attempts: int = 0
    packet_compact_receipts: int = 0       # Transmitted by the receiving station
    packet_compact_acked: bool = False     # Accepted at the sending station
    packet_acked: bool = False
    packet_duplicates: int = 0
    mcs_history: list[int] = field(default_factory=list)
    snr_history_db: list[float] = field(default_factory=list)
    packet_block_history: list[int] = field(default_factory=list)

    @property
    def total_air_s(self) -> float:
        return self.air_tx_s + self.air_rx_s + self.air_turnaround_s

    @property
    def wall_duration_s(self) -> float:
        if self.session_start_mono <= 0.0:
            return 0.0
        end = self.disconnected_mono if self.disconnected_mono > 0.0 else time.monotonic()
        return max(end - self.session_start_mono, 1e-6)

    @property
    def tx_raw_air_bps(self) -> float:
        return (self.tx_wire_bytes * 8.0) / max(self.total_air_s, 1e-6)

    @property
    def tx_effective_air_bps(self) -> float:
        return (self.tx_app_bytes * 8.0) / max(self.total_air_s, 1e-6)


@dataclass
class _TxWindowSlot:
    seq: int
    subframe_payload: bytes
    info_bits: np.ndarray
    rv: int = 0
    acked: bool = False


class FireballDaemon:
    """Live connected-mode Fireball HF ARQ daemon over any AudioBackend + PTTController."""

    def __init__(
        self,
        audio: AudioBackend,
        ptt: PTTController | None = None,
        config: DaemonConfig | None = None,
        *,
        l4_codec=None,
        denoiser=None,
        equalizer=None,
        on_event: Callable[[str, dict], None] | None = None,
        on_rx_data: Callable[[bytes], None] | None = None,
    ) -> None:
        self.audio = audio
        self.ptt: PTTController = ptt if ptt is not None else NullPTTController()
        self.cfg = config if config is not None else DaemonConfig()
        self.cfg.callsign = self.cfg.callsign.strip().upper()
        self.l4_codec = l4_codec
        self.denoiser = denoiser
        self.equalizer = equalizer
        self._on_event = on_event
        self._on_rx_data = on_rx_data

        self._lock = threading.RLock()
        self._state = ARQState.IDLE
        self._peer_call: str = ""
        self._session_id: int = 0
        self._next_sid: int = 1
        self._max_mcs: int = self._cap_mcs_for_bw(self.cfg.max_bw_hz)
        self._session_max_mcs: int = self._max_mcs
        self._fast_session = False
        self._last_complete_ack: ControlFrame | None = None
        self._poll_retries = 0
        self._session_burst_sf: int = max(1, min(5, int(self.cfg.burst_subframes)))
        self._session_use_l4: bool = bool(self.cfg.use_l4 and self.l4_codec is not None)
        self._tx_mcs: int = 0
        self._rx_mcs: int = 0
        self._last_snr_db: float = 0.0
        self._snr_ema_db: float | None = None
        self._last_cwid_mono: float = 0.0
        self._tx_occurred_since_cwid: bool = False

        # Outbound message queue: tuples of (app_len_bytes, wire_bytes, l4_compressed)
        self._tx_msg_queue: deque[tuple[int, bytes, bool]] = deque()
        # Active current outbound message cursor
        self._cur_msg_wire: bytes = b""
        self._cur_msg_off: int = 0
        self._cur_msg_l4: bool = False
        self._cur_msg_app_len: int = 0
        self._next_tx_seq: int = 0

        # Active TX IR-HARQ window
        self._tx_window: list[_TxWindowSlot] = []
        self._tx_window_mcs: int = 0
        self._tx_window_ldpc: NRBG2LDPC | None = None
        self._awaiting_ack: bool = False
        self._tx_wait_deadline: float = 0.0
        self._tx_window_round: int = 0
        self._tx_con_retries: int = 0
        self._tx_disc_retries: int = 0
        self._tx_seq_base: int = 0

        # Active RX IR-HARQ window & message reassembly
        self._rx_ldpc_cache: dict[tuple[int, str], NRBG2LDPC] = {}
        self._rx_win_mcs: int = -99
        self._rx_win_n_sf: int = 0
        self._rx_mother_bufs: list[np.ndarray] = []
        self._rx_acked: list[bool] = []
        self._rx_rvs: list[int] = []
        self._rx_slot_decoded: list[tuple[int, int, bytes] | None] = []
        self._rx_last_delivered_seq: int = -1
        self._rx_reasm_buf = bytearray()
        self._rx_reasm_l4: bool = False
        self._rx_data_queue: queue.Queue[bytes] = queue.Queue()
        self._rx_decode_queue: queue.Queue[tuple[bytes, bool] | None] = queue.Queue()
        self._decode_thread: threading.Thread | None = None

        # Sync events for blocking callers
        self._connected_ev = threading.Event()
        self._disconnected_ev = threading.Event()
        self._disconnected_ev.set()
        self._tx_incomplete = False
        self._tx_drained_ev = threading.Event()
        self._tx_drained_ev.set()
        self._pong_ev = threading.Event()
        self._last_pong: tuple[str, float] | None = None

        # DSP RX pipeline
        self._ddc = StreamingPassbandDDC(fs_audio=self.audio.fs_audio, center_hz=self.cfg.center_hz)
        self._detector = StreamingPreambleDetector(fs_hz=BASEBAND_FS_HZ)

        # Metrics & thread lifecycle
        self.metrics = SessionMetrics()
        self._packet = None
        if self.cfg.compact_receipt and not self.cfg.combined_burst:
            raise ValueError("Compact receipts require combined_burst=True")
        if self.cfg.variable_burst and not self.cfg.packet_mode:
            raise ValueError("Variable bursts require packet_mode=True")
        if self.cfg.combined_burst and not self.cfg.variable_burst:
            raise ValueError("Combined bursts require variable_burst=True and packet_mode=True")
        if self.cfg.packet_mode:
            from .packet_link import PacketLink

            if self.cfg.max_bw_hz != 2400 or self.cfg.use_l4:
                raise ValueError("Direct packets require 2400 Hz and use_l4=False")
            self._packet = PacketLink(self)
            self._detector.set_fast_control(True)
            self._detector.set_combined_packets(self.cfg.callsign)
        self._stop_ev = threading.Event()
        self._thread: threading.Thread | None = None
        self._rx_chunk_samples = max(
            160, int(round(self.audio.fs_audio * self.cfg.read_chunk_ms / 1000.0))
        )
        # Process the header before its data preamble arrives in the same
        # contiguous transmission, even with a large configured read block.
        if self._packet:
            self._rx_chunk_samples = min(self._rx_chunk_samples, int(self.audio.fs_audio * .04))

    @staticmethod
    def _cap_mcs_for_bw(bw_hz: int) -> int:
        for bw in sorted(BW_TO_MAX_MCS.keys(), reverse=True):
            if bw_hz >= bw:
                return BW_TO_MAX_MCS[bw]
        return 0

    def _get_ldpc(self, mcs_id: int) -> NRBG2LDPC:
        prof = scfde_profile_for_mcs(mcs_id)
        key = (mcs_id, prof.name)
        ldpc = self._rx_ldpc_cache.get(key)
        if ldpc is None:
            ldpc = make_ldpc_for_mcs(mcs_id, profile=prof)
            self._rx_ldpc_cache[key] = ldpc
        return ldpc

    def _emit(self, event: str, **payload) -> None:
        cb = self._on_event
        if cb is not None:
            try:
                cb(event, payload)
            except Exception:
                pass

    @property
    def state(self) -> ARQState:
        with self._lock:
            return self._state

    @property
    def peer_call(self) -> str:
        with self._lock:
            return self._peer_call

    @property
    def tx_mcs(self) -> int:
        with self._lock:
            return self._tx_mcs

    @property
    def rx_mcs(self) -> int:
        with self._lock:
            return self._rx_mcs

    @property
    def last_snr_db(self) -> float:
        with self._lock:
            return self._last_snr_db

    def status_dict(self) -> dict:
        with self._lock:
            queued = len(self._cur_msg_wire) - self._cur_msg_off
            for _, wb, _ in self._tx_msg_queue:
                queued += len(wb)
            return {
                "callsign": self.cfg.callsign,
                "state": self._state.value,
                "peer": self._peer_call,
                "session_id": self._session_id,
                "tx_mcs": self._tx_mcs,
                "rx_mcs": self._rx_mcs,
                "snr_2500_db": round(self._last_snr_db, 1),
                "max_bw_hz": self.cfg.max_bw_hz,
                "burst_subframes": self._session_burst_sf,
                "use_l4": self._session_use_l4,
                "fast_control": self._fast_session or self._packet is not None,
                "fast_controls": self.metrics.fast_controls,
                "ack_polls": self.metrics.ack_polls,
                "packet_mode": self._packet is not None,
                "packet_attempts": self.metrics.packet_attempts,
                "packet_acked": self.metrics.packet_acked,
                "packet_duplicates": self.metrics.packet_duplicates,
                "variable_burst": self.cfg.variable_burst,
                "combined_burst": self.cfg.combined_burst,
                "packet_combined_attempts": self.metrics.packet_combined_attempts,
                "compact_receipt": self.cfg.compact_receipt,
                "packet_compact_receipts": self.metrics.packet_compact_receipts,
                "packet_compact_acked": self.metrics.packet_compact_acked,
                "turnaround_s": self.cfg.turnaround_s,
                "packet_block_history": list(self.metrics.packet_block_history),
                "tx_buffer_bytes": queued,
                "tx_app_bytes": self.metrics.tx_app_bytes,
                "tx_wire_bytes": self.metrics.tx_wire_bytes,
                "rx_app_bytes": self.metrics.rx_app_bytes,
                "air_s": round(self.metrics.total_air_s, 2),
                "ptt": self.ptt.get_ptt(),
            }

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_ev.clear()
        self.audio.start()
        self._ddc.reset()
        self._detector.reset()
        self._decode_thread = threading.Thread(
            target=self._l4_decode_loop, name=f"fireball-l4-{self.cfg.callsign}", daemon=True
        )
        self._decode_thread.start()
        self._thread = threading.Thread(
            target=self._run_loop, name=f"fireball-{self.cfg.callsign}", daemon=True
        )
        self._thread.start()
        self._emit("STARTED", callsign=self.cfg.callsign)

    def stop(self) -> None:
        self._stop_ev.set()
        with self._lock:
            if self._packet:
                self._packet.cancel()
        self._rx_decode_queue.put(None)
        try:
            self.ptt.set_ptt(False)
        except Exception:
            pass
        try:
            self.audio.stop()
        except Exception:
            pass
        t = self._thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=3.0)
        self._thread = None
        dt = self._decode_thread
        if dt is not None and dt.is_alive() and dt is not threading.current_thread():
            dt.join(timeout=5.0)
        self._decode_thread = None
        try:
            self.ptt.close()
        except Exception:
            pass
        self._emit("STOPPED", callsign=self.cfg.callsign)

    def __enter__(self) -> "FireballDaemon":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    # ------------------------------------------------------------------
    # Public ARQ commands
    # ------------------------------------------------------------------

    def set_callsign(self, callsign: str) -> None:
        with self._lock:
            self.cfg.callsign = callsign.strip().upper()
            if self._packet:
                self._detector.set_combined_packets(self.cfg.callsign)

    def set_bandwidth(self, bw_hz: int) -> None:
        if self._packet and bw_hz != 2400:
            raise ValueError("Packet mode requires 2400 Hz")
        if bw_hz not in BW_TO_MAX_MCS:
            raise ValueError(f"Unsupported bandwidth {bw_hz} Hz; expected one of {sorted(BW_TO_MAX_MCS)}")
        with self._lock:
            self.cfg.max_bw_hz = bw_hz
            self._max_mcs = self._cap_mcs_for_bw(bw_hz)

    def set_use_l4(self, enabled: bool) -> None:
        with self._lock:
            if self._packet and enabled:
                raise ValueError("Packet mode uses raw bytes")
            self.cfg.use_l4 = bool(enabled)
            self._session_use_l4 = bool(enabled and self.l4_codec is not None)

    def connect(self, peer_call: str, *, wait: bool = False, timeout_s: float = 30.0) -> bool:
        """Initiate an ARQ connection to `peer_call`."""
        if self._packet:
            raise RuntimeError("Use send_packet on a packet station")
        target = peer_call.strip().upper()
        with self._lock:
            if self._state is not ARQState.IDLE:
                raise RuntimeError(f"Cannot connect from state {self._state.value}")
            sid = self._next_sid
            self._next_sid = (self._next_sid % 254) + 1
            self._reset_session_state(
                peer_call=target,
                session_id=sid,
                burst_sf=max(1, min(5, int(self.cfg.burst_subframes))),
                use_l4=bool(self.cfg.use_l4 and self.l4_codec is not None),
                session_max_mcs=self._max_mcs,
            )
            self._detector.set_fast_control(self.cfg.fast_control and self.cfg.max_bw_hz >= 2400)
            self._set_state_locked(ARQState.CALLING)
            self._tx_con_retries = 0
            self._tx_wait_deadline = 0.0  # send CON_REQ immediately
            self.metrics.session_start_mono = time.monotonic()
        if not wait:
            return True
        return self._connected_ev.wait(timeout=timeout_s) and self.state is ARQState.CONNECTED

    def disconnect(self, *, wait: bool = False, timeout_s: float = 20.0) -> bool:
        """Gracefully close an active ARQ session."""
        with self._lock:
            if self._state is ARQState.IDLE:
                return True
            if self._state is ARQState.CALLING:
                self._enter_idle_locked()
                return True
            self._set_state_locked(ARQState.DISCONNECTING)
            self._tx_disc_retries = 0
            self._tx_wait_deadline = 0.0  # send DISC_REQ immediately
        if not wait:
            return True
        return self._disconnected_ev.wait(timeout=timeout_s) and self.state is ARQState.IDLE

    def abort(self) -> None:
        """Immediately abort current session, clear TX buffers, and drop PTT."""
        with self._lock:
            if self._packet:
                self._packet.cancel()
            else:
                self._tx_msg_queue.clear()
                self._cur_msg_wire = b""
                self._cur_msg_off = 0
                self._tx_window.clear()
                self._enter_idle_locked()
        try:
            self.ptt.set_ptt(False)
        except Exception:
            pass

    def ping(self, peer_call: str, *, wait: bool = False, timeout_s: float = 10.0) -> tuple[str, float] | None:
        """Send a single 500 Hz PING control burst to `peer_call`."""
        if self._packet:
            raise RuntimeError("PING requires connected mode capability")
        self._pong_ev.clear()
        self._last_pong = None
        frame = ControlFrame(
            frame_type=ControlFrameType.PING,
            session_id=0,
            src_call=self.cfg.callsign,
            dst_call=peer_call.strip().upper(),
            cap_mcs=self._max_mcs,
        )
        self._transmit_control(frame)
        if not wait:
            return None
        if self._pong_ev.wait(timeout=timeout_s):
            return self._last_pong
        return None

    def send_packet(self, peer_call: str, payload: bytes, *, mcs: int, attempts: int = 3) -> bool:
        """Send one raw packet and wait for a matching receipt. False means unconfirmed."""
        if self._packet is None:
            raise RuntimeError("Set packet_mode=True on both stations")
        return self._packet.send(peer_call, payload, mcs, attempts)

    def send_data(self, payload: bytes) -> int:
        """Queue an application payload for reliable ARQ delivery. Returns wire byte count."""
        if not payload:
            return 0
        with self._lock:
            if self._state not in (ARQState.CONNECTED, ARQState.CALLING):
                raise RuntimeError(f"Cannot queue data in state {self._state.value}")
            use_l4 = self._session_use_l4 and self.l4_codec is not None
            codec = self.l4_codec
            seq_hint = self._next_tx_seq & 0xFFFF

        # Run L4 encoding OUTSIDE self._lock so RX/ACK processing never stalls during LM encode
        if use_l4 and codec is not None:
            wire = codec.encode_framed(payload, session_seq=seq_hint)
            l4_flag = True
        else:
            wire = bytes(payload)
            l4_flag = False

        with self._lock:
            if self._state not in (ARQState.CONNECTED, ARQState.CALLING):
                raise RuntimeError(f"Session closed while encoding payload (state={self._state.value})")
            self._tx_msg_queue.append((len(payload), wire, l4_flag))
            self._tx_drained_ev.clear()
            return len(wire)

    def wait_tx_drained(self, timeout_s: float = 60.0) -> bool:
        """Block until all queued outbound payloads have been ACKed by the peer."""
        if not self._tx_drained_ev.wait(timeout=timeout_s):
            return False
        with self._lock:
            return (
                not self._has_outbound_data_locked() and not self._tx_window
                and not self._tx_incomplete
            )

    def recv_data(self, timeout_s: float = 1.0) -> bytes | None:
        """Pop the next CRC-verified application message received from the peer."""
        try:
            return self._rx_data_queue.get(timeout=timeout_s)
        except queue.Empty:
            return None

    # ------------------------------------------------------------------
    # Internal state management
    # ------------------------------------------------------------------

    def _set_state_locked(self, new_state: ARQState) -> None:
        if self._state is new_state:
            return
        self._state = new_state
        if new_state is ARQState.CONNECTED:
            self._connected_ev.set()
            self._disconnected_ev.clear()
        elif new_state is ARQState.IDLE:
            self._connected_ev.clear()
            self._disconnected_ev.set()
            self._tx_drained_ev.set()
        self._emit("STATE", state=new_state.value, peer=self._peer_call)

    def _reset_session_state(
        self,
        *,
        peer_call: str,
        session_id: int,
        burst_sf: int,
        use_l4: bool,
        session_max_mcs: int,
    ) -> None:
        self._peer_call = peer_call
        self._session_id = session_id
        self._session_burst_sf = max(1, min(5, int(burst_sf)))
        self._session_use_l4 = bool(use_l4 and self.l4_codec is not None)
        self._session_max_mcs = max(0, min(self._max_mcs, int(session_max_mcs)))
        self._tx_mcs = 0
        self._rx_mcs = 0
        self._snr_ema_db = None
        self._tx_msg_queue.clear()
        self._cur_msg_wire = b""
        self._cur_msg_off = 0
        self._cur_msg_app_len = 0
        self._next_tx_seq = 0
        self._tx_incomplete = False
        self._tx_window.clear()
        self._awaiting_ack = False
        self._tx_window_round = 0
        self._rx_win_mcs = -99
        self._rx_win_n_sf = 0
        self._rx_mother_bufs.clear()
        self._rx_acked.clear()
        self._rx_rvs.clear()
        self._rx_slot_decoded.clear()
        self._rx_last_delivered_seq = -1
        self._rx_reasm_buf.clear()
        self._rx_reasm_l4 = False
        self.metrics = SessionMetrics()
        self._detector.set_expected_data(None, None)
        self._fast_session = False
        self._last_complete_ack = None
        self._poll_retries = 0
        self._detector.set_fast_control(False)

    def _enter_idle_locked(self) -> None:
        if self.metrics.session_start_mono > 0.0 and self.metrics.disconnected_mono == 0.0:
            self.metrics.disconnected_mono = time.monotonic()
        self._tx_incomplete = bool(self._tx_window or self._has_outbound_data_locked())
        self._peer_call = ""
        self._awaiting_ack = False
        self._tx_window.clear()
        self._detector.set_expected_data(None, None)
        self._fast_session = False
        self._last_complete_ack = None
        self._poll_retries = 0
        self._detector.set_fast_control(False)
        self._set_state_locked(ARQState.IDLE)

    def _configure_rx_detector_locked(self, mcs_id: int, n_subframes: int) -> None:
        prof = scfde_profile_for_mcs(mcs_id)
        n_blocks = max(1, int(n_subframes)) * prof.blocks_per_subframe
        self._detector.set_expected_data(prof.name, n_blocks)

    def _reset_rx_harq_window_locked(self, mcs_id: int, n_subframes: int) -> None:
        ldpc = self._get_ldpc(mcs_id)
        self._rx_win_mcs = mcs_id
        self._rx_win_n_sf = max(1, int(n_subframes))
        self._rx_mother_bufs = [
            np.zeros(ldpc.n_mother, dtype=np.float32) for _ in range(self._rx_win_n_sf)
        ]
        self._rx_acked = [False] * self._rx_win_n_sf
        self._rx_rvs = [0] * self._rx_win_n_sf
        self._rx_slot_decoded = [None] * self._rx_win_n_sf
        self._configure_rx_detector_locked(mcs_id, self._rx_win_n_sf)

    def _update_snr_ema_locked(self, snr_db: float) -> float:
        self._last_snr_db = snr_db
        self.metrics.snr_history_db.append(snr_db)
        if self._snr_ema_db is None:
            self._snr_ema_db = snr_db
        else:
            self._snr_ema_db = 0.65 * self._snr_ema_db + 0.35 * snr_db
        return self._snr_ema_db

    def _choose_next_mcs(self, snr_db: float, current_mcs: int) -> int:
        if self.cfg.fixed_mcs is not None:
            return max(0, min(self._session_max_mcs, int(self.cfg.fixed_mcs)))
        eff_snr = self._snr_ema_db if self._snr_ema_db is not None else snr_db
        rec = recommend_mcs(
            eff_snr,
            current_mcs=max(0, current_mcs),
            margin_db=self.cfg.snr_margin_db,
            max_mcs=self._session_max_mcs,
        )
        # Connected Regime A ARQ clamps at MCS 0 (500 Hz BPSK down to -12 dB)
        return max(0, min(self._session_max_mcs, rec))

    # ------------------------------------------------------------------
    # Low-level TX with PTT, lead/tail silence & optional CW ID
    # ------------------------------------------------------------------

    def _transmit_iq(self, iq_9600: np.ndarray, *, is_control: bool) -> float:
        """Upconvert complex baseband IQ to passband, key PTT, transmit, and unkey cleanly."""
        if self._stop_ev.is_set():
            return 0.0
        passband = baseband_to_passband(
            iq_9600,
            fs_audio=self.audio.fs_audio,
            center_hz=self.cfg.center_hz,
            tx_gain=self.cfg.tx_gain,
            ramp_ms=5.0,
        )
        lead_n = int(round(self.audio.fs_audio * self.cfg.tx_lead_ms / 1000.0))
        tail_n = int(round(self.audio.fs_audio * self.cfg.tx_tail_ms / 1000.0))
        # Quiet lead/tail padding inside audio frame gives RX clean quiet-lead PSD & relay margin
        padded = np.concatenate(
            [
                np.zeros(lead_n, dtype=np.float32),
                passband,
                np.zeros(tail_n, dtype=np.float32),
            ]
        )
        burst_s = float(len(passband)) / float(self.audio.fs_audio)

        self._emit("PTT", state="ON", control=is_control, duration_s=round(burst_s, 3))
        try:
            self.ptt.set_ptt(True)
            if self.cfg.realtime_pacing and self.cfg.tx_lead_ms > 0.0:
                time.sleep(self.cfg.tx_lead_ms / 1000.0)
            self.audio.write_audio(padded)
            if self.cfg.realtime_pacing and self.cfg.tx_tail_ms > 0.0:
                time.sleep(self.cfg.tx_tail_ms / 1000.0)
        except Exception:
            if self._stop_ev.is_set():
                return 0.0
            raise
        finally:
            try:
                self.ptt.set_ptt(False)
            except Exception:
                pass
            self._emit("PTT", state="OFF", control=is_control)

        # Half-duplex RX cleanup: drop any local sidetone/leakage captured during TX
        self.audio.flush_rx()
        self._ddc.reset()
        self._detector.reset()
        self._tx_occurred_since_cwid = True
        if self._last_cwid_mono == 0.0:
            self._last_cwid_mono = time.monotonic()

        with self._lock:
            self.metrics.air_tx_s += burst_s
            if self.cfg.simulated_turnaround:
                self.metrics.air_turnaround_s += 0.5 * self.cfg.turnaround_s
            if is_control:
                self.metrics.tx_control_bursts += 1
            else:
                self.metrics.tx_data_bursts += 1
                self.metrics.air_tx_data_s += burst_s
        return burst_s

    def _transmit_control(self, frame: ControlFrame, *, robust: bool = False) -> float:
        ft = frame.frame_type
        with self._lock:
            fast = not robust and self._fast_session and self._last_snr_db >= 0.0 and (
                ft is ControlFrameType.CON_ACK
                or (ft is ControlFrameType.ACK and frame.next_mcs >= 3)
                or (ft is ControlFrameType.DISC_REQ and self._tx_disc_retries == 1)
                or (ft is ControlFrameType.DISC_ACK and bool(frame.flags & _CON_FLAG_FAST))
            )
        elapsed = self._transmit_iq(encode_control_burst(frame, fast=fast), is_control=True)
        if fast and elapsed:
            with self._lock:
                self.metrics.fast_controls += 1
        return elapsed

    def _maybe_send_cwid(self, *, force: bool = False) -> None:
        if not self.cfg.enable_cwid or self._stop_ev.is_set():
            return
        now = time.monotonic()
        if not force:
            if not self._tx_occurred_since_cwid:
                return
            if (now - self._last_cwid_mono) < self.cfg.cwid_interval_s:
                return
        cw = generate_cwid_audio(
            f"DE {self.cfg.callsign}",
            wpm=self.cfg.cwid_wpm,
            fs_audio=self.audio.fs_audio,
            gain=min(0.25, self.cfg.tx_gain),
        )
        self._emit("CWID", callsign=self.cfg.callsign)
        try:
            self.ptt.set_ptt(True)
            self.audio.write_audio(cw)
        except Exception:
            if self._stop_ev.is_set():
                return
            raise
        finally:
            try:
                self.ptt.set_ptt(False)
            except Exception:
                pass
        self.audio.flush_rx()
        self._ddc.reset()
        self._detector.reset()
        self._last_cwid_mono = time.monotonic()
        self._tx_occurred_since_cwid = False

    # ------------------------------------------------------------------
    # Data window construction & transmission
    # ------------------------------------------------------------------

    def _has_outbound_data_locked(self) -> bool:
        return (self._cur_msg_off < len(self._cur_msg_wire)) or bool(self._tx_msg_queue)

    def _prepare_next_tx_window_locked(self) -> bool:
        """Build up to `_session_burst_sf` subframes sized to current `_tx_mcs`."""
        if not self._has_outbound_data_locked():
            self._tx_drained_ev.set()
            return False

        mcs = self._tx_mcs
        ldpc = self._get_ldpc(mcs)
        max_sf_bytes = (ldpc.k_bits // 8) - 6 - DATA_HDR_SIZE
        if max_sf_bytes <= 0:
            raise ValueError(f"MCS {mcs} codeblock too small for data header")

        slots: list[_TxWindowSlot] = []
        n_sf = self._session_burst_sf
        for sf_idx in range(n_sf):
            if self._cur_msg_off >= len(self._cur_msg_wire):
                if self._tx_msg_queue:
                    app_len, wire, l4_flag = self._tx_msg_queue.popleft()
                    self._cur_msg_wire = wire
                    self._cur_msg_off = 0
                    self._cur_msg_l4 = l4_flag
                    self._cur_msg_app_len = app_len
                else:
                    # Pad final burst window with empty non-EOF filler subframe
                    sub_pay = pack_data_subframe(
                        self._session_id,
                        self._next_tx_seq & 0xFFFF,
                        b"",
                        eof=False,
                        l4_compressed=False,
                        multi_sf=(n_sf > 1),
                        sf_idx=sf_idx,
                    )
                    slots.append(
                        _TxWindowSlot(
                            seq=self._next_tx_seq & 0xFFFF,
                            subframe_payload=sub_pay,
                            info_bits=_pack_with_crc32(sub_pay, ldpc.k_bits),
                        )
                    )
                    self._next_tx_seq = (self._next_tx_seq + 1) & 0xFFFF
                    continue

            rem = len(self._cur_msg_wire) - self._cur_msg_off
            take = min(rem, max_sf_bytes)
            chunk = self._cur_msg_wire[self._cur_msg_off : self._cur_msg_off + take]
            self._cur_msg_off += take
            is_eof = self._cur_msg_off >= len(self._cur_msg_wire)
            if is_eof:
                self.metrics.tx_app_bytes += self._cur_msg_app_len
                self.metrics.tx_wire_bytes += len(self._cur_msg_wire)
                self._cur_msg_app_len = 0

            sub_pay = pack_data_subframe(
                self._session_id,
                self._next_tx_seq & 0xFFFF,
                chunk,
                eof=is_eof,
                l4_compressed=self._cur_msg_l4,
                multi_sf=(n_sf > 1),
                sf_idx=sf_idx,
            )
            slots.append(
                _TxWindowSlot(
                    seq=self._next_tx_seq & 0xFFFF,
                    subframe_payload=sub_pay,
                    info_bits=_pack_with_crc32(sub_pay, ldpc.k_bits),
                )
            )
            self._next_tx_seq = (self._next_tx_seq + 1) & 0xFFFF

        self._tx_window = slots
        self._tx_window_mcs = mcs
        self._tx_window_ldpc = ldpc
        self._tx_seq_base = slots[0].seq
        self._tx_window_round = 0
        self.metrics.mcs_history.append(mcs)
        return True

    def _transmit_pending_data_window(self) -> None:
        with self._lock:
            pending = [slot for slot in self._tx_window if not slot.acked]
            if not pending or self._tx_window_ldpc is None:
                return
            mcs = self._tx_window_mcs
            ldpc = self._tx_window_ldpc
            m = MCS_TABLE[mcs]
            prof = scfde_profile_for_mcs(mcs)
            n_blk = prof.blocks_per_subframe
            bits_per_block = ldpc.n_tx // n_blk

            sf_bit_blocks = []
            pn = _data_scrambler(ldpc.n_tx)
            for slot in pending:
                rv_use = slot.rv % 4
                coded = interleave_bits(ldpc.encode(slot.info_bits, rv=rv_use)) ^ pn
                sf_bit_blocks.append(coded.reshape(n_blk, bits_per_block))
                slot.rv += 1
                self.metrics.tx_subframes_sent += 1

            stacked = np.stack(sf_bit_blocks, axis=0)  # (P, B, bpb)
            if len(pending) > 1:
                burst_bits = np.ascontiguousarray(stacked.transpose(1, 0, 2)).reshape(-1)
            else:
                burst_bits = np.ascontiguousarray(stacked).reshape(-1)

            clip_db = m.papr_target_db if mcs >= 6 else None
            tx_iq, _ = sc_fde_tx_burst(burst_bits, m.modulation, profile=prof, clip_papr_db=clip_db)
            self._tx_window_round += 1
            self._awaiting_ack = True

        self._transmit_iq(tx_iq, is_control=False)
        with self._lock:
            self._tx_wait_deadline = time.monotonic() + self.cfg.ack_timeout_s

    # ------------------------------------------------------------------
    # RX burst dispatch (Control + Data)
    # ------------------------------------------------------------------

    def _handle_detected_burst(self, burst: DetectedBurst) -> None:
        if burst.is_control:
            fast = burst.profile_name == FAST_CONTROL_PROFILE.name
            profile = FAST_CONTROL_PROFILE if fast else CONTROL_PROFILE
            frame, diag = decode_control_burst(burst.iq, known_noise_var=None, osd_order=2, fast=fast)
            if frame is None:
                return
            snr_db = estimate_snr_2500_from_diag(diag, profile) if diag is not None else 0.0
            with self._lock:
                if fast and not (self._fast_session or (
                    self._state is ARQState.CALLING and frame.frame_type is ControlFrameType.CON_ACK
                    and self.cfg.fast_control and self.cfg.max_bw_hz >= 2400
                )):
                    return
                self.metrics.rx_control_bursts += 1
                self.metrics.fast_controls += int(fast)
                blocks = FAST_CONTROL_BLOCKS if fast else CONTROL_BLOCKS
                self.metrics.air_rx_s += _burst_seconds(profile, blocks)
                if self.cfg.simulated_turnaround:
                    self.metrics.air_turnaround_s += 0.5 * self.cfg.turnaround_s
                # Short control preambles have a different measurement error
                # distribution. Keep them out of the data-rate estimator.
                if not fast:
                    self._update_snr_ema_locked(snr_db)
                elif frame.csi is not None:
                    self._last_snr_db = frame.csi.snr_2500_db
            self._handle_control_frame(frame, snr_db, fast=fast)
        else:
            self._handle_data_burst(burst)

    def _handle_control_frame(self, frame: ControlFrame, snr_db: float, *, fast: bool = False) -> None:
        ft = frame.frame_type
        my_call = self.cfg.callsign

        if ft is ControlFrameType.PING:
            if frame.dst_call == my_call:
                self._emit("PING", src=frame.src_call, snr_db=round(snr_db, 1))
                pong = ControlFrame(
                    frame_type=ControlFrameType.PONG,
                    session_id=frame.session_id,
                    src_call=my_call,
                    dst_call=frame.src_call,
                    cap_mcs=self._max_mcs,
                    flags=int(round(max(-32.0, min(31.5, snr_db)) * 2.0)) & 0xFF,
                )
                self._transmit_control(pong)
            return

        if ft is ControlFrameType.PONG:
            if frame.dst_call == my_call:
                self._last_pong = (frame.src_call, snr_db)
                self._pong_ev.set()
                self._emit("PONG", src=frame.src_call, snr_db=round(snr_db, 1))
            return

        if ft is ControlFrameType.CON_REQ:
            if frame.dst_call != my_call:
                return
            reply_ack: ControlFrame | None = None
            with self._lock:
                # Accept fresh connection from IDLE, or re-ACK duplicate CON_REQ for same session
                if self._state is ARQState.IDLE or (
                    self._state is ARQState.CONNECTED
                    and self._peer_call == frame.src_call
                    and self._session_id == frame.session_id
                ):
                    req_bsf, req_l4 = _decode_con_flags(frame.flags)
                    if self._state is ARQState.IDLE:
                        self._reset_session_state(
                            peer_call=frame.src_call,
                            session_id=frame.session_id,
                            burst_sf=min(req_bsf, max(1, min(5, self.cfg.burst_subframes))),
                            use_l4=bool(req_l4 and self.cfg.use_l4 and self.l4_codec is not None),
                            session_max_mcs=min(self._max_mcs, max(0, int(frame.cap_mcs))),
                        )
                        # A session reset drops the initiating request counted by
                        # the detector. Restore it so both directions agree.
                        self.metrics.rx_control_bursts = 1
                        self.metrics.air_rx_s = _burst_seconds(CONTROL_PROFILE, CONTROL_BLOCKS)
                        if self.cfg.simulated_turnaround:
                            self.metrics.air_turnaround_s = .5 * self.cfg.turnaround_s
                        self._last_snr_db = snr_db
                        self.metrics.session_start_mono = time.monotonic()
                        self.metrics.connected_mono = self.metrics.session_start_mono
                    init_mcs = self._choose_next_mcs(snr_db, current_mcs=0)
                    self._fast_session = bool(
                        self.cfg.fast_control and self.cfg.max_bw_hz >= 2400
                        and frame.flags & _CON_FLAG_FAST and init_mcs >= 3 and snr_db >= 0.0
                    )
                    self._detector.set_fast_control(self._fast_session)
                    self._tx_mcs = init_mcs
                    self._rx_mcs = init_mcs
                    self._reset_rx_harq_window_locked(init_mcs, self._session_burst_sf)
                    self._set_state_locked(ARQState.CONNECTED)
                    csi = CSITelemetry(snr_2500_db=snr_db, doppler_hz=0.0, recommended_mcs=init_mcs)
                    reply_ack = ControlFrame(
                        frame_type=ControlFrameType.CON_ACK,
                        session_id=self._session_id,
                        src_call=my_call,
                        dst_call=frame.src_call,
                        csi=csi,
                    )
            if reply_ack is not None:
                self._emit(
                    "CONNECTED",
                    peer=frame.src_call,
                    mcs=reply_ack.csi.recommended_mcs if reply_ack.csi else 0,
                    snr_db=round(snr_db, 1),
                )
                self._transmit_control(reply_ack)
            return

        if ft is ControlFrameType.CON_ACK:
            with self._lock:
                if (
                    self._state is ARQState.CALLING
                    and frame.dst_call == my_call
                    and frame.src_call == self._peer_call
                    and frame.session_id == self._session_id
                ):
                    self._fast_session = fast
                    self._detector.set_fast_control(fast)
                    rec_mcs = frame.csi.recommended_mcs if frame.csi is not None else 0
                    init_mcs = max(0, min(self._session_max_mcs, rec_mcs))
                    if self.cfg.fixed_mcs is not None:
                        init_mcs = max(0, min(self._session_max_mcs, int(self.cfg.fixed_mcs)))
                    self._tx_mcs = init_mcs
                    self._rx_mcs = init_mcs
                    self._reset_rx_harq_window_locked(init_mcs, self._session_burst_sf)
                    self.metrics.connected_mono = time.monotonic()
                    self._set_state_locked(ARQState.CONNECTED)
                    self._emit(
                        "CONNECTED",
                        peer=self._peer_call,
                        mcs=init_mcs,
                        snr_db=round(self._last_snr_db, 1),
                    )
            return

        if ft is ControlFrameType.ACK_POLL:
            # A timeout need not mean data loss. Query the last committed
            # window over the robust channel before sending more parity.
            with self._lock:
                if (not self._fast_session or self._state is not ARQState.CONNECTED
                        or frame.session_id != self._session_id or frame.src_call != self._peer_call):
                    return
                last = self._last_complete_ack
                if last is not None and frame.seq == last.seq:
                    reply = last
                elif frame.seq == (self._rx_last_delivered_seq + self._session_burst_sf) & 0xFFFF:
                    # Missing burst or a lost partial NACK. Tell the sender
                    # precisely which RV we expect for the pending slots.
                    pending = [i for i, ok in enumerate(self._rx_acked) if not ok]
                    if not pending:
                        return
                    reply = ControlFrame(
                        frame_type=ControlFrameType.NACK, session_id=self._session_id,
                        src_call=my_call, seq=frame.seq, next_mcs=self._rx_mcs,
                        ack_bitmap=sum(1 << i for i, ok in enumerate(self._rx_acked) if ok),
                        rx_window=self._session_burst_sf, flags=_NACK_FLAG_POLL_REPLY | (self._rx_rvs[pending[0]] % 4),
                    )
                else:
                    return
            self._transmit_control(reply, robust=True)
            return

        if ft in (ControlFrameType.ACK, ControlFrameType.NACK):
            with self._lock:
                if (
                    self._state is not ARQState.CONNECTED
                    or frame.session_id != self._session_id
                    or not self._awaiting_ack
                    or not self._tx_window
                    or frame.src_call != self._peer_call
                    or (self._fast_session and frame.seq != self._tx_window[-1].seq)
                ):
                    return
                if (self._fast_session and self._poll_retries and ft is ControlFrameType.NACK
                        and frame.flags & _NACK_FLAG_POLL_REPLY):
                    for slot in self._tx_window:
                        if not slot.acked:
                            slot.rv = frame.flags & 3
                    self._tx_window_round = 0
                bm = frame.ack_bitmap
                for idx, slot in enumerate(self._tx_window):
                    if not slot.acked and ((bm >> idx) & 1):
                        slot.acked = True
                        self.metrics.tx_subframes_acked += 1

                all_acked = all(slot.acked for slot in self._tx_window)
                self._awaiting_ack = False
                if all_acked:
                    self._poll_retries = 0
                    # Adopt receiver's CSI-recommended MCS for the next fresh window
                    next_m = max(0, min(self._session_max_mcs, int(frame.next_mcs)))
                    if self.cfg.fixed_mcs is not None:
                        next_m = max(0, min(self._session_max_mcs, int(self.cfg.fixed_mcs)))
                    self._tx_mcs = next_m
                    self._tx_window.clear()
                    if not self._has_outbound_data_locked():
                        self._tx_drained_ev.set()
                    self._emit(
                        "SNR",
                        snr_db=round(frame.csi.snr_2500_db if frame.csi else snr_db, 1),
                        mcs=next_m,
                        ack_bitmap=bm,
                    )
                else:
                    # Selective IR-HARQ: keep un-ACKed slots in `_tx_window` for next RV burst
                    if self._tx_window_round >= self.cfg.max_data_rvs:
                        for slot in self._tx_window:
                            if not slot.acked:
                                slot.rv = 0
                        self._tx_window_round = 0
            return

        if ft is ControlFrameType.DISC_REQ:
            if frame.dst_call != my_call:
                return
            with self._lock:
                if self._state is not ARQState.IDLE and (
                    frame.src_call != self._peer_call or frame.session_id != self._session_id
                ):
                    return
            disc_ack = ControlFrame(
                frame_type=ControlFrameType.DISC_ACK,
                session_id=frame.session_id,
                src_call=my_call,
                dst_call=frame.src_call,
                flags=_CON_FLAG_FAST if fast else 0,
            )
            self._transmit_control(disc_ack)
            self._maybe_send_cwid(force=True)
            with self._lock:
                if self._state is not ARQState.IDLE:
                    self._enter_idle_locked()
            self._emit("DISCONNECTED", peer=frame.src_call)
            return

        if ft is ControlFrameType.DISC_ACK:
            with self._lock:
                if (self._state is ARQState.DISCONNECTING and frame.session_id == self._session_id
                        and frame.src_call == self._peer_call and frame.dst_call == my_call):
                    self.metrics.disconnect_acked = True
                    peer = self._peer_call
                else:
                    return
            self._maybe_send_cwid(force=True)
            with self._lock:
                self._enter_idle_locked()
            self._emit("DISCONNECTED", peer=peer)
            return

    def _handle_data_burst(self, burst: DetectedBurst) -> None:
        with self._lock:
            if self._state is not ARQState.CONNECTED:
                return
            mcs = self._rx_mcs
            m = MCS_TABLE[mcs]
            prof = scfde_profile_for_mcs(mcs)
            if burst.profile_name != prof.name:
                return
            ldpc = self._get_ldpc(mcs)
            pending = [i for i, ok in enumerate(self._rx_acked) if not ok]
            if not pending:
                self._reset_rx_harq_window_locked(mcs, self._session_burst_sf)
                pending = list(range(self._rx_win_n_sf))
            p_cnt = len(pending)
            n_blk = prof.blocks_per_subframe
            total_blocks = p_cnt * n_blk
            bits_per_block = ldpc.n_tx // n_blk
            total_coded_bits = p_cnt * ldpc.n_tx
            dn = self.denoiser if self.cfg.use_neural_rx else None
            eq = self.equalizer if self.cfg.use_neural_rx else None

        try:
            rx_llrs_burst, diag = rx_demod_scfde_burst(
                burst.iq,
                m.modulation,
                n_blocks=total_blocks,
                n_coded_bits=total_coded_bits,
                profile=prof,
                known_noise_var=None,  # Pure blind RX on live air!
                denoiser=dn,
                equalizer=eq,
            )
        except Exception:
            return

        snr_db = estimate_snr_2500_from_diag(diag, prof)
        if p_cnt > 1:
            grid = rx_llrs_burst.reshape(n_blk, p_cnt, bits_per_block).transpose(1, 0, 2)
        else:
            grid = rx_llrs_burst.reshape(p_cnt, n_blk, bits_per_block)

        reply_frame: ControlFrame | None = None
        pending_l4_deliveries: list[tuple[bytes, bool]] = []

        with self._lock:
            self.metrics.rx_data_bursts += 1
            data_s = _burst_seconds(prof, total_blocks)
            self.metrics.air_rx_s += data_s
            self.metrics.air_rx_data_s += data_s
            if self.cfg.simulated_turnaround:
                self.metrics.air_turnaround_s += 0.5 * self.cfg.turnaround_s
            self._update_snr_ema_locked(snr_db)

            pn = _data_scrambler(ldpc.n_tx)
            pn_sign = np.where(pn == 1, np.float32(-1.0), np.float32(1.0))
            for idx_p, sf_idx in enumerate(pending):
                raw_sf = np.ascontiguousarray(grid[idx_p]).reshape(-1) * pn_sign
                sf_llrs = deinterleave_llrs(raw_sf)
                rv_use = self._rx_rvs[sf_idx] % 4
                self._rx_mother_bufs[sf_idx] = self._rx_mother_bufs[sf_idx] + ldpc.map_rx_llrs_to_mother(
                    sf_llrs, rv=rv_use
                )
                self._rx_rvs[sf_idx] += 1
                dec_info, _ = ldpc.decode_mother(
                    self._rx_mother_bufs[sf_idx],
                    max_iter=SCFDE_BP_MAX_ITER,
                    damping=0.75,
                )
                dec_pay, ok_crc = _unpack_and_check_crc32(dec_info)
                if ok_crc and len(dec_pay) >= DATA_HDR_SIZE:
                    sid, seq, flags, chunk = unpack_data_subframe(dec_pay)
                    if sid == self._session_id:
                        self._rx_acked[sf_idx] = True
                        self._rx_slot_decoded[sf_idx] = (seq, flags, chunk)

            ack_bitmap = sum((1 << i) for i, ok in enumerate(self._rx_acked) if ok)
            all_ok = all(self._rx_acked)

            # Collect completed CRC-verified raw messages in exact slot order; defer L4
            # decompression until AFTER ACK is on the air so TX never times out waiting for LM decode.
            if all_ok:
                for item in self._rx_slot_decoded:
                    if item is None:
                        continue
                    seq, flags, chunk = item
                    if self._rx_last_delivered_seq >= 0 and seq == self._rx_last_delivered_seq:
                        continue
                    self._rx_last_delivered_seq = seq
                    if chunk:
                        if len(self._rx_reasm_buf) == 0:
                            self._rx_reasm_l4 = bool(flags & DATA_FLAG_L4_COMPRESSED)
                        self._rx_reasm_buf.extend(chunk)
                        self.metrics.rx_wire_bytes += len(chunk)
                    if flags & DATA_FLAG_EOF:
                        pending_l4_deliveries.append((bytes(self._rx_reasm_buf), self._rx_reasm_l4))
                        self._rx_reasm_buf.clear()
                        self._rx_reasm_l4 = False

            next_mcs = self._choose_next_mcs(snr_db, current_mcs=self._rx_mcs) if all_ok else self._rx_mcs

            csi = CSITelemetry(snr_2500_db=snr_db, doppler_hz=0.0, recommended_mcs=next_mcs)
            reply_frame = ControlFrame(
                frame_type=ControlFrameType.ACK if all_ok else ControlFrameType.NACK,
                session_id=self._session_id,
                src_call=self.cfg.callsign,
                seq=(self._rx_last_delivered_seq + self._session_burst_sf
                     if self._fast_session and not all_ok else max(0, self._rx_last_delivered_seq)) & 0xFFFF,
                ack_bitmap=ack_bitmap,
                next_mcs=next_mcs,
                csi=csi,
                rx_window=self._session_burst_sf,
            )

            if all_ok:
                self._last_complete_ack = reply_frame
                self._rx_mcs = next_mcs
                self._reset_rx_harq_window_locked(next_mcs, self._session_burst_sf)
            else:
                rem_pending = sum(1 for ok in self._rx_acked if not ok)
                self._configure_rx_detector_locked(self._rx_mcs, rem_pending)

        # Transmit ACK/NACK immediately (minimal T/R turnaround)
        if reply_frame is not None:
            self._transmit_control(reply_frame)

        # Hand off CRC-verified raw messages to background L4 decode worker so RX never blocks
        for item in pending_l4_deliveries:
            self._rx_decode_queue.put(item)

    def _l4_decode_loop(self) -> None:
        """Background worker that runs L4 decompression & delivers messages without blocking RX."""
        while True:
            item = self._rx_decode_queue.get()
            if item is None:
                break
            raw_msg, was_l4 = item
            if was_l4 and self.l4_codec is not None:
                try:
                    app_msg = self.l4_codec.decode_framed(raw_msg)
                except Exception:
                    app_msg = raw_msg
            else:
                app_msg = raw_msg
            with self._lock:
                self.metrics.rx_app_bytes += len(app_msg)
            self._rx_data_queue.put(app_msg)
            self._emit("RX", bytes=len(app_msg))
            if self._on_rx_data is not None:
                try:
                    self._on_rx_data(app_msg)
                except Exception:
                    pass

    # ------------------------------------------------------------------
    # Main daemon loop
    # ------------------------------------------------------------------

    def _run_loop(self) -> None:
        while not self._stop_ev.is_set():
            # 1. Read passband audio chunk -> DDC -> Preamble Detector
            audio_chunk = self.audio.read_audio(self._rx_chunk_samples, timeout_s=0.05)
            if audio_chunk is not None and len(audio_chunk) > 0:
                iq_chunk = self._ddc.process(audio_chunk)
                if len(iq_chunk) > 0:
                    bursts = self._detector.feed(iq_chunk)
                    for burst in bursts:
                        if self._stop_ev.is_set():
                            break
                        if self._packet:
                            self._packet.receive(burst)
                        else:
                            self._handle_detected_burst(burst)

            # 2. Periodic TX / timer actions
            if self._packet:
                self._packet.step()
            else:
                self._step_tx_timers()

    def _step_tx_timers(self) -> None:
        now = time.monotonic()
        action: tuple[str, object] | None = None

        with self._lock:
            st = self._state
            if st is ARQState.CALLING:
                if now >= self._tx_wait_deadline:
                    if self._tx_con_retries >= self.cfg.max_connect_retries:
                        self._enter_idle_locked()
                        action = ("EVENT_TIMEOUT", None)
                    else:
                        self._tx_con_retries += 1
                        frame = ControlFrame(
                            frame_type=ControlFrameType.CON_REQ,
                            session_id=self._session_id,
                            src_call=self.cfg.callsign,
                            dst_call=self._peer_call,
                            cap_mcs=self._max_mcs,
                            flags=_encode_con_flags(
                                self._session_burst_sf, self._session_use_l4,
                                self.cfg.fast_control and self.cfg.max_bw_hz >= 2400 and self._tx_con_retries == 1,
                            ),
                        )
                        self._tx_wait_deadline = now + self.cfg.connect_timeout_s
                        action = ("TX_CTRL", frame)

            elif st is ARQState.DISCONNECTING:
                if now >= self._tx_wait_deadline:
                    if self._tx_disc_retries >= self.cfg.max_disc_retries:
                        peer = self._peer_call
                        self._enter_idle_locked()
                        action = ("DISC_FORCE", peer)
                    else:
                        self._tx_disc_retries += 1
                        frame = ControlFrame(
                            frame_type=ControlFrameType.DISC_REQ,
                            session_id=self._session_id,
                            src_call=self.cfg.callsign,
                            dst_call=self._peer_call,
                        )
                        self._tx_wait_deadline = now + self.cfg.disc_timeout_s
                        action = ("TX_CTRL", frame)

            elif st is ARQState.CONNECTED:
                if self._awaiting_ack:
                    if now >= self._tx_wait_deadline:
                        if self._fast_session and self._tx_window:
                            if self._poll_retries >= self.cfg.max_data_rvs:
                                self._enter_idle_locked()
                                action = ("POLL_TIMEOUT", None)
                            else:
                                self._poll_retries += 1
                                self.metrics.ack_polls += 1
                                self._tx_wait_deadline = now + self.cfg.ack_timeout_s
                                action = ("TX_CTRL", ControlFrame(
                                    frame_type=ControlFrameType.ACK_POLL, session_id=self._session_id,
                                    src_call=self.cfg.callsign, seq=self._tx_window[-1].seq,
                                ))
                        else:
                            # v0.2 peer: use original timeout behavior.
                            if self._tx_window_round >= self.cfg.max_data_rvs:
                                for slot in self._tx_window:
                                    if not slot.acked:
                                        slot.rv = 0
                                self._tx_window_round = 0
                            action = ("TX_DATA", None)
                else:
                    if self._tx_window and any(not s.acked for s in self._tx_window):
                        action = ("TX_DATA", None)
                    elif self._has_outbound_data_locked():
                        if self._prepare_next_tx_window_locked():
                            action = ("TX_DATA", None)

        if action is None:
            self._maybe_send_cwid(force=False)
            return

        kind, arg = action
        if kind == "TX_CTRL":
            self._transmit_control(arg)  # type: ignore[arg-type]
        elif kind == "TX_DATA":
            self._transmit_pending_data_window()
        elif kind == "DISC_FORCE":
            self._maybe_send_cwid(force=True)
            self._emit("DISCONNECTED", peer=arg)
        elif kind == "POLL_TIMEOUT":
            self._emit("ACK_TIMEOUT")
        elif kind == "EVENT_TIMEOUT":
            self._emit("CONNECT_FAILED")
