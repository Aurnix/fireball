"""Authoritative waveform geometry, bandwidth profiles, and unified MCS ladder (v0.2)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntEnum


# Reference noise bandwidth for all SNR measurements (WSJT-X / VARA HF standard)
SNR_REF_BW_HZ: float = 2500.0

# Complex baseband sample rate (exact 5x oversampling for 1920 Bd SC-FDE)
BASEBAND_FS_HZ: int = 9600

# Nominal SSB center frequency inside 300-2700 Hz voice passband
PASSBAND_LOW_HZ: float = 300.0
PASSBAND_HIGH_HZ: float = 2700.0
PASSBAND_CENTER_HZ: float = 1500.0

# X6100 measured/budgeted T/R turnaround + robust ACK overhead per ARQ burst
X6100_TURNAROUND_S: float = 0.55

# Regime A (UW-SC-FDE 2400 Hz) exact block & 5.0 s burst geometry
SCFDE_2400_FS_SYM: float = 1920.0
SCFDE_RRC_ALPHA: float = 0.20
SCFDE_BLOCK_SYMS: int = 96          # 50.0 ms exact @ 1920 Bd
SCFDE_UW_GUARD_SYMS: int = 4        # 2.08 ms multipath guard prefix before clean Chu pilot
SCFDE_UW_PILOT_SYMS: int = 8        # 8-sym Chu CAZAC (100% ISI-free channel est up to 2.08 ms)
SCFDE_UW_SYMS: int = 12             # 4 + 8 = 12 syms (6.25 ms total cyclic guard)
SCFDE_DATA_SYMS: int = 84           # 87.5% symbol efficiency, zero separate pilot blocks
SCFDE_BURST_BLOCKS: int = 95        # 4.75 s payload inside 5.0 s burst (205 ms hdr/preamble)
SCFDE_BURST_DURATION_S: float = 5.0
SCFDE_SUBFRAMES_PER_BURST: int = 5  # 19 blocks (0.95 s, 1,596 syms) per LDPC subframe

# Regime B (Narrowband Deep Floor 100 Hz) exact 15.0 s frame geometry
DEEP_FSK_M: int = 16                # 16-FSK constant envelope (0.0 dB PAPR)
DEEP_FSK_TONE_SPACING_HZ: float = 6.25  # 16 * 6.25 = 100 Hz BW (matches FT8 spacing)
DEEP_FSK_SYM_DURATION_S: float = 0.160  # 160 ms/sym
DEEP_FSK_SYNC_SYMS: int = 12        # 4 + 4 + 4 Costas sync symbols
DEEP_FSK_DATA_SYMS: int = 78        # 78 * 4 = 312 coded bits per 15 s slot
DEEP_FSK_TOTAL_SYMS: int = DEEP_FSK_SYNC_SYMS + DEEP_FSK_DATA_SYMS  # 90 syms = 14.4 s RF
DEEP_FSK_SLOT_DURATION_S: float = 15.0


class Regime(str, Enum):
    DEEP_FSK = "deep_fsk"
    UW_SCFDE = "uw_scfde"


class CodecID(IntEnum):
    RAW = 0x00            # Uncompressed zero-expansion guard
    LM_EMBEDDED = 0x01    # 2M-6M INT8/INT32 RWKV/GRU (X6100 standalone)
    ZSTD = 0x02           # Standard zstd binary fallback
    ZSTD_HF_DICT = 0x03   # zstd + pinned 64 KB HF/Winlink/JSON dictionary
    LM_FULL = 0x04        # SmolLM2-135M / RWKV-169M integer-quantized (PC/companion)
    IMAGE_LATENT = 0x05   # Future neural latent image codec (v0.3)


@dataclass(frozen=True)
class BandwidthProfile:
    name: str
    regime: Regime
    nominal_bw_hz: int
    occupied_bw_hz: float
    symbol_rate_hz: float
    psd_gain_vs_2400_db: float


BW_PROFILES: dict[str, BandwidthProfile] = {
    "deep_100": BandwidthProfile("deep_100", Regime.DEEP_FSK, 100, 100.0, 6.25, +13.6),
    "scfde_500": BandwidthProfile("scfde_500", Regime.UW_SCFDE, 500, 480.0, 400.0, +6.8),
    "scfde_1200": BandwidthProfile("scfde_1200", Regime.UW_SCFDE, 1200, 1152.0, 960.0, +3.0),
    "scfde_2400": BandwidthProfile("scfde_2400", Regime.UW_SCFDE, 2400, 2304.0, 1920.0, 0.0),
}


@dataclass(frozen=True)
class MCSEntry:
    mcs_id: int
    regime: Regime
    bw_profile: str
    modulation: str
    bits_per_symbol: float      # Effective coded+spread info bits per payload symbol
    code_rate: float
    spreading_factor: int
    min_awgn_snr_2500_db: float
    frame_duration_s: float
    payload_symbols: int
    framing_overhead_bits: int
    stack_slots: int = 1        # Multi-slot stacking count for Deep Floor
    papr_target_db: float = 3.8

    @property
    def raw_payload_bits(self) -> int:
        return max(0, int(round(self.payload_symbols * self.bits_per_symbol)) - self.framing_overhead_bits)

    @property
    def raw_payload_bytes(self) -> int:
        return self.raw_payload_bits // 8

    @property
    def burst_raw_bps(self) -> float:
        return self.raw_payload_bits / (self.frame_duration_s * self.stack_slots)

    @property
    def sustained_raw_bps(self) -> float:
        if self.regime is Regime.DEEP_FSK:
            return self.burst_raw_bps
        cycle_s = self.frame_duration_s + X6100_TURNAROUND_S
        return self.raw_payload_bits / cycle_s


# Unified MCS Ladder: -2 (Deep 100 Hz -27 dB) through +6 (2400 Hz 64-APSK +20 dB)
_SCFDE_5S_SYMS = SCFDE_BURST_BLOCKS * SCFDE_DATA_SYMS  # 8,360 payload symbols

MCS_TABLE: dict[int, MCSEntry] = {
    -2: MCSEntry(
        mcs_id=-2,
        regime=Regime.DEEP_FSK,
        bw_profile="deep_100",
        modulation="16-FSK",
        bits_per_symbol=4.0 / 3.0,   # 4 coded bits/sym * R=1/3 -> 104 bits -> 88 payload bits (11 B)
        code_rate=1.0 / 3.0,
        spreading_factor=1,
        min_awgn_snr_2500_db=-22.0,  # -25 dB @ 2-slot, -27 dB @ 4-slot stack
        frame_duration_s=DEEP_FSK_SLOT_DURATION_S,
        payload_symbols=DEEP_FSK_DATA_SYMS,
        framing_overhead_bits=16,    # CRC-16 + OSD-2
        stack_slots=1,
        papr_target_db=0.0,
    ),
    -1: MCSEntry(
        mcs_id=-1,
        regime=Regime.DEEP_FSK,
        bw_profile="deep_100",
        modulation="16-FSK",
        bits_per_symbol=2.0,         # 4 coded bits/sym * R=1/2 -> 156 bits -> 140 bits (17-18 B)
        code_rate=0.5,
        spreading_factor=1,
        min_awgn_snr_2500_db=-20.0,
        frame_duration_s=DEEP_FSK_SLOT_DURATION_S,
        payload_symbols=DEEP_FSK_DATA_SYMS,
        framing_overhead_bits=16,    # CRC-16 + OSD-2
        stack_slots=1,
        papr_target_db=0.0,
    ),
    0: MCSEntry(
        mcs_id=0,
        regime=Regime.UW_SCFDE,
        bw_profile="scfde_2400",
        modulation="pi/2-BPSK-Walsh4",
        bits_per_symbol=1.0 / 12.0,
        code_rate=1.0 / 3.0,
        spreading_factor=4,
        min_awgn_snr_2500_db=-10.0,
        frame_duration_s=SCFDE_BURST_DURATION_S,
        payload_symbols=_SCFDE_5S_SYMS,
        framing_overhead_bits=96,    # Single codeblock: 8 B hdr + 4 B CRC-32
        papr_target_db=3.6,
    ),
    1: MCSEntry(
        mcs_id=1,
        regime=Regime.UW_SCFDE,
        bw_profile="scfde_2400",
        modulation="pi/2-BPSK-Rep2",
        bits_per_symbol=1.0 / 6.0,
        code_rate=1.0 / 3.0,
        spreading_factor=2,
        min_awgn_snr_2500_db=-5.0,
        frame_duration_s=SCFDE_BURST_DURATION_S,
        payload_symbols=_SCFDE_5S_SYMS,
        framing_overhead_bits=96,
        papr_target_db=3.6,
    ),
    2: MCSEntry(
        mcs_id=2,
        regime=Regime.UW_SCFDE,
        bw_profile="scfde_2400",
        modulation="pi/4-QPSK",
        bits_per_symbol=0.80,
        code_rate=0.40,
        spreading_factor=1,
        min_awgn_snr_2500_db=0.0,
        frame_duration_s=SCFDE_BURST_DURATION_S,
        payload_symbols=_SCFDE_5S_SYMS,
        framing_overhead_bits=224,   # 5 subframes * CRC-32 + 8 B burst hdr
        papr_target_db=3.8,
    ),
    3: MCSEntry(
        mcs_id=3,
        regime=Regime.UW_SCFDE,
        bw_profile="scfde_2400",
        modulation="pi/4-QPSK",
        bits_per_symbol=4.0 / 3.0,
        code_rate=2.0 / 3.0,
        spreading_factor=1,
        min_awgn_snr_2500_db=5.0,
        frame_duration_s=SCFDE_BURST_DURATION_S,
        payload_symbols=_SCFDE_5S_SYMS,
        framing_overhead_bits=224,
        papr_target_db=3.8,
    ),
    4: MCSEntry(
        mcs_id=4,
        regime=Regime.UW_SCFDE,
        bw_profile="scfde_2400",
        modulation="16-APSK",
        bits_per_symbol=8.0 / 3.0,
        code_rate=2.0 / 3.0,
        spreading_factor=1,
        min_awgn_snr_2500_db=10.0,
        frame_duration_s=SCFDE_BURST_DURATION_S,
        payload_symbols=_SCFDE_5S_SYMS,
        framing_overhead_bits=224,
        papr_target_db=5.2,
    ),
    5: MCSEntry(
        mcs_id=5,
        regime=Regime.UW_SCFDE,
        bw_profile="scfde_2400",
        modulation="32-APSK",
        bits_per_symbol=3.75,
        code_rate=0.75,
        spreading_factor=1,
        min_awgn_snr_2500_db=15.0,
        frame_duration_s=SCFDE_BURST_DURATION_S,
        payload_symbols=_SCFDE_5S_SYMS,
        framing_overhead_bits=224,
        papr_target_db=5.5,
    ),
    6: MCSEntry(
        mcs_id=6,
        regime=Regime.UW_SCFDE,
        bw_profile="scfde_2400",
        modulation="64-APSK",
        bits_per_symbol=5.0,
        code_rate=5.0 / 6.0,
        spreading_factor=1,
        min_awgn_snr_2500_db=20.0,
        frame_duration_s=SCFDE_BURST_DURATION_S,
        payload_symbols=_SCFDE_5S_SYMS,
        framing_overhead_bits=224,
        papr_target_db=6.0,
    ),
}
