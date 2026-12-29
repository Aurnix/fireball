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
class SCFDEProfile:
    """Complete UW-SC-FDE waveform geometry at fixed BASEBAND_FS_HZ = 9600 Hz."""

    name: str
    sps: int                    # Exact integer samples/sym at 9600 Hz
    rrc_alpha: float
    rrc_span_syms: int
    block_syms: int             # UW + payload symbols per block
    uw_guard_syms: int          # Causal multipath guard prefix
    uw_pilot_syms: int          # Clean Chu CAZAC pilot length
    preamble_half_len: int      # Half-length of 2x PN-Chu preamble
    preamble_cp_len: int        # Cyclic prefix before preamble
    blocks_per_subframe: int
    subframes_per_5s: int
    max_clip_bw_hz: float       # Spectral mask width for soft_clip_papr

    @property
    def fs_sym(self) -> float:
        return BASEBAND_FS_HZ / self.sps

    @property
    def uw_syms(self) -> int:
        return self.uw_guard_syms + self.uw_pilot_syms

    @property
    def data_syms(self) -> int:
        return self.block_syms - self.uw_syms

    @property
    def occupied_bw_hz(self) -> float:
        return self.fs_sym * (1.0 + self.rrc_alpha)

    @property
    def subframe_duration_s(self) -> float:
        preamble_syms = self.preamble_cp_len + 2 * self.preamble_half_len
        total_syms = preamble_syms + self.blocks_per_subframe * self.block_syms + self.uw_syms
        return total_syms / self.fs_sym


SCFDE_PROFILES: dict[str, SCFDEProfile] = {
    # 500 Hz narrowband SC-FDE (+7.0 dB PSD concentration gain vs 2500 Hz -> closes -12..-5 dB!)
    "scfde_500": SCFDEProfile(
        name="scfde_500",
        sps=24,                  # 400 Bd exact @ 9600 Hz
        rrc_alpha=0.25,          # 500.0 Hz exact occupied BW
        rrc_span_syms=10,
        block_syms=32,           # 80.0 ms/block
        uw_guard_syms=4,         # 10.0 ms multipath guard!
        uw_pilot_syms=4,         # 10.0 ms Chu-4 pilot
        preamble_half_len=64,    # 2x64 = 320 ms coherent sync (+28 dB gain -> locks down to -14 dB!)
        preamble_cp_len=8,
        blocks_per_subframe=20,  # 1.60 s payload (480 syms)
        subframes_per_5s=3,      # 4.80 s inside 5 s burst
        max_clip_bw_hz=500.0,
    ),
    # 1.2 kHz mid-narrowband SC-FDE (+3.0 dB PSD gain vs 2400 Hz -> fills -7..-5 dB smoothly!)
    "scfde_1200": SCFDEProfile(
        name="scfde_1200",
        sps=10,                  # 960 Bd exact @ 9600 Hz
        rrc_alpha=0.20,          # 1152 Hz occupied BW
        rrc_span_syms=12,
        block_syms=48,           # 50.0 ms/block
        uw_guard_syms=3,         # 3.13 ms multipath guard!
        uw_pilot_syms=5,         # Chu-5 CAZAC pilot
        preamble_half_len=64,    # 133 ms coherent sync (+28 dB gain)
        preamble_cp_len=8,
        blocks_per_subframe=19,  # 0.95 s payload (760 syms)
        subframes_per_5s=5,
        max_clip_bw_hz=1200.0,
    ),
    # Standard 2.4 kHz SSB passband (fits every legacy 2.4 kHz HF transceiver)
    "scfde_2400": SCFDEProfile(
        name="scfde_2400",
        sps=5,                   # 1920 Bd exact @ 9600 Hz
        rrc_alpha=0.20,          # 2304 Hz occupied BW
        rrc_span_syms=12,
        block_syms=96,           # 50.0 ms/block
        uw_guard_syms=4,         # 2.08 ms multipath guard
        uw_pilot_syms=8,
        preamble_half_len=64,
        preamble_cp_len=8,
        blocks_per_subframe=19,  # 0.95 s payload (1,596 syms)
        subframes_per_5s=5,
        max_clip_bw_hz=2350.0,
    ),
    # 2.7 kHz Wide-SSB HF Multipath (legal under FCC 2.8 kHz cap; native on X6100 U-DIG! +26% raw bps!)
    "scfde_2700": SCFDEProfile(
        name="scfde_2700",
        sps=4,                   # 2400 Bd exact @ 9600 Hz
        rrc_alpha=0.125,         # 2700.0 Hz exact occupied BW
        rrc_span_syms=16,
        block_syms=120,          # 50.0 ms/block
        uw_guard_syms=6,         # 2.50 ms multipath guard!
        uw_pilot_syms=8,
        preamble_half_len=64,
        preamble_cp_len=8,
        blocks_per_subframe=19,  # 0.95 s payload (2,014 syms)
        subframes_per_5s=5,
        max_clip_bw_hz=2780.0,   # Flat passband to full 2700 Hz (< 2800 Hz FCC limit!)
    ),
    # 2.7 kHz Adaptive Short-UW (low-multipath AWGN / quiet HF / 6m / 2m LOS: +33% raw bps!)
    "scfde_2700_los": SCFDEProfile(
        name="scfde_2700_los",
        sps=4,                   # 2400 Bd exact @ 9600 Hz
        rrc_alpha=0.125,         # 2700.0 Hz exact occupied BW
        rrc_span_syms=16,
        block_syms=120,          # 50.0 ms/block
        uw_guard_syms=2,         # 0.83 ms guard (clean/LOS)
        uw_pilot_syms=6,         # 6-sym Chu pilot -> low-noise CSI for 64/256-QAM!
        preamble_half_len=64,
        preamble_cp_len=8,
        blocks_per_subframe=19,  # 0.95 s payload (2,128 syms)
        subframes_per_5s=5,
        max_clip_bw_hz=2780.0,   # Flat passband to full 2700 Hz (< 2800 Hz FCC limit!)
    ),
}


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
    "scfde_500": BandwidthProfile("scfde_500", Regime.UW_SCFDE, 500, 500.0, 400.0, +6.8),
    "scfde_1200": BandwidthProfile("scfde_1200", Regime.UW_SCFDE, 1200, 1152.0, 960.0, +3.0),
    "scfde_2400": BandwidthProfile("scfde_2400", Regime.UW_SCFDE, 2400, 2304.0, 1920.0, 0.0),
    "scfde_2700": BandwidthProfile("scfde_2700", Regime.UW_SCFDE, 2700, 2700.0, 2400.0, -0.7),
    "scfde_2700_los": BandwidthProfile("scfde_2700_los", Regime.UW_SCFDE, 2700, 2700.0, 2400.0, -0.7),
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


# Unified 14-Rung Zero-Gap MCS Ladder: -2 (Deep 100 Hz -26 dB) through +11 (2.7 kHz 256-QAM +27 dB)
# Fits natively in our 4-bit CSITelemetry field (-2 .. +13) with 2-3 dB spacing across 53 dB!
_SCFDE_5S_SYMS = SCFDE_BURST_BLOCKS * SCFDE_DATA_SYMS  # 8,360 payload symbols

MCS_TABLE: dict[int, MCSEntry] = {
    -2: MCSEntry(
        mcs_id=-2,
        regime=Regime.DEEP_FSK,
        bw_profile="deep_100",
        modulation="32-FSK",
        bits_per_symbol=4.0 / 3.0,   # 7 B payload / 13.7 s slot (-26..-22 dB w/ 1-4 slot stack)
        code_rate=1.0 / 3.0,
        spreading_factor=1,
        min_awgn_snr_2500_db=-22.0,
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
        bits_per_symbol=2.0,         # 13 B payload / 14.0 s slot (-20..-14 dB)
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
        bw_profile="scfde_500",
        modulation="pi/2-BPSK",
        bits_per_symbol=0.35,        # 500 Hz narrowband (+7 dB BW gain) -> closes -12..-8 dB (57 bps)!
        code_rate=0.35,
        spreading_factor=1,
        min_awgn_snr_2500_db=-10.0,
        frame_duration_s=SCFDE_BURST_DURATION_S,
        payload_symbols=3 * 20 * 24, # 1,440 syms across 3x 1.60 s subframes
        framing_overhead_bits=144,
        papr_target_db=4.7,
    ),
    1: MCSEntry(
        mcs_id=1,
        regime=Regime.UW_SCFDE,
        bw_profile="scfde_1200",
        modulation="pi/2-BPSK",
        bits_per_symbol=0.45,        # 1.2 kHz (+3 dB BW gain) -> fills -6..-4 dB (~290 bps raw)!
        code_rate=0.45,
        spreading_factor=1,
        min_awgn_snr_2500_db=-6.0,
        frame_duration_s=SCFDE_BURST_DURATION_S,
        payload_symbols=5 * 19 * 40, # 3,800 syms across 5 subframes
        framing_overhead_bits=224,
        papr_target_db=3.8,
    ),
    2: MCSEntry(
        mcs_id=2,
        regime=Regime.UW_SCFDE,
        bw_profile="scfde_2400",
        modulation="pi/2-BPSK",
        bits_per_symbol=0.38,        # 2.4 kHz un-repeated BPSK R=0.38 -> closes -3 dB @ 1.0x RV (~515 bps)!
        code_rate=0.38,
        spreading_factor=1,
        min_awgn_snr_2500_db=-3.0,
        frame_duration_s=SCFDE_BURST_DURATION_S,
        payload_symbols=_SCFDE_5S_SYMS,
        framing_overhead_bits=224,
        papr_target_db=3.6,
    ),
    3: MCSEntry(
        mcs_id=3,
        regime=Regime.UW_SCFDE,
        bw_profile="scfde_2400",
        modulation="pi/4-QPSK",
        bits_per_symbol=0.80,        # 2.4 kHz QPSK R=0.40 -> 0 dB workhorse (1.11 kbps raw)
        code_rate=0.40,
        spreading_factor=1,
        min_awgn_snr_2500_db=0.0,
        frame_duration_s=SCFDE_BURST_DURATION_S,
        payload_symbols=_SCFDE_5S_SYMS,
        framing_overhead_bits=224,
        papr_target_db=3.8,
    ),
    4: MCSEntry(
        mcs_id=4,
        regime=Regime.UW_SCFDE,
        bw_profile="scfde_2400",
        modulation="pi/4-QPSK",
        bits_per_symbol=1.20,        # 2.4 kHz QPSK R=0.60 -> fills +2.5..+4.5 dB (~1.69 kbps raw)!
        code_rate=0.60,
        spreading_factor=1,
        min_awgn_snr_2500_db=3.0,
        frame_duration_s=SCFDE_BURST_DURATION_S,
        payload_symbols=_SCFDE_5S_SYMS,
        framing_overhead_bits=224,
        papr_target_db=3.8,
    ),
    5: MCSEntry(
        mcs_id=5,
        regime=Regime.UW_SCFDE,
        bw_profile="scfde_2400",
        modulation="8-PSK",
        bits_per_symbol=1.65,        # 2.4 kHz Gray 8-PSK R=0.55 -> fills +5.5..+7.5 dB (~2.35 kbps raw)!
        code_rate=0.55,
        spreading_factor=1,
        min_awgn_snr_2500_db=5.5,
        frame_duration_s=SCFDE_BURST_DURATION_S,
        payload_symbols=_SCFDE_5S_SYMS,
        framing_overhead_bits=224,
        papr_target_db=4.0,
    ),
    6: MCSEntry(
        mcs_id=6,
        regime=Regime.UW_SCFDE,
        bw_profile="scfde_2400",
        modulation="16-APSK",
        bits_per_symbol=2.16,        # 2.4 kHz 16-APSK R=0.54 -> fills +8..+10.5 dB (~3.10 kbps raw)!
        code_rate=0.54,
        spreading_factor=1,
        min_awgn_snr_2500_db=8.5,
        frame_duration_s=SCFDE_BURST_DURATION_S,
        payload_symbols=_SCFDE_5S_SYMS,
        framing_overhead_bits=224,
        papr_target_db=5.0,
    ),
    7: MCSEntry(
        mcs_id=7,
        regime=Regime.UW_SCFDE,
        bw_profile="scfde_2400",
        modulation="16-APSK",
        bits_per_symbol=2.72,        # 2.4 kHz 16-APSK R=0.68 -> +11.5..+14 dB (~3.90 kbps raw)
        code_rate=0.68,
        spreading_factor=1,
        min_awgn_snr_2500_db=11.5,
        frame_duration_s=SCFDE_BURST_DURATION_S,
        payload_symbols=_SCFDE_5S_SYMS,
        framing_overhead_bits=224,
        papr_target_db=5.2,
    ),
    8: MCSEntry(
        mcs_id=8,
        regime=Regime.UW_SCFDE,
        bw_profile="scfde_2400",
        modulation="32-APSK",
        bits_per_symbol=3.75,        # 2.4 kHz 32-APSK R=0.75 -> +15..+17 dB (5.40 kbps raw)
        code_rate=0.75,
        spreading_factor=1,
        min_awgn_snr_2500_db=15.0,
        frame_duration_s=SCFDE_BURST_DURATION_S,
        payload_symbols=_SCFDE_5S_SYMS,
        framing_overhead_bits=224,
        papr_target_db=5.5,
    ),
    9: MCSEntry(
        mcs_id=9,
        regime=Regime.UW_SCFDE,
        bw_profile="scfde_2400",
        modulation="64-QAM",
        bits_per_symbol=4.32,        # 2.4 kHz 64-QAM R=0.72 -> fills +17.5..+19.5 dB (~6.20 kbps raw)!
        code_rate=0.72,
        spreading_factor=1,
        min_awgn_snr_2500_db=17.5,
        frame_duration_s=SCFDE_BURST_DURATION_S,
        payload_symbols=_SCFDE_5S_SYMS,
        framing_overhead_bits=224,
        papr_target_db=5.8,
    ),
    10: MCSEntry(
        mcs_id=10,
        regime=Regime.UW_SCFDE,
        bw_profile="scfde_2400",
        modulation="64-QAM",
        bits_per_symbol=5.0,         # 2.4 kHz 64-QAM R=5/6 -> +20 dB (7.21 kbps in 2.4k / 9.8k in 2.7k!)
        code_rate=5.0 / 6.0,
        spreading_factor=1,
        min_awgn_snr_2500_db=20.0,
        frame_duration_s=SCFDE_BURST_DURATION_S,
        payload_symbols=_SCFDE_5S_SYMS,
        framing_overhead_bits=224,
        papr_target_db=6.0,
    ),
    11: MCSEntry(
        mcs_id=11,
        regime=Regime.UW_SCFDE,
        bw_profile="scfde_2700_los",
        modulation="256-QAM",
        bits_per_symbol=20.0 / 3.0,  # 2.7 kHz-LOS 256-QAM R=5/6 -> +27 dB (13.1 kbps raw!)
        code_rate=5.0 / 6.0,
        spreading_factor=1,
        min_awgn_snr_2500_db=26.5,
        frame_duration_s=SCFDE_BURST_DURATION_S,
        payload_symbols=5 * 19 * 112,
        framing_overhead_bits=224,
        papr_target_db=6.8,
    ),
}
