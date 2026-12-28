"""Layer 3: 5G NR BG2 LDPC, CRC-16/32, OSD-1/2, selective IR-HARQ, and Deep stacking."""

from .harq import CSITelemetry, DeepSlotStacker, SelectiveIRHARQBuffer, recommend_mcs
from .ldpc import crc16_ccitt, crc32_ieee

__all__ = [
    "CSITelemetry",
    "DeepSlotStacker",
    "SelectiveIRHARQBuffer",
    "crc16_ccitt",
    "crc32_ieee",
    "recommend_mcs",
]
