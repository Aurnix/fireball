"""Layer 4: Cross-platform bit-exact deterministic integer semantic codec."""

from .framing import DecodedFrame, FrameHeader, decode_frame, encode_frame
from .range_coder import (
    CDF_BITS,
    CDF_TOTAL,
    IntegerArithmeticDecoder,
    IntegerArithmeticEncoder,
    counts_to_cdf,
)

__all__ = [
    "CDF_BITS",
    "CDF_TOTAL",
    "DecodedFrame",
    "FrameHeader",
    "IntegerArithmeticDecoder",
    "IntegerArithmeticEncoder",
    "counts_to_cdf",
    "decode_frame",
    "encode_frame",
]
