"""Layer 4: Cross-platform bit-exact deterministic integer semantic codec."""

from .copy_cache import IntegerCopyCache
from .fast_weights import IntegerFastWeights
from .framing import DecodedFrame, FrameHeader, decode_frame, encode_frame
from .match_model import IntegerLZPMatchModel
from .range_coder import (
    CDF_BITS,
    CDF_TOTAL,
    IntegerArithmeticDecoder,
    IntegerArithmeticEncoder,
    counts_to_cdf,
)
from .rwkv_int8 import HFRWKVInt8Model, HFRWKVWeightsInt8, lut_tables_sha256
from .session import EmbeddedL4Codec, QSOContextSession
from .task_vectors import (
    LowRankDeltaInt8,
    TaskVectorInt8,
    extract_task_vector_from_torch,
    merge_task_vectors_int8,
)
from .tokenizer import ByteBPETokenizer, EOS_TOKEN_ID

__all__ = [
    "ByteBPETokenizer",
    "CDF_BITS",
    "CDF_TOTAL",
    "DecodedFrame",
    "EOS_TOKEN_ID",
    "EmbeddedL4Codec",
    "FrameHeader",
    "HFRWKVInt8Model",
    "HFRWKVWeightsInt8",
    "IntegerArithmeticDecoder",
    "IntegerArithmeticEncoder",
    "IntegerCopyCache",
    "IntegerFastWeights",
    "IntegerLZPMatchModel",
    "LowRankDeltaInt8",
    "QSOContextSession",
    "TaskVectorInt8",
    "counts_to_cdf",
    "decode_frame",
    "encode_frame",
    "extract_task_vector_from_torch",
    "lut_tables_sha256",
    "merge_task_vectors_int8",
]
