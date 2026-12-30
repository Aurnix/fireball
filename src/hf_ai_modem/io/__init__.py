"""Live radio I/O adapters (OpenX6X00 /run/ardop.sock + rigctld, desktop soundcard)."""

from hf_ai_modem.io.audio_dsp import (
    StreamingPassbandDDC,
    baseband_to_passband,
    generate_cwid_audio,
    passband_to_baseband,
)
from hf_ai_modem.io.rigctld import (
    MockRigctldServer,
    NullPTTController,
    PTTController,
    RigctldClient,
    RigctldError,
)
from hf_ai_modem.io.soundcard import (
    AudioBackend,
    LoopbackAudioHub,
    SoundcardAudioBackend,
    VirtualAudioEndpoint,
    list_audio_devices,
)
from hf_ai_modem.io.tnc_server import FireballTNCServer
from hf_ai_modem.io.x6100_ardop_sock import (
    DEFAULT_ARDOP_SOCK,
    DEFAULT_RIGCTLD_HOST,
    DEFAULT_RIGCTLD_PORT,
    X6100ArdopSocketBridge,
    X6100RadioConfig,
    float32_to_pcm16,
    is_seqpacket_supported,
    pcm16_to_float32,
)

__all__ = [
    "AudioBackend",
    "DEFAULT_ARDOP_SOCK",
    "DEFAULT_RIGCTLD_HOST",
    "DEFAULT_RIGCTLD_PORT",
    "FireballTNCServer",
    "LoopbackAudioHub",
    "MockRigctldServer",
    "NullPTTController",
    "PTTController",
    "RigctldClient",
    "RigctldError",
    "SoundcardAudioBackend",
    "StreamingPassbandDDC",
    "VirtualAudioEndpoint",
    "X6100ArdopSocketBridge",
    "X6100RadioConfig",
    "baseband_to_passband",
    "float32_to_pcm16",
    "generate_cwid_audio",
    "is_seqpacket_supported",
    "list_audio_devices",
    "passband_to_baseband",
    "pcm16_to_float32",
]
