# Fireball HF bench v1 wire reference

The experimental format is independent of Fireball Network. Use the same waveform on each end. This version has no capability negotiation, station ID, encryption, freshness check or automatic keying. A successful integrity check alone does not prove the sender's identity. Use a new seed for each recorded test, especially when repeating a file.

All integers are unsigned and big-endian. Bits of a byte go most significant first into the coder. Digests are the raw bytes from BLAKE2s at the specified digest size. Computing the longest digest and truncating it gives different bytes.

## Forward data

Every frame starts with 15 protected bytes. Offsets are zero-based.

| Offset | Bytes | Field |
| ---: | ---: | --- |
| 0 | 2 | ASCII `F1` |
| 2 | 1 | Mode ID from the table below |
| 3 | 1 | Number of frames in the transfer, 1–64 |
| 4 | 1 | Sequence index in the transfer, 0 to count − 1 |
| 5 | 1 | Slot in the present burst, 0 to burst length − 1 |
| 6 | 1 | Burst length in frames, 1 to count |
| 7 | 8 | BLAKE2s-64 of **all** fixed-size data blocks concatenated in sequence order |
| 15 | variable | One whole data block, including any application envelope and zero fill |

| Mode | ID | Block bytes | Coded bits | Complex samples per frame |
| --- | ---: | ---: | ---: | ---: |
| `ofdm256` | 1 | 1,925 | 20,736 | 12,188 |
| `ofdm64` | 2 | 1,439 | 15,552 | 12,188 |
| `sc256` | 3 | 1,731 | 17,920 | 11,040 |
| `sc64` | 4 | 1,181 | 13,440 | 11,040 |

The PHY appends a four-byte CRC before coding. A retry may change slots and burst size but must preserve the index, data, transfer size and tag. A receiver rejects conflicting duplicates. Any valid header predicts the expected end in samples as `start + (burst_length − slot) × frame_samples`. The streaming receiver adds one 480-sample guard and waits for arriving audio up to that point. A mixed burst or predicted ends separated by at least a guard cannot prompt an automatic reply. This timing is independent of EOF.

### Contents

* A synthetic transfer consists of whole blocks of test data. For reproducibility, generate the bytes using NumPy PCG64 from `SeedSequence(seed, spawn_key=(17,))`. Only the sender needs the seed.
* A file WAV begins with `FBW1` (4 bytes), original length (4), nonnegative 31-bit seed (4) and BLAKE2s-128 of the original bytes (16). Append the original file once, then zero-fill to the next block boundary if needed. Only the original file length counts as file payload. The receiver checks the length, seed range, padding and both hashes. No filename is sent.
* Long transfers use an independent envelope per piece. Each block begins with `S1` (2 bytes), total original length (4), byte offset (4) and BLAKE2s-128 of the original file (16). The starting offset is a multiple of block size minus 26 bytes. Only the last piece may need zero fill. The sender collects up to 64 pieces in one tagged transfer and sends them in smaller windows. It can repack gaps from different batches into a new transfer after the first pass. The file identifier and offsets stay fixed. Count each confirmed file byte only once.

## Return bitmap

A receipt has 20 bytes before CRC. The receiver sends ASCII `A1` (2), the **forward** mode ID (1), total frame count (1), transfer tag (8) and cumulative bitmap (8). A set bit with numeric value `1 << i` confirms sequence `i`. For example, a bitmap ending in hex `05` confirms frames 0 and 2. Bits at or above the count must be zero. The sender checks the reverse CRC, magic, mode, count and tag before combining matching bitmaps. A silent or unusable recording gives no credit.

A complete reply requires the reconstructed transfer to match its tag. A partial reply is useful before all data is available. After a partial exchange keep the earlier audio so the receiver can reconstruct the whole transfer. The sender cannot tell a replay from a fresh response to identical content.

## Signals

Use 9,600 complex samples/s at baseband. Convert to 48,000 real samples/s with a 601-tap Kaiser low-pass, upsampling by five and taking the real part after mixing up by 1,650 Hz. Apply constant gain 0.16, round to signed PCM16 and saturate at the digital rails. Frames in one burst are contiguous. Scheduled transmissions have 480 baseband samples reserved at either edge. WAV exports use 4,800 per edge to accommodate recording delays. Spectral occupancy is measured separately from nominal bandwidth.

### OFDM and receipts

Use a 392-point IFFT. The ordered active bins are −52 through −1, then 1 through 52. Bins ±7, ±20, ±33 and ±46 carry pilots. The remaining 96 take data in row-major order. Scale the normalized IFFT by `392 / sqrt(104)`. Add a 28-sample cyclic prefix. Overlap an 8-sample cyclic suffix with the following prefix using a squared-sine ramp and its complement. Retain the final suffix. Apply two passes of complex-envelope limiting at 2.68 and low-pass filtering at 1,323 Hz (705-tap Kaiser, β = 8) to the complete padded burst.

Two training rows precede 27 data rows or four receipt rows. The first training row zeros odd bins and scales even bins by √2 to repeat the half-symbol. The second uses all active bins. Generate the two full BPSK rows before masking and then the eight pilots per data row using the PCG64 seed `0xF270 + bits_per_point`. Use `ofdm._known` for the exact sequence.

Append the IEEE CRC-32 from `zlib.crc32` in big-endian order. A systematic repeat-accumulate code uses nine information groups for data or three for a receipt, plus three parity groups. Each information bit belongs to three checks. The previous parity starts at zero. The deterministic circulant choices, permutation and whitening mask use one PCG64 stream initialized with `0xF2700000 + coded_bits`. See [fec.build](../src/hf_ai_modem/hfbench/fec.py) for the construction. Map the first half of a data point's bits to Gray-coded I and the rest to Q. For receipts use BPSK, 0 → +1, 1 → −1. A receipt has 384 coded bits in 2,528 samples, or 263.33 ms before guards.

### Single carrier

Use 2,400 baud and a root-raised-cosine pulse of rolloff 0.125. The CRC covers `FB27` followed by the bits per symbol as one byte followed by the frame. See the [single-carrier specification](HF_SCFDE.md) for the coding, preamble, unique words and equalizer. Both modes use the OFDM bitmap on return.

## Conformance example

For 4,101 bytes where byte `i` is `(37 × i + 23) mod 256` and seed 2027, the first 28 file bytes are `4642573100001005000007eb4132d14a1df91804eb78bc8266333127`. The initial full `ofdm256` burst starts with header `46310103000003b8fcdc8f68afe914`. If sequence 1 is lost, the raw receipt is `41310103b8fcdc8f68afe9140000000000000005`.

Run `python -m pytest tests/test_hfbench_vectors.py` to exercise all four modes. The [reference vectors](../tests/test_hfbench_vectors.py) check the headers, coded-bit hashes before modulation, lost-frame mapping and decoded reverse waveform. Compare bits and recovered bytes across platforms. Minor floating-point variation in filtered audio is expected.
