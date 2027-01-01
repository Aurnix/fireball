# Listen for one HF burst

The listener reads one bench transmission and saves a **new, unplayed receipt
WAV**. It opens no audio output, controls no radio, keys no transmitter and
uses no network service. It discards the input audio. For a saved recording
or 44.1 kHz input, use the [recorder and analyzer](HF_RECORD.md).

Select the sender's mode. The input must be demodulated voice-band audio at
48 kHz. A protected frame header gives the total frame count and the expected
end of this burst. Once enough samples have arrived, the listener stops
reading, even if the source is still sending audio. It never treats EOF as
proof that a transmission ended.

## Test without a device

Generate two frames from a known seed.

~~~sh
python -m hf_ai_modem.hfbench generate --mode sc256 --frames 2 --seed 42 --output test.wav
~~~

The stdin format is **raw, mono, signed 16-bit little-endian PCM**. This
Python example removes the WAV header and sends binary samples through a
pipe without relying on shell text conversion. No audio extras are needed.

~~~python
import subprocess
import sys
import wave

with wave.open("test.wav", "rb") as src:
    pcm = src.readframes(src.getnframes())

subprocess.run([
    sys.executable, "-m", "hf_ai_modem.hfbench.listen", "--stdin",
    "--mode", "sc256", "--seconds", "10",
    "--reply-output", "return.wav", "--payload-output", "received.bin",
], input=pcm, check=True)
~~~

Check that the recovered ID matches the generator and decode the return
waveform locally with the original mode, frame count and seed.

~~~sh
python -m hf_ai_modem.hfbench receipt --mode sc256 --frames 2 --seed 42 --input return.wav
~~~

This checks the receipt file on disk. A return-path test through radio
hardware requires a separate recording from the other station.

## Recover the original file

Use a small, nonempty local file named **source.bin**. This example creates
an unencrypted FBW1 test waveform and checks the recovered bytes locally.
All output paths must be unused.

~~~python
from pathlib import Path
import subprocess
import sys
import wave

bench = [sys.executable, "-m", "hf_ai_modem.hfbench"]
transfer = ["--mode", "sc256", "--seed", "42", "--payload", "source.bin"]
subprocess.run([*bench, "generate", *transfer, "--output", "source.wav"], check=True)
with wave.open("source.wav", "rb") as src:
    pcm = src.readframes(src.getnframes())
subprocess.run([
    sys.executable, "-m", "hf_ai_modem.hfbench.listen", "--stdin",
    "--mode", "sc256", "--seconds", "90", "--file-output", "copy.bin",
    "--reply-output", "file-ack.wav",
], input=pcm, check=True)
assert Path("copy.bin").read_bytes() == Path("source.bin").read_bytes()
subprocess.run([*bench, "receipt", *transfer, "--input", "file-ack.wav"], check=True)
~~~

Choose at most one binary output.

* **--file-output** saves the original FBW1 contents after checking the
  length, padding and digest. A complete synthetic transfer cannot satisfy
  this request. Failed file checks produce neither file nor receipt.
* **--payload-output** saves the ordered bench data bytes. This includes
  any FBW1 envelope and padding. Use it for synthetic frame tests.

For a selective retry, add **--earlier first-capture.wav** to the listener
command. Supply up to seven previously recorded data WAVs in the same mode.
They are decoded before opening the new input. The listener waits for the
incoming burst to identify the same transfer and reach its own end time.
Conflicting frame bytes or a mismatched ID stop reassembly. The returned
receipt covers all valid frames across the matched captures.

## Use a selected input

Install Fireball's audio extra and inspect the input list. Replace index 3
with the current index for your receiver. Check the device name and channel
each time you reconnect it.

~~~sh
python -m hf_ai_modem.hfbench.record --list
python -m hf_ai_modem.hfbench.record --check --device 3 --rate 48000 --channel mono
python -m hf_ai_modem.hfbench.listen --device 3 --confirm --channel mono --mode sc256 --seconds 30 --reply-output station-reply.wav
~~~

The last command opens only the specified input, after validation. Use
**left** or **right** for one channel of a stereo interface. No default
device is selected. Start listening before the signal. Allow for both
leading and trailing silence. The timeout is 1–120 whole seconds. Audio is
consumed in 20 ms blocks. Ctrl+C cancels listening.

## Read the result

Output paths must be explicit new files in existing folders. The receipt
includes half a second of silence at each end. It acknowledges only valid
frames. Missing indices are zero based. Optional binary output is written
only when the whole transfer passes the content ID check.

| Exit | Meaning |
| --- | --- |
| 0 | Complete transfer. Receipt saved and requested binary verified. |
| 3 | Partial transfer with a receipt, or no usable burst. Inspect the reported paths. |
| 2 | Argument, driver, stream or file error. |
| 130 | Canceled. |

A partial receipt can request retries. An interrupted burst that ends
before its header-derived deadline produces no receipt. Silence, conflicting
transfers and input overflow or underflow also prevent a reply.

Append **--json** for the tag, frame counts, missing indices and file paths.
The field **reply_at_s** is the expected window end on the input sample
clock. **audio_s** measures consumed samples. **wall_s** includes listening,
decoding and writing. A file pipe can run faster than playback. None of
these timings measures two-way radio throughput.
