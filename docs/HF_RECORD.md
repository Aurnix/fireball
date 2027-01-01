# Capture a receive-only HF test

Use this optional command to record one selected input into a **new, local
mono PCM16 WAV**. It never opens an output stream, controls PTT, keys a
radio, starts a network service or uploads audio. The simulation, reference
generator and analyzer work without an audio device.

## Before opening an input

If you already have a 44.1 or 48 kHz PCM16 recording, skip to **Analyze**.
For an input device, install the audio extra in your Fireball environment.

```sh
python -m pip install -e ".[audio]"
python -m hf_ai_modem.hfbench.record --list
```

The list shows each input's index, host API, channel count and default
sample rate. Use the index for the receiver's audio interface. Device
numbers can change after reconnecting a cable or rebooting. Confirm the
name and host every time, especially when the computer has a microphone.

The examples below assume input **3**. Replace that number after listing.

```sh
python -m hf_ai_modem.hfbench.record --check --device 3 --channel mono --rate 48000
```

The driver checks the requested PCM format without starting a stream.
This cannot verify the physical cable, input signal, available level or drift.
If the driver rejects the format, try `--rate 44100` or choose the correct
channel mode. The [sounddevice driver checks](https://python-sounddevice.readthedocs.io/en/latest/api/checking-hardware.html)
depend on PortAudio and the host's drivers.

| Selection | Driver input | Saved WAV |
| --- | --- | --- |
| `--channel mono` (default) | One input channel | Single channel as supplied by the driver |
| `--channel left` | Two input channels | First only |
| `--channel right` | Two input channels | Second only |

The two stereo selections keep the channels separate. Use the side carrying
the receiver audio. An I/Q pair requires a separate demodulator to produce
SSB audio. The bench uses a 1,650 Hz audio center and a nominal 300–3,000 Hz
passband.

## Record

```sh
python -m hf_ai_modem.hfbench.record --record --confirm --device 3 --seconds 20 --channel mono --rate 48000 --output received.wav
```

Both `--record` and `--confirm` are mandatory. Capture starts immediately
after the driver and path checks. Choose 1–120 whole seconds. Include quiet
time before and after the test signal. A 120-second 48 kHz file occupies
11,520,044 bytes, within the bench's 16 MiB limit.

The input stream closes before analysis and saving. Ctrl+C during capture
cancels it. Existing files are never replaced. A stalled input is given
five seconds beyond the requested duration to finish. A partial stream
does not produce a recording.

## Analyze

Choose the mode used to generate the original reference. The analyzer
finds its own synchronization and recovers the content identifier.

```sh
python -m hf_ai_modem.hfbench analyze --mode ofdm256 --input received.wav
```

Compare the recovered frame count and content ID with the sender's
`generate` report. A complete one-way recording provides no evidence of
receiver-to-sender acknowledgments, switching time or sustained two-way rate.

## Interpret the recorder report

* **Peak and RMS** are digital levels relative to full scale, with a −120 dBFS
  display floor. Leave several dB of headroom. Check peaks below −30 dBFS
  during a known test signal and peaks above −3 dBFS before repeating.
  Room at the ADC does not rule out clipping earlier in the receiver.
* **Full-scale samples** reached either integer rail. Reduce receive gain
  and repeat. Digital silence usually warrants checking input selection.
* **Overflow or underflow blocks** count driver callbacks with the corresponding
  [PortAudio flags](https://python-sounddevice.readthedocs.io/en/latest/api/misc.html#sounddevice.CallbackFlags).
  A flag cannot reveal the number of missing samples. A disrupted capture
  is useful for diagnosis only. Close competing audio applications or lower
  CPU load and repeat before measuring throughput.

Append `--json` for structured output. Exit code 0 means the operation
completed without a hard quality flag. Code 2 indicates bad arguments,
driver or file errors, code 3 means a file was saved with overflow,
underflow, full-scale samples or digital silence, and 130 indicates cancellation.
Always inspect `guidance`, including on exit 0. No check establishes RF
compliance or over-the-air link reliability.
