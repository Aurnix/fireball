# OFDM256 impulse repair

Use `--impulse-repair` to retry failed OFDM256 frames when the received
signal contains evidence of a short broadband disturbance. It is off by
default. It changes only receive processing. The transmitter, frame format,
pilot layout, ACK and retry policy stay the same.

```sh
python -m hf_ai_modem.hfbench analyze --mode ofdm256 --input capture.wav --impulse-repair
python -m hf_ai_modem.hfbench trial --mode ofdm256 --channel skywave --snr 32 --frames 60 --window 12 --retries 2 --impulses-per-s 2 --impulse-repair
```

`--impulses-per-s` adds interference to the simulator independently of this
receiver option. A recording needs no interference, channel, clock or SNR
parameters. Compare both receivers on the same WAV. The repair count records
frames recovered on the second decode. Use confirmed payload bytes to measure
delivery, since even a recovered frame can lose its return receipt.

## What the receiver does

1. Acquire normally and run the standard channel estimator and decoder.
   Keep every CRC-valid result unchanged. Consider a second pass only on
   failed, fully captured OFDM256 frames.
2. Compare the eight known pilots with neighboring symbols after removing
   the common phase slope. Add measurements from the unused center bin and
   three bins beyond each occupied edge. These additional observations help
   distinguish delays that look similar on evenly spaced pilots.
3. Fit the phase ramp of a short impulse at quarter-sample delay increments.
   Compare its amplitude to the median residual level and its explained
   energy to the observed error. For the known training symbols, project
   away the smooth channel response before fitting the transient.
4. If the fit is convincing, subtract at most one transient per symbol,
   refine the carrier estimate and repeat the usual decoding and CRC checks.
   Retain the first failure if this attempt also fails.

The thresholds are empirical. A clipped waveform peak can also look like a
short transient, so the option may recover a frame even without added pulses.
The extra search costs CPU on failed frames. Long noise bursts, multiple
overlapping impulses, severe multipath and lost synchronization can defeat
this approach. Recheck response deadlines on the intended host.

## Reproduce the comparison

Use separate output directories. Both commands use the same 12 seeds
and 550 ms turnaround. The [Skywave channel model](HF_CHANNEL.md) combines
two independently fading paths and radio impairments. Its noise reference
bandwidth is 2,500 Hz.

```sh
python benchmarks/hf_sustain.py --output baseline --case ofdm256:skywave:32 --seed 27000 --frames 60 --window 12 --trials 12 --retries 2 --impulses-per-s 2
python benchmarks/hf_sustain.py --output repaired --case ofdm256:skywave:32 --seed 27000 --frames 60 --window 12 --trials 12 --retries 2 --impulses-per-s 2 --impulse-repair
```

The following are simulation results at +32 dB and two impulses per second.
Both rates divide by the full scheduled time, including failed transfers.
Confirmed counts all acknowledged user bytes. Intact counts only bytes in
fully delivered transfers.

| Seeds | Receiver | Confirmed bit/s | Intact bit/s | Complete | Complete above 10 kbps | Repeated frames |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 27000–27011 | Standard | 8,454 | 5,008 | 7/12 | 0/12 | 227 |
| 27000–27011 | Repair enabled | 10,330 | 8,633 | 10/12 | 7/12 | 62 |
| 8310–8313 | Standard | 8,196 | 4,150 | 2/4 | 0/4 | 86 |
| 8310–8313 | Repair enabled | 10,391 | 10,391 | 4/4 | 4/4 | 21 |

On the test host every run in the first comparison exceeded the 275 ms
reply budget at least once in batch decoding. The scheduled rates exclude
such overruns. For comparison the standard OFDM64 receiver completed all
12 transfers on those seeds at 7,842 confirmed bit/s under the same
simulated conditions, with a smaller payload per frame.

The second seed range was held out for a separate check. On the same four
seeds with no added impulses both receivers completed every transfer,
with 17 total repeats for standard and 16 with repair. On the disturbed
`poor` profile at +32 dB with two impulses per second, neither receiver
completed any of three shorter 24-frame transfers on seeds 8310–8312.
These are limited software trials. Field performance remains unmeasured.
