# Fireball HF bench measurements

**The 10 kbps goal was met in a strong, quiet skywave simulation.** The sustained rate counts original, uncompressed bytes confirmed by a decoded return waveform. No transmitter, microphone, sound card or real propagation path was used. These are experiments in the standalone HF bench protocol. They do not raise the speed of ordinary Fireball Network or Direct traffic.

All rates use decimal bit/s. One MiB is 1,048,576 bytes. The channel spans 300–3,000 Hz in audio. SNR is the nominal pre-fading value referenced to 2,500 Hz of noise. The [skywave model](HF_CHANNEL.md) has equal-power fading paths separated by 0.5 ms, each with a Gaussian 0.1 Hz Doppler spread. It adds passband shaping, amplifier nonlinearity, carrier offset with wander and clock error. The independent receiver sees PCM16 samples and the selected waveform. Its reverse BPSK OFDM receipt goes through the corresponding return path.

## Sustained file transfer

Each mode used the **same 38 distinct files** and channel seed 32015, with no channel or clock reset between files. Each transfer used 12 frames per turn, 550 ms total turnaround, up to three repair passes and a minimum eight seconds between copies of the same missing piece. No impulses were injected here. The duration threshold was 30,000 simulated seconds per mode. The last file ran to completion.

| +32 dB skywave | OFDM256 | SC256 |
| --- | ---: | ---: |
| Complete files | 38/38 | 38/38 |
| Files above 10 kbps | 38/38 | 38/38 |
| Continuous modeled time | 30,137.28 s | 30,145.36 s |
| Intact file throughput | **10,577 bit/s** | **10,574 bit/s** |
| Slowest file | 10,262 bit/s | 10,308 bit/s |
| Fastest file | 10,848 bit/s | 10,860 bit/s |
| Repeated data frames | 1,164 | 925 |
| Decoded / transmitted receipts | 1,925/1,925 | 2,090/2,090 |
| Additional repair wait | 19.02 s | 31.57 s |
| Late replies in the incremental timing model | 0 | 0 |
| If all simulator work is serialized with airtime | 9,985 bit/s | 9,887 bit/s |

[Per-file records](measurements/continuous.csv) include elapsed time, byte counts, identifiers, repairs and measured 99% audio bandwidth. These runs were accelerated on one computer. The 30,000-second threshold follows the duration scale `3000 / D` for a 0.1 Hz spread in [ITU-R F.1487, Annex 3, section 6](https://www.itu.int/rec/R-REC-F.1487-0-200005-I/en). This is an application throughput study with one long fading realization per mode. It does not establish standardized BER, availability or field reliability.

## Paced 1 MiB trials

The streaming listener took 20 ms of PCM at a time. The host actually waited through the transmissions, receipts, turnaround and repair delays. Each row is one run on a shared Windows computer, seed 42. The scheduled clock drives the channel. The wall clock also charges the host for producing waveforms, simulating propagation, processing audio, scheduling and verifying the result. Startup and initial test data generation are excluded. OS load affects the wall figures. Direct comparison with a different computer requires rerunning the test.

| Mode | SNR | Impulses/s | Frames/turn | Scheduled bit/s | Elapsed | Wall bit/s | Repeats | Delivered |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| OFDM256 | +32 | 0 | 12 | 10,381 | 834.67 s | **10,050** | 42 | Full |
| SC256 | +32 | 0 | 12 | 10,445 | 827.57 s | **10,136** | 33 | Full |
| OFDM256 | +35 | 0 | 12 | 11,043 | 782.07 s | **10,726** | 7 | Full |
| OFDM256 with repair | +32 | 2 | 12 | 10,223 | 850.37 s | **9,865** | 51 | Full |
| OFDM256 with repair | +32 | 2 | 24 | 10,696 | 809.06 s | **10,368** | 44 | Full |

The first three use the default zero minimum repair gap. The two noisy runs use an eight-second minimum gap and [receiver impulse suppression](HF_IMPULSE.md). The standard receiver in an accelerated run at +32 dB, two impulses/s and 12 frames per turn left three pieces unconfirmed despite 189 repeats. The repaired 12-frame run recovered 107 failed decodes and finished the file, but missed the wall-clock goal.

With 24 frames per turn the receiver recovered 120 failed decodes, including retransmissions. All 26 receipts arrived on time. Reply preparation took at most 177.18 ms against a 275 ms budget. The 784.29 s schedule comprised 760.54 s of data bursts, 14.30 s of turnaround and 9.45 s of replies. The host added another 24.77 s. The file matched byte for byte with 29.80 seconds to spare against the 838.86 s target. Changing the window changes when later frames encounter fades and impulses, so the improvement combines reduced switching with seven fewer repeats in this run.

A full 24-frame OFDM burst occupies **30.57 s** including guards, nearly double the 12-frame duration. On three further 1 MiB files with two impulses/s, seeds 31291–31293, repair on and the same timing settings, all six scheduled transfers completed. Pooled rates were 10,343 bit/s for 12 frames and 10,782 for 24. Spacing the replies more widely increases the uninterrupted transmit time and can increase feedback latency. This setting is for an experiment. Check the physical radio path independently.

The [individual file records](measurements/files.csv) also include scheduled trials and failures. A delivered piece contributes only its original length, excluding the 26-byte piece header, PHY overhead and final padding. A partly delivered file can show a high confirmed-byte rate but has **zero** completed-file rate. For example, OFDM256, +30 dB skywave, seed 42002 reached 10,281 confirmed bit/s yet left one 1,899-byte piece missing. Adding an eight-second minimum gap between copies let this case finish at 10,279 bit/s.

## Sweep across conditions

The [90-cell sweep](measurements/sweep.csv) used twelve seeds per cell, 27000–27011, with 60 full frames, 12 per window, 550 ms total turnaround and two retries. A synthetic frame uses its full data block. Different modes carry different byte counts. The 1,080 simulated transfers took 103,403.48 scheduled seconds. Repeating the sweep gave identical tags, confirmed bytes, retry counts, elapsed link time and scheduled rates. The host compute timings varied.

Each row shows complete deliveries, complete deliveries above 10 kbps, all confirmed bytes per total scheduled time, and whole transfers per that same time. Partial transfers earn zero bytes in the last column. These are batch trials. They process a complete receive window together and can exceed the 275 ms reply budget. The accelerated model still credits valid late replies. Use paced results for actual host timing.

| Mode | Channel | SNR | Full | Full above 10k | Confirmed bit/s | Intact bit/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| OFDM256 | Skywave | +30 | 11/12 | 6/12 | 9,867 | 9,070 |
| SC256 | Skywave | +30 | 12/12 | 8/12 | 9,907 | 9,907 |
| OFDM256 | Skywave | +32 | 11/12 | 8/12 | 10,527 | 9,663 |
| SC256 | Skywave | +32 | 12/12 | 10/12 | 10,680 | 10,680 |
| OFDM256 | Skywave | +35 | 12/12 | 12/12 | 11,087 | 11,087 |
| SC256 | Skywave | +35 | 12/12 | 12/12 | 11,065 | 11,065 |
| OFDM256 | Moderate | +32 | 9/12 | 9/12 | 10,303 | 7,760 |
| SC256 | Moderate | +32 | 12/12 | 12/12 | 10,652 | 10,652 |
| OFDM256 | Poor | +32 | 0/12 | 0/12 | 524 | 0 |
| SC256 | Poor | +32 | 9/12 | 2/12 | 9,813 | 7,391 |

**Impulse stress.** At +32 dB skywave with two randomly timed impulses per second, the original twelve OFDM256 trials improved from 7 to 10 complete transfers with repair. Intact-file throughput improved from 5,008 to 8,633 bit/s. Twelve additional paired seeds, 31291–31302, improved from 4/12 to 12/12 complete and 2,821 to 10,547 intact bit/s. See the [paired measurements](measurements/impulses.csv). These are different fades. Results from both seed sets matter. For an unreliable path, consider 64-QAM. On the +32 dB poor-fading path without impulses, SC64 delivered all twelve transfers at 7,145 bit/s.

Across the main sweep and long campaigns, maximum measured 99% audio width was 2,561 Hz including replies. No digital transmit samples reached the rails. The 99% statistic by itself does not establish a spectral mask or occupied RF bandwidth. Check the transmitting equipment separately. The [operator guide](HF_BENCH.md) describes capture, calibration and timing.

## Reproduce

The measurements used Python 3.12.10, NumPy 2.6.0 and SciPy 1.18.1. Run these in an installed Fireball checkout. Use fresh output names. The sweep used six workers. A single worker is better for local CPU time comparisons. Use the CLI's `--json` option for machine-readable results.

```sh
python benchmarks/hf_sustain.py --study --frames 60 --window 12 --turnaround-ms 550 --trials 12 --retries 2 --workers 6 --seed 27000 --output sweep
python benchmarks/hf_soak.py --mode ofdm256 --channel skywave --snr 32 --seed 32015 --seconds 30000 --min-retry-s 8 --output long-ofdm
python benchmarks/hf_soak.py --mode sc256 --channel skywave --snr 32 --seed 32015 --seconds 30000 --min-retry-s 8 --output long-sc
python benchmarks/hf_report.py sweep/sweep.json results.html --soak long-ofdm/summary.json --soak long-sc/summary.json
python -m hf_ai_modem.hfbench endurance --mode ofdm256 --channel skywave --snr 32 --kib 1024 --seed 42 --realtime --progress
python -m hf_ai_modem.hfbench endurance --mode ofdm256 --channel skywave --snr 32 --kib 1024 --seed 42 --window 24 --min-retry-s 8 --impulses-per-s 2 --impulse-repair --realtime --progress
```

Use `--endurance DIRECTORY` to include individual JSON reports or `--endurance FILE.json` for one. Use `--impulse-pair before/sweep.json after/sweep.json` for compatible [paired impulse sweeps](HF_IMPULSE.md). Both options can be repeated. The HTML report embeds its data and needs no network connection.
