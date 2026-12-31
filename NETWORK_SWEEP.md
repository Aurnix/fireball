# Fireball Network sensitivity study

**All 256 simulated exchanges recovered the original bytes and confirmed delivery.** The 64 HF exchanges returned 768 destination receipts. The 192 wideband exchanges returned 192. No packet needed a retry. Each of the 16 settings used the same 16 pairs of channel seeds.

## HF Direct

Each exchange delivered 12 distinct short messages in one batch and 12 matching receipts in a return batch. The 427 bytes of text became 2,128 bytes of individual Network envelopes across both directions. The two compressed batches occupied 1,629 bytes at the modem input.

| SNR | MCS | Confirmed | Retries | Median airtime | Delivered text |
| ---: | ---: | ---: | ---: | ---: | ---: |
| +5 dB | 4 | 16/16 | 0 | 8.683 s | 393 bit/s |
| +10 dB | 6 | 16/16 | 0 | 5.633 s | 606 bit/s |
| +15 dB | 8 | 16/16 | 0 | 3.983 s | 858 bit/s |
| +20 dB | 10 | 16/16 | 0 | 3.483 s | 981 bit/s |

HF used 2.4 kHz Direct in simulated 48 kHz passband audio with additive white Gaussian noise (AWGN), SNR referenced to 2,500 Hz, variable combined bursts and compact link acknowledgments. The modeled 550 ms turnaround applied once to each packet exchange, totaling 1.1 seconds per trial. L4 was disabled.

## Wideband CP-OFDM

Each exchange delivered one pseudorandom 8 KiB file and a matching destination receipt. The forward envelope occupied 8,254 bytes and the receipt occupied 95 bytes. Each row below combines two channel settings with identical airtime and delivered rates.

| Profile | SNR | Modulation | AWGN | Three-tap multipath | Median airtime | Delivered file |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 1 MHz | +10 dB | QPSK | 16/16 | 16/16 | 76.925 ms | 106.49 kB/s |
| 1 MHz | +20 dB | 16-QAM | 16/16 | 16/16 | 27.200 ms | 301.18 kB/s |
| 1 MHz | +30 dB | 64-QAM | 16/16 | 16/16 | 17.000 ms | 481.88 kB/s |
| 2 MHz | +10 dB | QPSK | 16/16 | 16/16 | 38.463 ms | 212.99 kB/s |
| 2 MHz | +20 dB | 16-QAM | 16/16 | 16/16 | 13.600 ms | 602.35 kB/s |
| 2 MHz | +30 dB | 64-QAM | 16/16 | 16/16 | 8.500 ms | 963.76 kB/s |

Wideband used simulated complex IQ with automatic modulation and zero carrier offset. The multipath profile added fixed echoes at three and eight samples. All packets decoded on the first attempt, so equal packet lengths and modulation produced equal airtime for both channel models. The wideband adapter has no link acknowledgment, automatic retransmission or switching delay.

## How to read the results

Rates count original text or file bytes once, divided by simulated airtime through the return receipt. One kB is 1,000 bytes. CPU time, queueing and timeout waits are excluded. Within each setting, the minimum, median and maximum rate matched. The channel draws varied, while payloads, packet counts and modulation stayed fixed.

The study tested 16 paired draws per setting. Reusing the pairs supports direct comparison across settings and limits the number of independent draws. No live radio, moving multipath, unmodeled interference or real station hardware was tested. These results cannot establish field reliability.

## Reproduce

Install the Fireball checkout and run the following from its root.

```sh
python benchmarks/network_sweep.py --output network-sweep --trials 16
```

The script uses one process and requests one thread per BLAS and OpenMP runtime. It reuses the 38-case benchmark's synthetic traffic, temporary TEST1 and TEST2 stores, message and receipt IDs, and fixed clock. For trial index `i` from 0 to 15, the forward channel seed is `42 + 65536 × i`. The return channel seed adds `2³¹`. This keeps the low 16 bits used by the Direct packet token fixed at 42. All rows for a workload have identical outbound and return byte fingerprints.

- `sweep.json` includes raw rows, summaries, versions and assumptions.
- `sweep.csv` contains all attempted exchanges. `summary.csv` contains one row per setting.
- `forward_attempts` and `return_attempts` count actual packet attempts. `retries` counts extra attempts beyond the first for each packet.
- A failed exchange records `error` and `failed_leg`, contributes to the failure and retry counts, and earns no delivery rate. The command exits with status 1 after writing all rows if any trial failed.
