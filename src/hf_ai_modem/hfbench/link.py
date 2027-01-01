"""Measured, bidirectional selective repeats and independent WAV tests.

The simulated path converts each TX and RX to PCM16 and decodes the received
samples. The only shared modem setting between endpoints is the selected
waveform. A successful receipt is a decoded waveform, never a local callback.
"""
from __future__ import annotations

import base64
from collections.abc import Callable
import time

import numpy as np

from . import AUDIO_FS, CENTER, FS, SCHEMA
from . import audio, binary, channel, frames as wire, live, ofdm

_TIMEOUT_MARGIN = .25


def _summary(operation: str, mode: str, start: float, levels: audio.Levels, seconds: float,
             key: tuple[bytes, int], receiver: wire.Receiver | None = None) -> dict:
    ident, count = key
    observations = receiver.observations if receiver else []
    accepted = len(receiver.groups.get(key, {})) if receiver and key not in receiver.invalid else 0

    def median(field):
        vals = [d[field] for d in observations if d[field] is not None]
        return float(np.median(vals)) if vals else None

    block = wire.size(mode)
    return dict(
        schema=SCHEMA, operation=operation, mode=mode, sample_rate_hz=AUDIO_FS,
        center_hz=CENTER, bandwidth_hz=2700, frame_bytes=block,
        frame_s=wire.codec(mode).samples(mode)/FS, frames=count,
        tag=ident.hex(), payload_bytes=block*count, recovered_frames=accepted,
        recovered_bytes=accepted*block, complete=count > 0 and accepted == count,
        seconds=seconds, observations=observations[:256], cfo_hz=median("cfo_hz"),
        evm_pct=median("evm_pct"), **levels.report(), cpu_s=time.perf_counter()-start,
        **(receiver.repair_stats() if receiver else {}),
    )


def generate(mode: str = "ofdm256", frames: int = 8, seed: int = 42, *,
             payload: bytes | None = None) -> dict:
    """Create an unacknowledged PCM reference with half-second bookends."""
    start = time.perf_counter()
    data, info = binary.prepare(mode, frames, seed, payload)
    frames = len(data)//wire.size(mode)
    tx = audio.to_pcm(wire.render(data, mode, list(range(frames)), guard=wire.WAV_GUARD))
    levels = audio.Levels()
    levels.add(tx)
    out = audio.wav_bytes(tx)
    return dict(**_summary("generate", mode, start, levels, len(tx)/AUDIO_FS,
                           (wire.tag(data), frames)), seed=seed, **info,
                wav_b64=base64.b64encode(out).decode("ascii"))


def _capture(raw: bytes, mode: str, start: float, *,
             impulse_repair: bool = False) -> tuple[dict, wire.Receiver]:
    channels, rate = audio.parse_wav(raw)
    candidates = []
    seen = set()
    rejected = set()
    for i, pcm in enumerate(channels.T):
        levels = audio.Levels(rate)
        levels.add(pcm)
        rx = wire.Receiver(mode, impulse_repair=impulse_repair)
        rx.ingest(audio.from_pcm(pcm, rate))
        seen.update(rx.groups)
        rejected.update(rx.invalid)
        report = _summary("analyze", mode, start, levels, len(pcm)/rate, rx.best(), rx)
        report.update(input_channel=i+1, input_rate_hz=rate)
        candidates.append((report, rx))
    best, chosen = max(candidates, key=lambda pair: (pair[0]["complete"], pair[0]["recovered_bytes"],
                                                     len(pair[0]["observations"]), pair[0]["rms_dbfs"]))
    best.update(transfer_count=len(seen), rejected_transfers=len(rejected))
    return best, chosen


def _wav64(iq: np.ndarray) -> str:
    return base64.b64encode(audio.wav_bytes(audio.to_pcm(iq))).decode("ascii")


def analyze(raw: bytes, mode: str = "ofdm256", *, earlier=(), include_file: bool = False,
            impulse_repair: bool = False) -> dict:
    """Find a verified transfer without source information. Reply only if unambiguous.

    Optional earlier captures of this same transfer allow a partial retry to
    complete the file. Input audio diagnostics always refer to the latest WAV.
    """
    start = time.perf_counter()
    result, chosen = _capture(raw, mode, start, impulse_repair=impulse_repair)
    key = chosen.best()
    result.update(reply_b64=None, prior_captures=0)
    for prior in earlier:
        if result["prior_captures"] >= 7:
            raise ValueError("Use at most seven earlier recordings")
        old, previous = _capture(prior, mode, start, impulse_repair=impulse_repair)
        if (old["transfer_count"] != 1 or old["rejected_transfers"] or previous.best() != key
                or result["transfer_count"] != 1 or result["rejected_transfers"]):
            raise ValueError("Recordings must contain a single matching transfer")
        for index, part in previous.groups[key].items():
            if chosen.groups[key].setdefault(index, part) != part:
                raise ValueError("Recordings disagree on the frame contents")
        result["prior_captures"] += 1
    if result["transfer_count"] == 1 and not result["rejected_transfers"] and key[1]:
        count = len(chosen.groups[key])
        if count == key[1]:
            if not chosen.verified(key):
                raise ValueError("Transfer digest failed")
            data = b"".join(chosen.groups[key][i] for i in range(count))
            contents, info = binary.extract(data, mode)
            result.update(info)
            if contents is not None and include_file:
                result["file_b64"] = base64.b64encode(contents).decode("ascii")
        result.update(complete=count == key[1], recovered_frames=count,
                      recovered_bytes=count*wire.size(mode),
                      reply_b64=_wav64(chosen.reply(key, guard=wire.WAV_GUARD)))
    result["cpu_s"] = time.perf_counter()-start
    return result


def receipt(raw: bytes, mode: str, frames: int, seed: int, *, payload: bytes | None = None) -> dict:
    """Match a return capture against this test and render only missing frames."""
    data, info = binary.prepare(mode, frames, seed, payload)
    frames = len(data)//wire.size(mode)
    ident = wire.tag(data)
    channels, rate = audio.parse_wav(raw)
    seen: set[int] = set()
    for pcm in channels.T:
        seen.update(wire.read_receipt(audio.from_pcm(pcm, rate), mode, ident, frames))
    missing = sorted(set(range(frames)) - seen)
    retry = None
    if missing and seen:
        retry = _wav64(wire.render(data, mode, missing, guard=wire.WAV_GUARD))
    return dict(schema=SCHEMA, operation="receipt", mode=mode, seed=seed, frames=frames,
                tag=ident.hex(), confirmed_frames=len(seen), confirmed_bytes=len(seen)*wire.size(mode),
                frame_bytes=wire.size(mode), complete=not missing, missing=missing, retry_b64=retry, **info)


def _path(iq: np.ndarray, profile: str, snr: float, seed: int, offset: float,
          levels: audio.Levels | None = None, impulses_per_s: float = 0., *,
          reverse: bool = False, times: dict | None = None, return_pcm: bool = False) -> np.ndarray:
    # DAC and ADC have independent fixed drive levels. The receive modem gets
    # no side channel for SNR, clock, timing, filter parameters or packet IDs.
    tic = time.perf_counter()
    pcm = audio.to_pcm(iq)
    if times is not None:
        times["dac"] = time.perf_counter() - tic
    if levels is not None:
        levels.add(pcm)
    baseband = audio.from_pcm(pcm) / audio.DRIVE
    power = float(np.mean(np.abs(baseband[wire.GUARD:-wire.GUARD])**2))
    if return_pcm:
        # Leave the simulated receiver on for 150 ms beyond the TX leg.
        # A stream listener must see header-derived timing while the noisy
        # ADC is still running. End of input is only a no-response timeout.
        baseband = np.pad(baseband, (0, 3*FS//20))
    faded = channel.apply(baseband, profile, snr, seed, start_s=offset, reverse=reverse, burst_capture=True,
                          reference_power=power, impulses_per_s=impulses_per_s)
    received = audio.to_pcm(faded, gain=.08)
    if return_pcm:
        return received
    tic = time.perf_counter()
    rx = audio.from_pcm(received)
    if times is not None:
        times["adc"] = time.perf_counter() - tic
    return rx


def trial(mode: str = "ofdm256", frames: int = 24, seed: int = 42, *,
          channel: str = "stable", snr_db: float = 32, window: int = 8,
          turnaround_ms: int = 550, retries: int = 1, impulses_per_s: float = 0.,
          impulse_repair: bool = False) -> dict:
    """One transfer, one clock including guards, both directions, losses and retries."""
    data = wire.source(mode, frames, seed)
    return exchange(data, mode, seed, channel=channel, snr_db=snr_db, window=window,
                    turnaround_ms=turnaround_ms, retries=retries, impulses_per_s=impulses_per_s,
                    impulse_repair=impulse_repair)[0]


def exchange(data: bytes, mode: str, seed: int, *, channel: str, snr_db: float, window: int,
             turnaround_ms: int, retries: int, impulses_per_s: float, start_s: float = 0.,
             clock: live.Clock | None = None, impulse_repair: bool = False,
             on_turn: Callable[[int, set[int], float], None] | None = None
             ) -> tuple[dict, dict[int, bytes]]:
    """Transfer exact-size frames. Return only pieces confirmed by a matching ACK."""
    start = time.perf_counter()
    slept = clock.waited if clock else 0.
    block = wire.size(mode)
    frames, remainder = divmod(len(data), block)
    if remainder or not 1 <= frames <= wire.MAX_FRAMES:
        raise ValueError("Expected 1–64 complete data frames")
    max_window = wire.MAX_STREAM_WINDOW if clock is not None else 12
    if (type(window) is not int or not 1 <= window <= max_window
            or type(turnaround_ms) is not int or not 0 <= turnaround_ms <= 3000
            or type(retries) is not int or not 0 <= retries <= 3
            or type(seed) is not int or not 0 <= seed < 2**31 or not 0 <= start_s < 1e9
            or not 0 <= snr_db <= 45 or not 0 <= impulses_per_s <= 50):
        raise ValueError(f"Expected 1–{max_window} frames per window, 0–3000 ms, 0–3 retries, "
                         "0–45 dB SNR and 0–50 impulses/s")
    transfer = wire.tag(data)
    key = transfer, frames
    receiver = wire.Receiver(mode, impulse_repair=impulse_repair)
    levels = audio.Levels()
    reply_levels = audio.Levels()
    rounds = []
    confirmed: set[int] = set()
    sent: set[int] = set()
    attempts = [0] * frames
    ack_attempts = expired = 0
    elapsed = data_s = ack_s = turn_s = timeout_s = 0.
    tx_cpu = rx_cpu = feedback_cpu = 0.
    max_tx_ratio = max_rx_ratio = 0.
    max_response = max_sync_error = overruns = 0.
    ack_budget = (ofdm.samples("ack") + 2*wire.GUARD) / FS
    # Send fresh frames first. On the next pass retry only gaps in the bitmap.
    queue = list(range(frames))
    while queue:
        group, queue = queue[:window], queue[window:]
        for seq in group:
            attempts[seq] += 1
            sent.add(seq)
        prev_count = len(receiver.groups.get(key, {}))
        tic = time.perf_counter()
        tx = wire.render(data, mode, group)
        duration = len(tx)/FS
        tx_time = time.perf_counter() - tic
        latency = {}
        rx = _path(tx, channel, snr_db, seed, start_s+elapsed, levels, impulses_per_s,
                   times=latency, return_pcm=clock is not None)
        tx_time += latency["dac"]
        tx_cpu += tx_time
        max_tx_ratio = max(max_tx_ratio, tx_time/duration)
        anchor = time.perf_counter()
        if clock:
            active, rx_time, tail = live.receive(rx, receiver, start_s+elapsed, clock, anchor)
        else:
            active = receiver.ingest(rx, start_s+elapsed)
            rx_time = tail = time.perf_counter()-anchor + latency["adc"]
        rx_cpu += rx_time
        max_rx_ratio = max(max_rx_ratio, rx_time/duration)
        received = len(receiver.groups.get(key, {})) - prev_count

        turn = turnaround_ms/1000
        ack_time = response = 0.
        extra = 0.
        missed = False
        seen = set()
        if active is not None:
            # The RX schedules from in-band timing. Allow the quiet tail to
            # cover a clock lead, and charge any additional receive delay to
            # the data leg. Never shorten nominal airtime on a clock lead.
            predicted = receiver.reply_after_sample / FS
            max_sync_error = max(max_sync_error, abs(predicted-duration))
            duration = max(duration, predicted)
            tic = time.perf_counter()
            reply = receiver.reply(active)
            tx_ack = time.perf_counter()-tic
            ack_time = len(reply)/FS
            ack_attempts += 1
            # Reciprocal fading, opposite oscillator errors, independent noise.
            back = _path(reply, channel, snr_db, seed, start_s + elapsed + duration + turn/2,
                         levels=reply_levels, impulses_per_s=impulses_per_s, reverse=True, times=latency)
            response = tail + tx_ack + latency["dac"]
            max_response = max(max_response, response)
            overruns += max(0., response - turn/2)
            if clock:
                clock.until(anchor + duration + turn/2)
                if clock.realtime:
                    sent_at = time.perf_counter()
                    extra = max(0., sent_at - (anchor + duration + turn/2))
                    reply_end = sent_at + ack_time
                    # A reply arriving after the sender's receive window
                    # cannot acknowledge a transfer in the wall-clock test.
                    # Bill the actual late burst and the timeout margin.
                    missed = reply_end > anchor + duration + turn + ack_budget + _TIMEOUT_MARGIN
                    expired += int(missed)
                    clock.until(reply_end)
            tic = time.perf_counter()
            seen = wire.read_receipt(back, mode, transfer, frames)
            feedback_cpu += time.perf_counter()-tic + tx_ack + latency["adc"] + latency["dac"]
            if missed or seen - sent:
                seen.clear()
        # Even when no peer answers, charge a full window for the expected
        # feedback plus a timeout margin. A garbled reply also costs the margin.
        wait = 0. if seen else ack_budget - ack_time + _TIMEOUT_MARGIN
        newly_confirmed = seen - confirmed
        confirmed.update(seen)
        queue.extend(i for i in group if attempts[i] <= retries)
        queue = [i for i in queue if i not in confirmed]
        cost = duration + turn + ack_time + wait
        if clock:
            # Preserve the second half-switch even if ACK preparation ran
            # late. Extra host time belongs to the measured wall-clock rate.
            clock.until(anchor + cost + extra)
        rounds.append(dict(attempts=len(group), indices=group, received=received, confirmed=len(newly_confirmed),
                           ack=bool(seen), expired=missed, seconds=cost, tx_s=duration, reply_s=ack_time,
                           timeout_s=wait, rx_compute_s=rx_time, reply_compute_s=response))
        elapsed += cost
        data_s += duration
        ack_s += ack_time
        turn_s += turn
        timeout_s += wait
        if on_turn is not None:
            on_turn(len(group), newly_confirmed, elapsed)

    # Ground truth is used only now, after all feedback decisions. Never count
    # a duplicate, undetected error or simulated acknowledgment as payload.
    recovered = receiver.groups.get(key, {})
    if (key in receiver.invalid or set(confirmed) - recovered.keys()
            or any(piece != data[i*block:(i+1)*block] for i, piece in recovered.items())):
        raise RuntimeError("Received data and over-the-air receipt did not agree")
    summary = _summary("trial", mode, start, levels, elapsed, key, receiver)
    if clock:
        summary["cpu_s"] -= clock.waited - slept
    feedback = reply_levels.report() if reply_levels.samples else {}
    delivered = block * len(confirmed)
    summary.update(
        channel=channel, snr_db=snr_db, seed=seed, window=window, turnaround_ms=turnaround_ms,
        retries=retries, impulses_per_s=impulses_per_s, attempts=sum(attempts),
        retry_frames=sum(attempts) - frames, confirmed_frames=len(confirmed),
        confirmed_bytes=delivered, complete=len(confirmed) == frames, data_s=data_s,
        ack_s=ack_s, turn_s=turn_s, timeout_s=timeout_s, ack_attempts=ack_attempts,
        ack_ok=sum(r["ack"] for r in rounds), goodput_bps=8*delivered/elapsed,
        completed_bps=8*delivered/elapsed if len(confirmed) == frames else 0.,
        tx_compute_s=tx_cpu, rx_compute_s=rx_cpu, feedback_compute_s=feedback_cpu,
        slowest_tx_ratio=max_tx_ratio, slowest_rx_ratio=max_rx_ratio,
        reply_budget_ms=turnaround_ms/2, worst_reply_ms=1000*max_response,
        response_overrun_s=overruns, max_sync_error_ms=1000*max_sync_error,
        reply_occupied_99_hz=feedback.get("occupied_99_hz"),
        reply_peak_dbfs=feedback.get("peak_dbfs"), reply_clip_pct=feedback.get("clip_pct"),
        reply_outside_db=feedback.get("outside_db"),
        adjusted_bps=8*delivered/(elapsed+overruns), expired_replies=expired,
        timeout_risks=sum(r["reply_compute_s"] > turnaround_ms/1000+_TIMEOUT_MARGIN for r in rounds),
        late_replies=sum(r["reply_compute_s"] > turnaround_ms/2000 for r in rounds),
        serial_bps=8*delivered/(elapsed + summary["cpu_s"]), rounds=rounds,
    )
    return summary, {i: recovered[i] for i in sorted(confirmed)}
