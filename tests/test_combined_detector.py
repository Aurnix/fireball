"""The combined burst watcher discovers geometry from the audio alone."""

import numpy as np
import pytest

from hf_ai_modem.arq import packet
from hf_ai_modem.arq.detector import StreamingPreambleDetector, expected_burst_len


def samples(dst, token, size):
    payload = np.random.default_rng(token).bytes(size)
    blocks = packet.plan_blocks(10, size)
    frame = packet.make_request("K6PGV", dst, token, 10, (blocks + 18) // 19, blocks=blocks)
    return np.pad(packet.encode_combined(frame, payload), 550), frame, payload


@pytest.mark.parametrize("chunk", [127, 384, 100000])
def test_stream_keeps_body_across_header_boundary_and_drains_multiple_packets(chunk):
    d = StreamingPreambleDetector()
    d.set_fast_control(True)
    d.set_combined_packets("N6DIV")
    foreign, _, _ = samples("N6XYZ", 10, 190)
    short, frame1, data1 = samples("N6DIV", 11, 190)
    long, frame2, data2 = samples("N6DIV", 12, 988)
    stream = np.concatenate([foreign, short, long])
    hits = [hit for i in range(0, len(stream), chunk) for hit in d.feed(stream[i:i+chunk])]
    assert [b.is_control for b in hits] == [True, False, True, False]
    for (header, body), frame, payload in [(hits[:2], frame1, data1), (hits[2:], frame2, data2)]:
        assert header.packet_header == frame and header.packet_header is body.packet_header
        assert header.sample_index == body.sample_index
        assert len(header.iq) == expected_burst_len(packet.COMBINED_PROFILE, 2)
        assert len(body.iq) == expected_burst_len(packet.COMBINED_PROFILE, 2 + packet.request_blocks(frame))
        np.testing.assert_array_equal(header.iq, body.iq[:len(header.iq)])
        assert packet.decode_combined_data(frame, body.iq) == payload


def test_bad_prefix_does_not_consume_the_next_transmission():
    d = StreamingPreambleDetector()
    d.set_combined_packets("N6DIV")
    bad, _, _ = samples("N6DIV", 11, 190)
    bad[1500:2600] = 0
    good, frame, _ = samples("N6DIV", 12, 190)
    assert [b.packet_header for b in d.feed(np.concatenate([bad, good]))] == [frame, frame]


def test_reset_abandons_incomplete_body_but_keeps_combined_listener():
    d = StreamingPreambleDetector()
    d.set_combined_packets("N6DIV")
    long, frame, _ = samples("N6DIV", 11, 988)
    assert [b.packet_header for b in d.feed(long[:3200])] == [frame]
    d.reset()
    good, frame, _ = samples("N6DIV", 12, 190)
    assert [b.packet_header for b in d.feed(good)] == [frame, frame]
