"""One Direct packet per nonempty Sync turn, with persistent prefix feedback."""
import base64
import random

import pytest

from hf_ai_modem.network import bundle
from hf_ai_modem.network.airtime import packet_budget
from hf_ai_modem.network.resume import progress, resume
from hf_ai_modem.network.store import Store


def _pair(root, **kwargs):
    return Store.at(root, "ALICE", **kwargs), Store.at(root, "BOB", **kwargs)


def _file(a, b, n=49152):
    payload = random.Random(42).randbytes(n)
    msg = a.queue(dict(kind="mail", to=b.call, files=[
        dict(name="weather.bin", data=base64.b64encode(payload).decode())]))
    return msg, payload


def _identity(data, sender, peer):
    info = bundle.inspect_bundle(data)
    assert (info["sender"], info["recipient"]) == (sender, peer)
    assert info["records"]
    return data, dict(verified=True, seconds=1.25, attempts=2, chunks=1,
                      wire_bytes=len(data), transport_bytes=len(data))


def _unexpected(*args):
    pytest.fail("Unexpected modem traffic")


def test_large_mail_with_restarts_and_no_repeated_traffic(tmp_path):
    a, b = _pair(tmp_path)
    msg, payload = _file(a, b)
    observed = []

    def transmit(data, sender, peer):
        assert len(data) <= packet_budget(20)
        # A second writer on each station must succeed during a modem turn.
        for store in a, b:
            with store.transaction() as db:
                db.execute("UPDATE station SET relay=relay")
        observed.append((sender, peer, len(data)))
        return _identity(data, sender, peer)

    for i in range(6):
        a, b = _pair(tmp_path)
        report = resume(a, b, transport=transmit)
        assert report["rounds"] == 2
        assert report["attempts"] == 2 * report["chunks"]
        assert report["seconds"] == 1.25 * report["chunks"]
        assert not report["errors"] and report["more"] == (i < 5)
        if i < 5:
            assert not b.snapshot()["messages"]
            assert not report["sent"] and not report["receipts"] and not report["acked"]
            expected = dict(files=1, bytes=9672 * (i + 1), total=msg["wire_bytes"])
            assert report["outgoing"] == progress(b, "alice")["incoming"] == expected
        else:
            assert report["sent"] == report["receipts"] == 1 and report["acked"] == 2
            assert not report["outgoing"]["bytes"]
    assert len(observed) == 23 and sum(n for _, _, n in observed) == 51660
    assert b.attachment(msg["id"], 0).data == payload
    assert a.snapshot()["messages"][0]["status"] == "delivered"
    revision = a.snapshot()["revision"]
    idle = resume(*_pair(tmp_path), transport=_unexpected)
    assert not idle["chunks"] and not idle["rounds"] and not idle["more"]
    assert revision == a.snapshot()["revision"]


def test_real_passband_packet_and_return_receipt(tmp_path):
    from hf_ai_modem.network.radio import loopback
    a, b = _pair(tmp_path)
    a.queue(dict(kind="dm", to=b.call, body="Skywave check-in"))
    report = resume(a, b, transport=loopback)
    assert report["mcs"] == 10 and not report["more"] and not report["errors"]
    assert report["attempts"] == report["chunks"] == 3
    assert report["seconds"] == pytest.approx(3.45)  # the ACK + receipt bundle needs six blocks
    assert report["sent"] == report["receipts"] == 1 and report["acked"] == 2
    assert a.snapshot()["messages"][0]["status"] == "delivered"


def test_bidirectional_and_changing_link_budget(tmp_path):
    a, b = _pair(tmp_path)
    out, data1 = _file(a, b, 9800)
    incoming, data2 = _file(b, a, 13100)
    for snr in (5, 10, 15, 20, 20, 20, 20):
        packets = []

        def transmit(raw, src, dst):
            packets.append(len(raw))
            return _identity(raw, src, dst)

        report = resume(*_pair(tmp_path), transport=transmit, snr_db=snr, rounds=1)
        assert not report["errors"] and report["packet_bytes"] == packet_budget(snr)
        assert 1 <= len(packets) <= 2 and max(packets) <= report["packet_bytes"]
        assert sum(packets) == report["transport_bytes"]
        if snr == 5:
            assert report["incoming"]["files"] == report["outgoing"]["files"] == 1
            assert report["incoming"]["total"] == incoming["wire_bytes"]
            assert report["outgoing"]["total"] == out["wire_bytes"]
            assert report["outgoing"]["bytes"] == packet_budget(5) - 99
        if not report["more"]:
            break
    assert not report["more"]
    assert b.attachment(out["id"], 0).data == data1
    assert a.attachment(incoming["id"], 0).data == data2
    assert not resume(a, b, transport=_unexpected)["more"]


@pytest.mark.parametrize("problem", ["lost", "corrupt", "unverified", "wrong-budget", "fragments"])
def test_bad_turn_does_not_advance_confirmed_prefix(tmp_path, problem):
    a, b = _pair(tmp_path)
    msg, data = _file(a, b, 11000)
    prior = resume(a, b, transport=_identity, rounds=1)
    assert prior["outgoing"]["bytes"] == 4836

    def broken(raw, sender, peer):
        if problem == "lost":
            raise TimeoutError("No ACK")
        if problem == "corrupt":
            return raw[:-1], {}
        return raw, {"unverified": {"verified": False}, "wrong-budget": {"snr_db": 15},
                     "fragments": {"chunks": 2}}[problem]

    result = resume(a, b, transport=broken)
    assert result["errors"] and result["more"] and not result["sent"]
    assert progress(b, a.call)["incoming"] == prior["outgoing"] == result["outgoing"]
    assert not b.snapshot()["messages"]
    assert not resume(*_pair(tmp_path), transport=_identity, rounds=4)["more"]
    assert b.attachment(msg["id"], 0).data == data


def test_lost_ack_replays_only_unconfirmed_range(tmp_path):
    a, b = _pair(tmp_path)
    msg, data = _file(a, b, 14300)
    ranges = []

    def lose(raw, sender, peer):
        if sender == a.call:
            ranges.append(bundle._parse(raw)[2][0].offset)
        elif len(ranges) == 2:
            raise OSError("Lost reverse packet")
        return _identity(raw, sender, peer)

    failed = resume(a, b, transport=lose)
    assert failed["errors"] and failed["outgoing"]["bytes"] == 4836
    assert progress(b, a.call)["incoming"]["bytes"] == 9672
    retried = resume(*_pair(tmp_path), transport=lose, rounds=4)
    assert not retried["more"] and retried["duplicates"] == 1
    assert ranges[:4] == [0, 4836, 4836, 9672]
    assert b.attachment(msg["id"], 0).data == data


def test_unfinished_and_failed_final_ack_keeps_more_true(tmp_path):
    a, b = _pair(tmp_path)
    a.queue(dict(kind="dm", to=b.call, body="Are you there?"))
    first = resume(a, b, transport=_identity, rounds=1)
    assert first["receipts"] == first["acked"] == 1 and first["more"]
    failed = resume(a, b, transport=lambda data, *_: (b"", {}))
    assert failed["errors"] and failed["more"]
    last = resume(a, b, transport=_identity)
    assert not last["more"] and last["chunks"] == last["acked"] == 1
    assert last["wire_bytes"] == 0 and last["transport_bytes"] == 99
    resume(a, b, transport=_unexpected)


def test_multihop_counts_and_shared_topics(tmp_path):
    a, b = _pair(tmp_path)
    hub = Store.at(tmp_path, "HUB")
    a.configure(destination=b.call, via=hub.call)
    a.queue(dict(kind="mail", to=b.call, body="Relay"))
    assert resume(a, hub, transport=_identity)["errors"]
    hub.configure(relay=True)
    private = "field/weather"
    a.topic(private, join=True)
    a.queue(dict(kind="post", topic=private, body="Private post"))
    a.queue(dict(kind="post", topic="skywave/general", body="Shared post"))
    sent = resume(a, hub, transport=_identity)
    assert sent["sent"] == 2 and sent["relayed"] == 1 and not sent["more"]
    assert [m["body"] for m in hub.snapshot()["messages"]] == ["Shared post"]
    reply = resume(hub, b, transport=_identity)
    assert reply["sent"] == 2 and reply["receipts"] == 1
    assert reply["relayed"] == reply["received"] == 0
    assert resume(a, hub, transport=_identity)["receipts"] == 1
    assert a.snapshot()["messages"][0]["status"] == "delivered"
    assert not any(m["topic"] == private for m in b.snapshot()["messages"])


def test_progress_is_peer_scoped_and_expires_without_writing(tmp_path):
    clock = [1800000000]
    a, b = _pair(tmp_path, clock=lambda: clock[0])
    m, _ = _file(a, b, 15000)
    resume(a, b, transport=_identity, rounds=1)
    assert progress(a, "bob")["outgoing"]["bytes"] == 4836
    assert not progress(a, "OTHER")["outgoing"]["bytes"]
    clock[0] = m["expires"]
    assert not progress(a, "BOB")["outgoing"]["bytes"]
    assert not progress(b, "ALICE")["incoming"]["bytes"]
    with a.transaction(write=False) as db:
        assert db.execute("SELECT count(*) FROM bundle_tx").fetchone()[0] == 1
    assert not resume(a, b, transport=_unexpected)["more"]


def test_reverse_only_and_no_local_fallback(tmp_path):
    a, b = _pair(tmp_path)
    b.queue(dict(kind="dm", to=a.call, body="reverse"))
    for bad in [dict(rounds=0), dict(rounds=5), dict(rounds=True),
                dict(snr_db=30), dict(turnaround_ms=-1)]:
        with pytest.raises(ValueError):
            resume(a, b, transport=_unexpected, **bad)
    with pytest.raises(ValueError):
        resume(a, a, transport=_unexpected)
    with pytest.raises(ValueError):
        resume(a, b, transport=None)
    with pytest.raises(ValueError):
        progress(a, a.call)
    assert not a.snapshot()["messages"]
    report = resume(a, b, transport=_identity)
    assert report["received"] == report["receipts"] == 1
    assert report["chunks"] == 3 and not report["more"]
