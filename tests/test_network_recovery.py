"""Recovery across interrupted Sync, local batch and changing relay routes."""

import base64
from dataclasses import replace
import random

import pytest

from hf_ai_modem.network import bundle, server, wire
from hf_ai_modem.network.batch import sync_batch
from hf_ai_modem.network.bundle import export_bundle, import_bundle
from hf_ai_modem.network.exchange import offers, receive, sync
from hf_ai_modem.network.resume import progress, resume
from hf_ai_modem.network.store import Store


@pytest.fixture()
def stations(tmp_path):
    return tuple(Store.at(tmp_path, call, clock=lambda: 1_900_000_000) for call in "ABCDX")


def _mail(source, destination, **extra):
    return source.queue(dict(kind="mail", to=destination.call, subject="Check-in", body="Safe.", **extra))


def test_public_post_counts_only_neighbors_that_confirmed_it(stations):
    a, b, c, d, _ = stations
    topic = "skywave/general"
    a.queue(dict(kind="post", topic=topic, body="Field check-in"))
    raw = export_bundle(a, b.call, topics=[topic])
    import_bundle(b, raw)
    assert "handoff" not in a.snapshot()["messages"][0]
    assert "handoff" not in b.snapshot()["messages"][0]
    back = export_bundle(b, a.call)
    for _ in range(2):
        import_bundle(a, back, link="file")
    post = a.snapshot()["messages"][0]
    assert post["handoff"] == dict(count=1, peer=b.call, link="file", at=a.now())
    assert post["status"] == "published" and not post["delivered_at"]
    sync_batch(a, c, transport=lambda raw, *_: (raw, {}), link="hf")
    assert a.snapshot()["messages"][0]["handoff"] == dict(count=2, peer=c.call, link="hf", at=a.now())
    assert "handoff" not in c.snapshot()["messages"][0]
    sync(a, d)
    sync(a, d)
    assert a.snapshot()["messages"][0]["handoff"] == dict(count=3, peer=d.call, link="local", at=a.now())


def test_handoff_to_node_is_distinct_from_delivery(stations):
    a, b, c, *_ = stations
    a.configure(destination=c.call, via=b.call)
    b.configure(relay=True)
    _mail(a, c)
    sync(a, b)
    sent = a.snapshot()["messages"][0]
    assert sent["status"] == "forwarded" and "arrival" not in sent
    assert sent["handoff"] == dict(count=1, peer=b.call, link="local", at=a.now())
    sync(b, c)
    sync(a, b, transport=lambda raw, *_: (raw, {}), link="hf")
    completed = a.snapshot()["messages"][0]
    assert completed["handoff"] == sent["handoff"]
    assert completed["arrival"]["link"] == "hf" and completed["status"] == "delivered"
    assert "handoff" not in c.snapshot()["messages"][0]


def _status(store):
    item, = store.snapshot()["messages"]
    return item["status"]


def _link(a, b):
    result = sync_batch(a, b)
    assert not result["errors"]
    return result


def test_batch_completion_releases_partial_file_reservation(stations):
    a, b, *_ = stations
    raw = random.Random(7).randbytes(4000)
    msg = _mail(a, b, files=[{"name": "report.bin", "data": base64.b64encode(raw).decode()}])
    part = export_bundle(a, b.call, max_bytes=1024)
    assert import_bundle(b, part)["partial_files"] == 1
    _link(a, b)
    assert _status(a) == "delivered"
    assert b.attachment(msg["id"], 0).data == raw
    progress = import_bundle(b, export_bundle(a, b.call))
    assert progress["partial_files"] == progress["partial_bytes"] == progress["partial_total_bytes"] == 0
    # A copy still in a courier folder can arrive after the batch completed.
    replay = import_bundle(b, part)
    assert not replay["errors"] and not replay["partial_files"]
    assert _status(b) == "received"


def test_last_link_is_local_metadata_only_and_survives_duplicate_receipts(stations):
    a, relay, c, *_ = stations
    relay.configure(relay=True)
    a.configure(destination=c.call, via=relay.call)
    msg = _mail(a, c)
    outgoing = next(offers(a, relay.call))
    assert not msg.get("arrival")
    _link(a, relay)
    assert not a.snapshot()["messages"][0].get("arrival")
    assert import_bundle(c, export_bundle(relay, c.call))["received"] == 1
    dest = c.snapshot()["messages"][0]
    assert dest["arrival"] == {"link":"file","peer":relay.call,"at":c.now()}
    assert dest["hops"] == [relay.call]
    assert import_bundle(relay, export_bundle(c, relay.call))["relayed"] == 1
    proof = next(offers(relay, a.call))
    _link(relay, a)
    sent = a.snapshot()["messages"][0]
    assert sent["arrival"] == {"link":"local","peer":relay.call,"at":a.now()}
    assert sent["wire_bytes"] == len(outgoing.raw) and sent["status"] == "delivered"
    a.clock = lambda: 1900000123
    assert receive(a, proof.raw, relay.call, link="file") == "duplicate"
    assert a.snapshot()["messages"][0] == sent


def test_late_file_ack_cannot_cancel_retry_after_batch_handoff(stations):
    a, first, dest, second, _ = stations
    first.configure(relay=True)
    second.configure(relay=True)
    a.configure(destination=dest.call, via=first.call)
    msg = _mail(a, dest, hop_limit=1)
    assert import_bundle(first, export_bundle(a, first.call))["relayed"] == 1
    delayed = export_bundle(first, a.call)
    _link(a, first)
    assert _status(a) == "forwarded"
    a.configure(destination=dest.call, via=second.call)
    a.retry(msg["id"])
    assert not import_bundle(a, delayed)["acked"]
    assert _status(a) == "queued"
    assert [item.id for item in offers(a, second.call)] == [msg["id"]]


def test_partial_can_finish_after_receiver_commit_without_sender_handoff(stations):
    sender, relay, destination, *_ = stations
    relay.configure(relay=True)
    sender.configure(destination=destination.call, via=relay.call)
    raw = random.Random(77).randbytes(4000)
    msg = _mail(sender, destination, files=[{"name":"map.bin","data":base64.b64encode(raw).decode()}])
    part = export_bundle(sender, relay.call, max_bytes=1024)
    assert import_bundle(relay, part)["partial_files"] == 1
    # A batch accepted by the relay, then an interrupted sender transaction.
    offer = next(offers(sender, relay.call))
    assert receive(relay, offer.raw, sender.call) == "relayed"
    feedback = import_bundle(sender, export_bundle(relay, sender.call))
    assert not feedback["errors"] and not feedback["acked"]
    assert _status(sender) == "queued"
    for _ in range(7):
        for a, b in ((sender, relay), (relay, sender)):
            assert not import_bundle(b, export_bundle(a, b.call, max_bytes=1024))["errors"]
        if _status(sender) == "forwarded":
            break
    assert _status(sender) == "forwarded"
    _link(relay, destination)
    _link(sender, relay)
    assert _status(sender) == "delivered"
    assert destination.attachment(msg["id"], 0).data == raw


@pytest.mark.parametrize("shared", [False, True], ids=["destination", "common-relay"])
def test_retry_receipt_follows_new_route_without_duplicate_delivery(stations, shared):
    a, first, dest, second, common = stations
    first.configure(relay=True)
    second.configure(relay=True)
    if shared:
        common.configure(relay=True)
        for relay in (first, second):
            relay.configure(destination=dest.call, via=common.call)
    a.configure(destination=dest.call, via=first.call)
    msg = _mail(a, dest, hop_limit=2 if shared else 1)
    _link(a, first)
    if shared:
        _link(first, common)
        _link(common, dest)
        _link(first, common)
    else:
        _link(first, dest)
    assert first.snapshot()["receipts"] == 1
    assert _status(a) == "forwarded"
    # The first relay goes offline before its return trip to A.
    a.configure(destination=dest.call, via=second.call)
    a.retry(msg["id"])
    _link(a, second)
    if shared:
        _link(second, common)
        _link(common, dest)
        _link(second, common)
    else:
        _link(second, dest)
    _link(second, a)
    assert [m["id"] for m in dest.snapshot()["messages"]] == [msg["id"]]
    assert _status(a) == "delivered"


def test_file_retry_can_resume_on_new_relay_and_tolerate_the_old_receipt(stations):
    a, first, dest, second, _ = stations
    first.configure(relay=True)
    second.configure(relay=True)
    a.configure(destination=dest.call, via=first.call)
    raw = random.Random(11).randbytes(4000)
    msg = _mail(a, dest, hop_limit=1, files=[{"name": "map.bin", "data": base64.b64encode(raw).decode()}])

    def carry(source, target, budget=8192):
        result = import_bundle(target, export_bundle(source, target.call, max_bytes=budget))
        assert not result["errors"]
        return result

    carry(a, first)
    carry(first, a)
    carry(first, dest)
    carry(dest, first)
    delayed = export_bundle(first, a.call)
    a.configure(destination=dest.call, via=second.call)
    a.retry(msg["id"])
    assert carry(a, second, 1024)["partial_files"] == 1
    carry(second, a)
    assert carry(a, second)["relayed"] == 1
    assert carry(second, dest)["duplicates"] == 1
    carry(dest, second)
    assert carry(second, a)["receipts"] == 1
    assert _status(a) == "delivered"
    delivered = a.snapshot()["messages"][0]["delivered_at"]
    a.clock = lambda: 1_900_000_200
    assert import_bundle(a, delayed)["duplicates"] == 1
    assert a.snapshot()["messages"][0]["delivered_at"] == delivered
    assert dest.attachment(msg["id"], 0).data == raw
    assert _status(dest) == "received"


def _large(a, b):
    data = random.Random(77).randbytes(8000)
    return _mail(a, b, files=[{"name": "wx.bin", "data": base64.b64encode(data).decode()}])


def _transport(data, *_):
    return data, {}


def test_first_delayed_fragments_do_not_fill_staging_after_ordinary_delivery(stations):
    a, b, *_ = stations
    delayed = []
    skipped = set()
    for _ in range(64):
        message = _large(a, b)
        delayed.append(export_bundle(a, b.call, max_bytes=1024, skip_ids=skipped))
        skipped.add(message["id"])
    assert sync(a, b)["receipts"] == 64
    for data in delayed:
        result = import_bundle(b, data)
        assert not result["errors"] and result["duplicates"] == 1
        assert result["partial_files"] == result["partial_total_bytes"] == 0
    assert progress(b, a.call)["incoming"] == dict(files=0, bytes=0, total=0)
    result = resume(a, b, transport=_transport)
    assert not result["more"] and not result["receipts"]
    assert not resume(a, b, transport=_transport)["chunks"]
    fresh = _large(a, b)
    result = import_bundle(b, export_bundle(a, b.call, max_bytes=1024))
    assert not result["errors"] and result["partial_files"] == 1
    assert result["partial_bytes"] == 925 and result["partial_total_bytes"] == fresh["wire_bytes"]


def test_known_prefix_feedback_covers_only_offered_bytes_and_reaches_handoff(stations):
    a, relay, dest, *_ = stations
    a.configure(destination=dest.call, via=relay.call)
    relay.configure(relay=True)
    msg = _large(a, dest)
    first = export_bundle(a, relay.call, max_bytes=1024)
    # A different link delivered the whole envelope, then lost its local handoff.
    assert receive(relay, next(offers(a, relay.call)).raw, a.call) == "relayed"
    with pytest.raises(ValueError, match="Relay traffic"):
        import_bundle(relay, first, allow_relay=False)
    assert import_bundle(relay, first)["duplicates"] == 1
    ack = export_bundle(relay, a.call)
    assert bundle._parse(ack)[2][0].offset == 925
    assert not import_bundle(a, ack)["acked"]
    assert _status(a) == "queued"
    assert progress(a, relay.call)["outgoing"] == dict(files=1, bytes=925, total=msg["wire_bytes"])
    assert not progress(relay, a.call)["incoming"]["files"]
    a = Store(a.path, a.call, clock=a.clock)
    relay = Store(relay.path, relay.call, clock=relay.clock)
    assert resume(a, relay, transport=_transport)["acked"] == 1
    assert _status(a) == "forwarded"
    assert sync(relay, dest)["sent"] == 1
    assert sync(a, relay)["receipts"] == 1
    assert _status(a) == "delivered"


def test_late_direct_prefix_under_server_policy_and_bounded_ticket_cache(stations, monkeypatch):
    a, b, *_ = stations
    policy = server.Peer(a.call, "0" * 64, frozenset(), False, False)
    monkeypatch.setattr(bundle, "_MAX_TRACKED", 2)
    for _ in range(4):
        _large(a, b)
        prefix = export_bundle(a, b.call, max_bytes=1024)
        assert sync(a, b)["receipts"] == 1
        result = server._import(b, policy, prefix)
        assert not result["partial_bytes"] and result["duplicates"] == 1
    with b.transaction(write=False) as db:
        assert db.execute("SELECT count(*) FROM bundle_replay").fetchone()[0] == 2
        assert not db.execute("SELECT 1 FROM bundle_rx WHERE length(part)>0").fetchone()


@pytest.mark.parametrize("common", [False, True], ids=["destination", "common-relay"])
@pytest.mark.parametrize("old_first", [False, True], ids=["offline", "receipt-also-handed-to-old-relay"])
def test_delayed_original_cannot_steal_receipt_from_active_route(stations, common, old_first):
    a, old, dest, active, hub = stations
    stop = hub if common else dest
    for relay in (old, active):
        relay.configure(relay=True)
        if common:
            relay.configure(destination=dest.call, via=hub.call)
    if common:
        hub.configure(relay=True)
    a.configure(destination=dest.call, via=old.call)
    msg = _mail(a, dest, hop_limit=2 if common else 1)
    assert sync(a, old)["relayed"] == 1
    late = export_bundle(old, stop.call)
    a.configure(destination=dest.call, via=active.call)
    a.retry(msg["id"])
    assert sync(a, active)["relayed"] == 1
    assert not import_bundle(stop, export_bundle(active, stop.call))["errors"]
    assert import_bundle(stop, late)["duplicates"] == 1
    if common:
        assert sync(stop, dest)["receipts"] == 1
        stop.configure(relay=False)
        assert not list(offers(stop, active.call))
        stop.configure(relay=True)
    else:
        message, = dest.snapshot()["messages"]
        assert message["hops"] == [active.call] and message["arrival"]["peer"] == active.call
    assert not list(offers(stop, "UNKNOWN"))
    if old_first:
        assert resume(stop, old, transport=_transport)["receipts"] == 1
        assert _status(a) == "forwarded"
    stop = Store(stop.path, stop.call, clock=stop.clock)
    result = resume(stop, active, transport=_transport)
    assert result["receipts"] == 1 and not result["errors"]
    assert _status(a) == "forwarded"
    assert sync(active, a)["receipts"] == 1
    assert _status(a) == "delivered" and len(dest.snapshot()["messages"]) == 1
    assert not resume(stop, active, transport=_transport)["chunks"]


def test_only_eight_recent_validated_neighbors_are_return_candidates(stations):
    a, b, *_ = stations
    _mail(a, b, hop_limit=1)
    original = wire.decode(next(offers(a, b.call)).raw)
    peers = [f"R{i}" for i in range(11)]
    for peer in peers:
        raw = wire.encode(replace(original, hops=(peer,)))
        receive(b, raw, peer)
    with pytest.raises(ValueError):
        receive(b, wire.encode(replace(original, hops=("OTHER",), body="wrong")), "OTHER")
    assert not list(offers(b, "OTHER"))
    assert [p for p in peers if list(offers(b, p))] == peers[-8:]
    with b.transaction(write=False) as db:
        assert db.execute("SELECT count(*) FROM receipt_routes").fetchone()[0] == 8
