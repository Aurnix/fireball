"""Store/relay invariants and failure recovery across process boundaries."""
import base64
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from hf_ai_modem.network.exchange import handoff, offers, receive, subscriptions, sync
from hf_ai_modem.network.store import Conflict, Store, stations
from hf_ai_modem.network.wire import decode, encode, new_id


@pytest.fixture
def link(tmp_path):
    return [Store.at(tmp_path, call) for call in ("TEST1", "TEST2", "TEST3", "RLY4")]


def outgoing(b, **extra):
    return dict({"to": b.call, "kind": "mail", "subject": "Night watch", "body": "Check in."}, **extra)


def test_reopen_call_paths_and_file_bytes(link, tmp_path):
    a, b, *_ = link
    assert stations(tmp_path) == ["RLY4", "TEST1", "TEST2", "TEST3"]
    x = Store.at(tmp_path, "k0/p")
    assert x.path.parent == tmp_path
    with pytest.raises(ValueError):
        Store(x.path, "K1")
    x.contact(a.call, "Skipper", note="net")
    payload = bytes(range(256)) * 10
    msg = a.queue(outgoing(b, files=[{"name": "📶.bin", "data": base64.b64encode(payload).decode()}]))
    sent = Store(a.path, a.call).snapshot()["messages"][0]
    assert sent["status"] == "queued" and sent["wire_bytes"] < len(payload)
    assert sent["files"] == [{"name": "📶.bin", "size": len(payload)}]
    exchange = sync(a, b)
    assert (exchange["sent"], exchange["receipts"]) == (1, 1)
    assert b.attachment(msg["id"], 0).data == payload
    assert Store(a.path, a.call).snapshot()["messages"][0]["status"] == "delivered"
    assert len(b.snapshot()["messages"]) == 1 and not b.snapshot()["messages"][0]["read"]
    assert not sync(a, b)["wire_bytes"]
    assert not x.snapshot()["contacts"][0]["last_heard"]


@pytest.mark.parametrize("call", ["../X", "Abcd-", "長", "/", "N0\nCALL", 5, None, "SHOULDNOTFIT"])
def test_callsign(tmp_path, call):
    if call == "Abcd-":
        assert Store.at(tmp_path, call).call == "ABCD-"
    else:
        with pytest.raises(ValueError):
            Store.at(tmp_path, call)


def test_optimistic_draft_atomic_send_and_replay(link):
    a, b, c, _ = link
    msg = outgoing(b)
    partial = a.save_draft("draft/1", {"kind": "mail", "body": ""}, 0)
    assert partial["version"] == 1
    a.save_draft("draft/1", msg, 1)
    with pytest.raises(Conflict):
        a.save_draft("draft/1", msg, 1)
    with pytest.raises(Conflict):
        a.delete_draft("draft/1", 1)
    with pytest.raises(Conflict):
        a.queue(msg, draft_id="draft/1", draft_version=1)
    assert len(a.snapshot()["drafts"]) == 1 and not a.snapshot()["messages"]
    key = new_id()
    result = a.queue(msg, ident=key, draft_id="draft/1", draft_version=2)
    assert a.queue(msg, ident=key, draft_id="draft/1", draft_version=2) == result
    assert len(a.snapshot()["messages"]) == 1 and not a.snapshot()["drafts"]
    with pytest.raises(Conflict):
        a.queue(outgoing(c), ident=key)
    with pytest.raises(ValueError):
        a.queue(outgoing(c, parent=key))
    a.queue(outgoing(b, parent=key))
    latest = a.snapshot()
    assert not a.snapshot(latest["revision"])
    a.flag([key], {"read": False, "starred": True, "archived": True, "trashed": True})
    assert a.snapshot(latest["revision"])["messages"][0]["archived"]
    assert key not in {m.id for m in offers(a, b.call)}


def test_concurrent_idempotent_draft_and_queue(link):
    a, b, *_ = link
    d = outgoing(b)
    key = new_id()
    with ThreadPoolExecutor(max_workers=6) as pool:
        result = list(pool.map(lambda _: a.queue(d, ident=key), range(20)))
    assert len(a.snapshot()["messages"]) == 1 and all(m["id"] == key for m in result)
    def save(_):
        try:
            return a.save_draft(key, d, 0)["version"]
        except Conflict:
            return 0
    with ThreadPoolExecutor(max_workers=5) as pool:
        versions = list(pool.map(save, range(8)))
        assert sum(v > 0 for v in versions) == 1
        assert max(versions) == a.snapshot()["drafts"][0]["version"]


def test_draft_key_reuse_after_queue_does_not_authorize_stale_edits(link):
    a, b, *_ = link
    previous = outgoing(b, kind="dm")
    v = a.save_draft("chat:dm", previous, 0)["version"]
    a.queue(previous, draft_id="chat:dm", draft_version=v)
    current = a.save_draft("chat:dm", dict(previous, body="New message"), 0)
    assert current["version"] > v
    with pytest.raises(Conflict):
        a.save_draft("chat:dm", previous, v)
    with pytest.raises(Conflict):
        a.queue(previous, draft_id="chat:dm", draft_version=v)
    assert a.snapshot()["drafts"] == [current]


def test_receipts_not_link_ack_and_lost_receipt_replay(link):
    a, b, c, _ = link
    msg = a.queue(outgoing(b))
    item, = offers(a, b.call)
    assert receive(b, item.raw, a.call) == "received"
    assert not list(offers(b, c.call))
    handoff(a, item)
    assert a.snapshot()["messages"][0]["status"] == "forwarded"
    receipt, = offers(b, a.call)
    handoff(b, receipt)  # simulate losing the receipt after a link-level ACK
    assert not sync(a, b)["wire_bytes"]
    a.retry(msg["id"])
    sync_result = sync(a, b)
    assert sync_result["duplicates"] == 1 and sync_result["receipts"] == 1
    assert a.snapshot()["messages"][0]["status"] == "delivered"
    assert len(b.snapshot()["messages"]) == 1
    with pytest.raises(ValueError):
        a.retry(msg["id"])
    event_time = a.snapshot()["messages"][0]["delivered_at"]
    assert receive(a, receipt.raw, b.call) == "duplicate"
    assert a.snapshot()["messages"][0]["delivered_at"] == event_time


def test_priority_and_incremental_sync(link):
    a, b, *_ = link
    a.queue(outgoing(b, priority=0))
    urgent = a.queue(outgoing(b, priority=2))
    for k in range(34):
        a.queue(outgoing(b, body=f"Test {k}"))
    b.queue(outgoing(a, kind="dm"))
    assert len(list(offers(a, b.call))) == 36
    report = sync(a, b, limit=1)
    assert report["more"] and report["sent"] == 1
    assert [m["id"] for m in b.snapshot()["messages"] if m["sender"] == a.call] == [urgent["id"]]
    assert sync(a, b)["sent"] == 35
    assert not sync(a, b)["wire_bytes"]
    for x in (a, b):
        assert all(m["status"] in ("received", "delivered") for m in x.snapshot()["messages"])


def test_end_to_end_multihop_is_opt_in_and_reverse_receipts(link):
    a, b, c, d = link
    a.queue(outgoing(b))
    assert not sync(a, c)["wire_bytes"]
    a.configure(destination="*", via=c.call)
    assert sync(a, c)["errors"]
    assert a.snapshot()["messages"][0]["status"] == "failed"
    c.configure(relay=True, destination=b.call, via=d.call)
    d.configure(relay=True)
    assert sync(a, c)["relayed"] == 1
    assert not c.snapshot()["messages"] and c.snapshot()["transit"] == 1
    assert not list(offers(c, a.call))
    assert sync(c, d)["relayed"] == 1
    assert not d.snapshot()["messages"]
    assert sync(d, b)["sent"] == 1
    assert b.snapshot()["messages"][0]["hops"] == [c.call, d.call]
    assert a.snapshot()["messages"][0]["status"] == "forwarded"
    assert sync(c, d)["receipts"] == 1
    assert sync(a, c)["receipts"] == 1
    assert a.snapshot()["messages"][0]["status"] == "delivered"
    for x in (a, b, c, d):
        assert not x.snapshot()["receipts"] and not x.snapshot()["transit"]


def test_hop_limit_expiry_and_routing_guards(link):
    a, b, c, d = link
    a.configure(destination=b.call, via=c.call)
    c.configure(relay=True, destination=b.call, via=d.call)
    a.queue(outgoing(b, hop_limit=0))
    assert not list(offers(a, c.call))
    a.queue(outgoing(b, hop_limit=1))
    item, = offers(a, c.call)
    e = decode(item.raw)
    for bad in [replace(e, created=e.created+350), replace(e, created=e.created-20, expires=e.created-1),
                replace(e, hops=(c.call,)), replace(e, hop_limit=0)]:
        with pytest.raises(ValueError):
            receive(c, encode(bad), a.call)
    receive(c, item.raw, a.call)
    assert not list(offers(c, d.call))
    assert len(list(offers(c, b.call))) == 1
    a.clock = lambda: e.expires
    assert not list(offers(a, b.call))
    assert all(m["status"] == "expired" for m in a.snapshot()["messages"])


def test_shared_subscriptions_threads_reactions_and_no_echo(link):
    a, b, c, d = link
    topic = "regional/weather"
    post = {"kind": "post", "body": "Rain at 17Z", "topic": topic}
    with pytest.raises(ValueError):
        a.queue(post)
    for x in (a, b, c):
        x.topic(topic, join=True, description="Weather")
    original = a.queue(post)
    assert not list(offers(a, b.call))
    assert not sync(a, d)["sent"]
    assert sync(a, b)["sent"] == 1
    b.queue(dict(post, parent=original["id"], body="@TEST1 thanks"))
    reaction = dict(post, kind="reaction", parent=original["id"], body="👍")
    assert b.queue(reaction)["id"] == b.queue(reaction)["id"]
    assert sync(b, c)["sent"] == 3
    assert c.snapshot()["messages"][0]["hops"] == [b.call]
    assert sync(c, a)["sent"] == 2
    assert len(a.snapshot()["messages"]) == 3
    b.topic(topic, join=False)
    assert topic not in subscriptions(b)
    assert sync(a, b)["wire_bytes"] == 0


def test_receipt_binding_conflicting_ids_and_closed_loop(link):
    a, b, c, _ = link
    a.queue(outgoing(b))
    item, = offers(a, b.call)
    e = decode(item.raw)
    receive(b, item.raw, a.call)
    with pytest.raises(Conflict):
        receive(b, encode(replace(e, body="altered")), a.call)
    reply, = offers(b, a.call)
    receipt = decode(reply.raw)
    for bad in [replace(receipt, parent=new_id()), replace(receipt, body="wrong"),
                replace(receipt, sender=c.call)]:
        with pytest.raises(ValueError):
            receive(a, encode(bad), bad.sender)
    assert a.snapshot()["messages"][0]["status"] == "queued"
    assert len(b.snapshot()["messages"]) == 1


def test_transport_corruption_loss_and_recovery(link):
    a, b, *_ = link
    m = a.queue(outgoing(b))
    assert sync(a, b, byte_limit=1)["more"]
    assert sync(a, b, transport=lambda raw, *_: (raw[:-1], {}))["errors"]
    assert not b.snapshot()["messages"]
    assert a.snapshot()["messages"][0]["status"] == "failed"
    a.retry(m["id"])
    def broken(*_):
        raise RuntimeError("Lost signal")
    assert sync(a, b, transport=broken)["errors"] == ["Lost signal"]
    assert sync(a, b)["receipts"] == 1
    assert a.snapshot()["messages"][0]["status"] == "delivered"


@pytest.mark.parametrize("data", [
    {"invalid": "x"}, {"body": "\0"}, {"body": "👏"*8193}, {"to":"TEST1"},
    {"ttl_days": False}, {"priority": 9}, {"hop_limit": -1}, {"to": "EMAIL@ORG"},
    {"files": [{"name": "../src", "data": "YQ=="}]}, {"files": [{"name": "x", "data": "invalid"}]},
    {"files": [{"name": "x", "data": "YQ=="}]*5},
])
def test_invalid_content(link, data):
    a, b, *_ = link
    with pytest.raises(ValueError):
        a.queue(outgoing(b, **data))
    assert a.snapshot()["messages"] == []
