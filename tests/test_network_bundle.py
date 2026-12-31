"""Exercise the offline file exchange against real independent station databases."""

import base64
from dataclasses import replace
import random
import zlib

import pytest

from hf_ai_modem.network import bundle as b
from hf_ai_modem.network.store import Store


@pytest.fixture()
def stations(tmp_path):
    return Store.at(tmp_path, "A1"), Store.at(tmp_path, "B2")


def queue(a, dest="B2", n=0, **options):
    data = random.Random(123).randbytes(n)
    files = [{"name": "data.bin", "data": base64.b64encode(data).decode()}] if n else []
    return a.queue(dict(kind="mail", to=dest, subject="Local test", body="Private text", files=files, **options))


def transfer(a, c, size=1024, **kwargs):
    return b.import_bundle(c, b.export_bundle(a, c.call, max_bytes=size, **kwargs), peer=a.call)


def rebuild(raw, records):
    src, dst, _ = b._parse(raw)
    data = b._HEADER.pack(b._MAGIC, src.encode(), dst.encode(), len(records))
    data += b"".join(r.pack() for r in records)
    return checksum(data)


def checksum(raw):
    return raw + b._CRC.pack(zlib.crc32(raw))


def test_direct_receipt_only_after_return_and_duplicate_replay(stations):
    a, c = stations
    queue(a)
    queue(a, "OTHER")
    outgoing = b.export_bundle(a, c.call)
    assert outgoing == b.export_bundle(a, c.call)
    preview = b.inspect_bundle(outgoing)
    assert preview["sender"] == "A1" and preview["recipient"] == "B2"
    assert preview["wire_bytes"] == len(outgoing) and preview["records"] == preview["chunks"] == 1
    assert "Private" not in str(preview)
    assert b.import_bundle(c, outgoing)["received"] == 1
    assert b.import_bundle(c, outgoing)["duplicates"] == 1
    assert len(c.snapshot()["messages"]) == 1
    assert a.snapshot()["messages"][0]["status"] == "queued"
    reverse = b.export_bundle(c, a.call)
    records = b._parse(reverse)[2]
    ack = rebuild(reverse, [r for r in records if r.kind == b._ACK])
    assert b.import_bundle(a, ack)["acked"] == 1
    assert a.snapshot()["messages"][0]["status"] == "forwarded"
    assert b.import_bundle(a, reverse)["receipts"] == 1
    assert b.import_bundle(a, reverse)["duplicates"] == 1
    assert [m["status"] for m in a.snapshot()["messages"]] == ["delivered", "queued"]
    assert transfer(a,c)["acked"] == 1
    assert not c.snapshot()["receipts"]
    assert b.inspect_bundle(b.export_bundle(a,c.call))["chunks"] == 0


def test_one_mib_resumes_after_reopening_sqlite_and_lost_feedback(stations, tmp_path):
    a, c = stations
    item = queue(a, n=1048576)
    size = 65536
    expected = 0
    stale = None
    for turn in range(20):
        a, c = Store.at(tmp_path, "A1"), Store.at(tmp_path, "B2")
        outbound = b.export_bundle(a, "B2", max_bytes=size)
        assert len(outbound) <= size
        chunk, = b._parse(outbound)[2]
        assert chunk.offset == expected
        expected += len(chunk.data)
        stats = b.import_bundle(c, outbound)
        assert not stats["errors"]
        if turn == 0:
            # Lost reverse file. Repeated data must not add another copy.
            assert b.export_bundle(a, "B2", max_bytes=size) == outbound
            assert b.import_bundle(c, outbound)["partial_bytes"] == expected
        if stats["received"]:
            assert stats["partial_bytes"] == stats["partial_files"] == 0
            assert not b.import_bundle(a, b.export_bundle(c, "A1"))["errors"]
            break
        assert stats["partial_bytes"] == expected and stats["partial_total_bytes"] == item["wire_bytes"]
        assert not c.snapshot()["messages"] and a.snapshot()["messages"][0]["status"] == "queued"
        reply = b.export_bundle(c, "A1", max_bytes=size)
        assert len(reply) <= size and not b.import_bundle(a, reply)["acked"]
        if stale:
            assert not b.import_bundle(a, stale)["errors"]
        stale = reply
    assert turn == 16
    assert c.attachment(item["id"],0).data == random.Random(123).randbytes(1048576)
    assert a.snapshot()["messages"][0]["status"] == "delivered"


def test_idle_feedback_stays_empty_across_restart_and_answers_replays(stations, tmp_path):
    a, c = stations
    for _ in range(25):
        queue(a)
    data = b.export_bundle(a, c.call)
    assert b.import_bundle(c, data)["received"] == 25
    lost = b.export_bundle(c, a.call)
    assert b.inspect_bundle(lost)["acks"] == 25
    c = Store.at(tmp_path, c.call)
    assert b.inspect_bundle(b.export_bundle(c, a.call))["acks"] == 0
    assert b.import_bundle(c, data)["duplicates"] == 25
    assert b.import_bundle(a, b.export_bundle(c, a.call))["acked"] == 25
    assert b.import_bundle(c, b.export_bundle(a, c.call))["acked"] == 25
    for source, target in ((a,c),(c,a)):
        assert b.inspect_bundle(b.export_bundle(source, target.call))["records"] == 0


def test_small_return_file_drains_pending_acks_without_starvation(stations):
    a, c = stations
    for _ in range(28):
        queue(a)
    assert transfer(a, c, 65536)["received"] == 28
    seen = set()
    for _ in range(8):
        data = b.export_bundle(c, a.call, max_bytes=1024)
        for r in b._parse(data)[2]:
            if r.kind == b._ACK:
                assert r.ticket not in seen
                seen.add(r.ticket)
        if len(seen) == 28:
            break
    assert len(seen) == 28


def test_unpublished_ack_survives_failed_write_and_courier_can_skip_early_ids(stations):
    a, c = stations
    skipped = {queue(a)["id"] for _ in range(70)}
    last = queue(a)
    outbound = b.export_bundle(a, c.call, skip_ids=skipped)
    assert [r.ident for r in b._parse(outbound)[2]] == [last["id"]]
    assert b.import_bundle(c, outbound)["received"] == 1
    queue(c, a.call)

    def failure(data):
        assert b.inspect_bundle(data)["acks"] == 1
        raise OSError("Out of space")

    with pytest.raises(OSError, match="Out of space"):
        b.export_bundle(c, a.call, publish=failure)
    copied = []
    data = b.export_bundle(c, a.call, publish=copied.append, receipts_only=True)
    assert copied == [data]
    assert b.inspect_bundle(data)["acks"] == b.inspect_bundle(data)["chunks"] == 1
    assert b.import_bundle(a, data)["receipts"] == 1
    assert b.inspect_bundle(b.export_bundle(c, a.call))["chunks"] == 2


def test_budget_change_and_partial_overlap(stations):
    a,c = stations
    queue(a,n=3600)
    prefix = b.export_bundle(a, "B2", max_bytes=1024)
    wider = b.export_bundle(a, "B2", max_bytes=2048)
    assert b.import_bundle(c,prefix)["partial_bytes"] > 0
    assert b.import_bundle(c,wider)["partial_bytes"] == b.inspect_bundle(wider)["payload_bytes"]
    assert b.import_bundle(c,prefix)["duplicates"] == 1
    transfer(c,a)
    assert transfer(a,c,4096)["received"] == 1


def test_loss_of_staging_restarts_at_zero(stations):
    a,c=stations
    queue(a,n=3000)
    transfer(a,c)
    transfer(c,a)
    with c.transaction() as db:
        db.execute("DELETE FROM bundle_rx")
    assert transfer(a,c)["partial_bytes"] == 0
    transfer(c,a)
    assert transfer(a,c,4096)["received"] == 1


def test_bad_prefix_can_be_replaced_by_verified_retransmission(stations):
    a, c = stations
    queue(a, n=3500)
    original = b.export_bundle(a, c.call, max_bytes=1024)
    r, = b._parse(original)[2]
    modified = r.data[:-1] + bytes([r.data[-1] ^ 1])
    damaged = rebuild(original, [replace(r, data=modified, proof=b._hash(modified))])
    assert b.import_bundle(c, damaged)["partial_bytes"] == len(r.data)
    assert transfer(c, a)["errors"]
    assert not b.import_bundle(c, original)["errors"]
    assert not transfer(c, a)["errors"]
    assert transfer(a, c, 4096)["received"] == 1


def test_expired_and_trashed_offers(stations):
    a,c=stations
    e=queue(a,n=3000,ttl_days=1)
    first=b.export_bundle(a,c.call,max_bytes=1024)
    a.flag([e["id"]],{"trashed":True})
    assert b.inspect_bundle(b.export_bundle(a,"B2"))["chunks"] == 0
    assert b.import_bundle(c,first)["partial_files"] == 1
    c.clock=lambda:e["expires"]
    result=b.import_bundle(c,first)
    assert result["errors"] and result["partial_files"] == 0
    assert not b.inspect_bundle(b.export_bundle(c,"A1"))["acks"]


@pytest.mark.parametrize("value", [0,1023,True,1024.5,b.MAX_BUNDLE+1])
def test_bad_budgets(stations,value):
    with pytest.raises(ValueError):
        b.export_bundle(stations[0],"B2",max_bytes=value)


def test_bounds_checksum_wrong_peer_and_trailing_bytes_never_import(stations):
    a,c=stations
    queue(a)
    raw=b.export_bundle(a,c.call)
    record,=b._parse(raw)[2]
    for bad in [b"",b"x"*(b.MAX_BUNDLE+1),raw[:-1],checksum(raw[:-4]+b"x"),
                checksum(raw[:-7]),raw[:-1]+bytes([raw[-1]^1]),rebuild(raw,[record,record]),
                rebuild(raw,[replace(record,kind=99)]),rebuild(raw,[replace(record,total=1)]),
                rebuild(raw,[replace(record,offset=record.total)])]:
        with pytest.raises(ValueError):
            b.import_bundle(c,bad)
    with pytest.raises(ValueError):
        b.import_bundle(a,raw)
    with pytest.raises(ValueError):
        b.import_bundle(c,raw,peer="OTHER")
    assert not c.snapshot()["messages"]


def test_invalid_feedback_never_credits_unsent_bytes_or_old_retries(stations):
    a,c=stations
    item=queue(a,n=3000)
    transfer(a,c)
    reply=b.export_bundle(c,a.call)
    ack,=b._parse(reply)[2]
    for forged in (replace(ack, offset=ack.total), replace(ack,proof=bytes(16)), replace(ack,ident="f"*32)):
        assert b.import_bundle(a,rebuild(reply,[forged]))["errors"]
        assert a.snapshot()["messages"][0]["status"] == "queued"
    assert transfer(a,c,4096)["received"] == 1
    feedback=b.export_bundle(c,a.call)
    full=rebuild(feedback,[r for r in b._parse(feedback)[2] if r.kind==b._ACK])
    assert b.import_bundle(a,full)["acked"] == 1
    a.retry(item["id"])
    replay=b.export_bundle(a,c.call)
    assert not b.import_bundle(a,full)["acked"]
    assert b.import_bundle(c,replay)["duplicates"] == 1
    assert transfer(c,a)["receipts"] == 1


def test_invalid_fragment_does_not_poison_stored_prefix_or_valid_siblings(stations):
    a,c=stations
    queue(a,n=5000)
    transfer(a,c)
    transfer(c,a)
    outbound=b.export_bundle(a,c.call,max_bytes=1024)
    r,=b._parse(outbound)[2]
    changed=replace(r,data=bytes(len(r.data)))
    result=b.import_bundle(c,rebuild(outbound,[changed]))
    assert result["errors"] and result["partial_bytes"] == r.offset
    assert b.import_bundle(c,outbound)["partial_bytes"] == r.offset + len(r.data)
    queue(a)
    final=b.export_bundle(a,c.call)
    previous,valid=b._parse(final)[2]
    result=b.import_bundle(c,rebuild(final,[replace(previous,total=previous.total+1),valid]))
    assert result["errors"] and result["received"] == 1
    assert b.import_bundle(c,final)["received"] == 1


def test_explicit_topic_selection_membership_and_per_link_policy(stations):
    a,c=stations
    name="skywave/general"
    queue(a)
    a.queue({"kind":"post","topic":name,"body":"hello"})
    assert b.inspect_bundle(b.export_bundle(a,c.call))["chunks"] == 1
    raw=b.export_bundle(a,c.call,topics=[name])
    assert b.inspect_bundle(raw)["chunks"] == 2
    with pytest.raises(ValueError,match="Topic"):
        b.import_bundle(c,raw,allowed_topics=())
    assert not c.snapshot()["messages"]
    c.topic(name,join=False)
    result=b.import_bundle(c,raw,allowed_topics=[name])
    assert result["received"] == 1 and result["errors"]
    a.topic(name,join=False)
    assert b.inspect_bundle(b.export_bundle(a,c.call,topics=[name]))["chunks"] == 1


def test_relay_requires_both_station_and_link_and_preserves_return_receipt(stations,tmp_path):
    a,c=stations
    d=Store.at(tmp_path,"C3")
    queue(a,"C3")
    assert not b.inspect_bundle(b.export_bundle(a,c.call))["chunks"]
    a.configure(destination="C3",via=c.call)
    raw=b.export_bundle(a,c.call)
    assert b.import_bundle(c,raw)["errors"]
    c.configure(relay=True)
    with pytest.raises(ValueError,match="Relay"):
        b.import_bundle(c,raw,allow_relay=False)
    assert b.import_bundle(c,raw)["relayed"] == 1
    assert not c.snapshot()["messages"]
    assert transfer(c,a)["acked"] == 1
    assert a.snapshot()["messages"][0]["status"] == "forwarded"
    assert transfer(c,d)["received"] == 1
    assert transfer(d,c)["relayed"] == 1
    assert transfer(c,a)["receipts"] == 1
    assert a.snapshot()["messages"][0]["status"] == "delivered"


def test_bidirectional_batches_keep_moving_under_ack_pressure(stations):
    a,c=stations
    for _ in range(25):
        queue(a)
        queue(c,dest="A1")
    for _ in range(40):
        assert not transfer(a,c)["errors"]
        assert not transfer(c,a)["errors"]
        if all(not s.snapshot()["receipts"] for s in (a,c)) and all(
                len(s.snapshot()["messages"]) == 50 for s in (a,c)):
            break
    for s in (a,c):
        assert len(s.snapshot()["messages"]) == 50
        assert not s.snapshot()["receipts"]
        assert all(m["status"] in ("received","delivered") for m in s.snapshot()["messages"])


def test_storage_budget_rollback_and_interrupted_transaction(stations, monkeypatch):
    a,c=stations
    queue(a,n=3000)
    outbound=b.export_bundle(a,c.call,max_bytes=1024)
    with monkeypatch.context() as patch:
        patch.setattr(b,"_MAX_RESERVED",100)
        result=b.import_bundle(c,outbound)
        assert result["errors"] and not result["partial_bytes"]
    with monkeypatch.context() as patch:
        put=b._put
        def interrupt(*args):
            put(*args)
            raise InterruptedError("offline")
        patch.setattr(b,"_put",interrupt)
        with pytest.raises(InterruptedError):
            b.import_bundle(c,b.export_bundle(a,c.call))
    assert not c.snapshot()["messages"] and not c.snapshot()["receipts"]
    assert transfer(a,c,4096)["received"] == 1
