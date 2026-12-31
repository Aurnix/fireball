"""Offline spool integration. All fixtures use disposable stations and file drops."""

import base64
import json
import os
from pathlib import Path
import random
import sqlite3

import pytest

from hf_ai_modem.network.bundle import export_bundle, inspect_bundle
from hf_ai_modem.network.node import Node, last_status, main
from hf_ai_modem.network.store import Store


def drive(*nodes, passes=24):
    for _ in range(passes):
        results = [node.poll() for node in nodes]
        assert all(r["ok"] for r in results), results
        if not any(p["published"] or p["consumed"] for r in results for p in r["peers"].values()):
            return
    pytest.fail("The two-way spool did not settle")


def test_three_station_store_forward_and_receipts_after_restart(tmp_path):
    spool = tmp_path / "courier"
    a, relay, b = [Store.at(tmp_path / call, call) for call in ("A", "RLY", "B")]
    a.configure(destination="B", via="RLY")
    relay.configure(relay=True)
    a.queue(dict(kind="mail", to="B", subject="WX", body="Weather report"))

    def station(store, peers):
        return Node(Store.at(store.path.parent, store.call), peers, spool=spool)

    na = station(a, ["RLY"])
    nr = station(relay, ["B", "A"])
    nb = station(b, ["RLY"])
    first = na.poll()["peers"]["RLY"]
    assert first["published"] == 1, first["errors"]
    assert not station(a, ["RLY"]).poll()["peers"]["RLY"]["published"]
    assert len(list(na.drop("RLY").outbox.glob("*.fbn"))) == 1
    assert nr.poll()["peers"]["A"]["relayed"] == 1
    na.poll()
    assert a.snapshot()["messages"][0]["status"] == "forwarded"
    assert not relay.snapshot()["messages"]
    assert not b.snapshot()["messages"]
    drive(na, station(relay, ["B", "A"]), nb)
    assert a.snapshot()["messages"][0]["status"] == "delivered"
    assert [m["body"] for m in b.snapshot()["messages"]] == ["Weather report"]
    assert not list(spool.rglob("*.fbn"))
    drive(station(a, ["RLY"]), station(relay, ["B","A"]), station(b, ["RLY"]), passes=1)


def test_fragmented_attachment_recovers_after_restart(tmp_path):
    a, b = [Store.at(tmp_path, c) for c in ("A", "B")]
    binary = random.Random(41).randbytes(6057)
    msg = a.queue(dict(kind="dm", to="B", body="File",
                       files=[{"name":"wx.bin", "data":base64.b64encode(binary).decode()}]))
    na, nb = Node(a, ["B"], max_bytes=1024), Node(b, ["A"], max_bytes=1024)
    assert 0 < na.poll()["peers"]["B"]["wire_bytes"] <= 1024
    first = nb.poll()["peers"]["A"]
    assert first["partial_files"] == 1 and 0 < first["partial_bytes"] < first["partial_total_bytes"]
    assert not b.snapshot()["messages"]
    drive(Node(Store.at(tmp_path,"A"), ["B"], max_bytes=1024),
          Node(Store.at(tmp_path,"B"), ["A"], max_bytes=1024))
    assert b.attachment(msg["id"],0).data == binary
    assert a.snapshot()["messages"][0]["status"] == "delivered"


def test_lost_topic_ack_repeated_data_gets_one_more_ack(tmp_path):
    now = [1710000000]
    a,b = [Store.at(tmp_path,c,clock=lambda:now[0]) for c in ("A","B")]
    topics = ["skywave/general"]
    na,nb = Node(a,["B"],topics=topics,retry_after=5),Node(b,["A"],topics=topics)
    a.queue(dict(kind="post",topic=topics[0],body="Check in"))
    na.poll()
    assert nb.poll()["peers"]["A"]["received"] == 1
    next(nb.drop("A").outbox.glob("*.fbn")).unlink()
    assert not nb.poll()["peers"]["A"]["published"]
    assert not na.poll()["peers"]["B"]["published"]
    now[0]+=5
    assert na.poll()["peers"]["B"]["published"]
    after = nb.poll()["peers"]["A"]
    assert after["duplicates"] == 1 and after["published"]
    drive(na,nb)
    assert len(b.snapshot()["messages"]) == 1


def test_topic_and_relay_are_explicit(tmp_path):
    a,b = [Store.at(tmp_path,c) for c in ("A","B")]
    name = "skywave/general"
    a.queue(dict(kind="post",topic=name,body="News"))
    assert not Node(a,["B"]).poll()["peers"]["B"]["published"]
    Node(a,["B"],topics=[name]).poll()
    nb = Node(b,["A"])
    assert nb.poll()["peers"]["A"]["quarantined"] == 1
    assert not b.snapshot()["messages"]
    a.configure(destination="C",via="B")
    a.queue(dict(kind="dm",to="C",body="Forward me"))
    Node(a,["B"]).poll()
    assert nb.poll()["peers"]["A"]["quarantined"] == 1
    assert not b.snapshot()["transit"]


def test_peer_binding_and_quarantine_leave_nonbundles_alone(tmp_path):
    a,b,c = [Store.at(tmp_path,call) for call in ("A/P","B","C")]
    node = Node(b,["A/P"])
    drop = node.drop("A/P")
    assert drop.inbox == tmp_path / "spool" / "to-B" / "from-A_P"
    (drop.inbox / "wrong.fbn").write_bytes(export_bundle(c,b.call))
    (drop.inbox / "other.fbn").write_bytes(export_bundle(a,c.call))
    (drop.inbox / "broken.fbn").write_bytes(b"corrupt")
    (drop.inbox / "oversized.fbn").write_bytes(b"x"*(2*1024*1024+1))
    (drop.inbox / "subdir").mkdir()
    ignored = [drop.inbox / "incomplete.part", drop.inbox / "notes.txt",
               drop.inbox / ".hidden.fbn", drop.inbox / "subdir" / "x.fbn"]
    for path in ignored:
        path.write_bytes(b"not a bundle")
    with pytest.raises(ValueError):
        node.drop("C")
    a.queue(dict(kind="dm",to=b.call,body="valid"))
    (drop.inbox / "valid.fbn").write_bytes(export_bundle(a,b.call))
    result = node.poll()
    assert not result["ok"]
    r = result["peers"]["A/P"]
    assert r["quarantined"] == 4 and len(list(drop.quarantine.glob("*.fbn"))) == 4
    assert r["consumed"] == 1 and r["received"] == 1
    assert all(p.read_bytes() == b"not a bundle" for p in ignored)
    assert not node.poll()["peers"]["A/P"]["quarantined"]


def test_untrusted_link_is_not_consumed(tmp_path,monkeypatch):
    node = Node(Store.at(tmp_path,"A"),["B"])
    target = tmp_path / "keep"
    target.write_bytes(b"untouched")
    path = node.drop("B").inbox / "file.fbn"
    try:
        os.link(target,path)
    except OSError:
        # Restricted Windows volumes may disallow creation of hard links.
        # Exercise the same metadata check in that case.
        path.write_bytes(b"untouched")
        original = Path.lstat
        def linked(self):
            st = original(self)
            if self == path:
                from types import SimpleNamespace
                return SimpleNamespace(st_mode=st.st_mode,st_nlink=2)
            return st
        monkeypatch.setattr(Path,"lstat",linked)
    assert node.poll()["peers"]["B"]["skipped"] == 1
    assert target.read_bytes() == b"untouched" and path.exists()


def test_transient_store_problem_leaves_input_for_next_pass(tmp_path,monkeypatch):
    a,b = [Store.at(tmp_path,c) for c in ("A","B")]
    a.queue(dict(kind="dm",to="B",body="Retry me"))
    Node(a,["B"]).poll()
    node = Node(b,["A"])
    path = next(node.drop("A").inbox.glob("*.fbn"))

    def transient(*args,**kwargs):
        raise sqlite3.OperationalError("busy")

    with monkeypatch.context() as local:
        local.setattr("hf_ai_modem.network.node.import_bundle",transient)
        r = node.poll()["peers"]["A"]
        assert r["errors"] and not r["quarantined"] and path.exists()
    assert node.poll()["peers"]["A"]["received"] == 1
    assert not path.exists()


def test_cli_status_and_health(tmp_path,capsys):
    args = ["--root", str(tmp_path), "--call","A","--json"]
    assert main([*args,"--peer","B","--once"]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status == last_status(tmp_path,"A")
    assert status["station"] == "A" and status["ok"]
    assert main([*args,"--status"]) == 0
    assert json.loads(capsys.readouterr().out) == status
    for bad in ([],["--peer","A"],["--peer","../X"],["--peer","B","--interval","nan"]):
        with pytest.raises(SystemExit):
            main([*args,*bad,"--once"])


def test_idle_loop_stops_cleanly_and_does_not_publish_empty_files(tmp_path,monkeypatch,capsys):
    def interrupt(seconds):
        assert seconds == 2
        raise KeyboardInterrupt

    monkeypatch.setattr("hf_ai_modem.network.node.time.sleep", interrupt)
    assert main(["--root",str(tmp_path),"--station","A","--peer","B","--interval","2","--json"]) == 0
    assert json.loads(capsys.readouterr().out)["peers"]["B"]["published"] == 0
    assert not list(tmp_path.rglob("*.fbn"))


def test_interrupted_rename_recovers_and_never_offers_a_partial(tmp_path,monkeypatch):
    a = Store.at(tmp_path,"A")
    a.queue(dict(kind="dm",to="B",body="Please retry"))
    worker = Node(a, ["B"])
    drop = worker.drop("B")
    def unavailable(tmp, final):
        assert tmp.suffix == ".part" and final.suffix == ".fbn"
        assert tmp.parent == final.parent == drop.outbox
        raise OSError("Courier volume busy")

    with monkeypatch.context() as local:
        local.setattr("hf_ai_modem.network.node.os.replace",unavailable)
        assert not worker.poll()["ok"]
        assert not list(drop.outbox.iterdir())
    assert Node(a,["B"]).poll()["peers"]["B"]["published"] == 1
    assert len(list(drop.outbox.glob("*.fbn"))) == 1


def test_peer_and_subscription_limits(tmp_path):
    a = Store.at(tmp_path,"A")
    for invalid in ({"peers":[]}, {"peers":["A"]}, {"peers":["B"],"topics":["../x"]},
                    {"peers":["B"],"max_bytes":1023},{"peers":["B"],"retry_after":0}):
        with pytest.raises(ValueError):
            Node(a,**invalid)
    node = Node(a,["B"],topics=["field/wx"])
    assert not node.poll()["topics"]
    a.topic("field/wx",join=True)
    assert node.poll()["topics"] == ["field/wx"]


def test_offline_relay_publishes_each_message_once_across_restarts(tmp_path):
    a, hub, b = (Store.at(tmp_path, name) for name in ("A", "HUB", "B"))
    a.configure(destination="B", via="HUB")
    hub.configure(relay=True)
    na, nb = Node(a, ["HUB"]), Node(b, ["HUB"])
    nh = Node(hub, ["A", "B"])
    outbox = nh.drop("B").outbox
    for i in range(25):
        a.queue(dict(kind="dm", to="B", body=f"Offline test {i}"))
        na.poll()
        status = Node(Store.at(tmp_path, "HUB"), ["A", "B"]).poll()
        assert status["ok"] and status["peers"]["B"]["waiting"] == i + 1
        assert status["peers"]["B"]["offered_chunks"] == 1
    # A full snapshot per poll would contain 325 copies of these 25 records.
    files = list(outbox.glob("*.fbn"))
    assert sum(inspect_bundle(p.read_bytes())["chunks"] for p in files) == 25
    report = nb.poll()["peers"]["HUB"]
    assert report["received"] == 25 and not report["duplicates"]
    drive(na, nh, nb)
    assert all(m["status"] == "delivered" for m in a.snapshot()["messages"])
    assert len(b.snapshot()["messages"]) == 25
    assert not nh.poll()["peers"]["B"]["waiting"]


def test_missing_file_retried_independently_of_new_mail_or_unrelated_files(tmp_path):
    now = [1710000000]
    a, b = (Store.at(tmp_path, name, clock=lambda: now[0]) for name in ("A", "B"))
    na, nb = Node(a, ["B"], retry_after=5), Node(b, ["A"])
    outbox = na.drop("B").outbox
    unknown = outbox / "courier.notes"
    unknown.write_bytes(b"leave this alone")
    unrelated = outbox / "untracked.fbn"
    unrelated.write_bytes(b"some other worker")
    a.queue(dict(kind="mail", to="B", body="Lost"))
    na.poll()
    lost, = [p for p in outbox.glob("*.fbn") if p != unrelated]
    content = lost.read_bytes()
    lost.unlink()
    now[0] += 1
    a.queue(dict(kind="mail", to="B", body="Next"))
    assert na.poll()["peers"]["B"]["offered_chunks"] == 1
    assert not lost.exists()
    now[0] += 4
    report = Node(a, ["B"], retry_after=5).poll()["peers"]["B"]
    assert report["published"] and report["offered_chunks"] == 1
    assert lost.read_bytes() == content
    now[0] += 9
    assert not na.poll()["peers"]["B"]["published"]
    assert unknown.read_bytes() == b"leave this alone" and unrelated.read_bytes() == b"some other worker"
    unrelated.unlink()
    drive(na, nb)
    assert {m["body"] for m in b.snapshot()["messages"]} == {"Lost", "Next"}


def test_small_turn_window_allows_feedback_and_resumes_large_files(tmp_path):
    a, b = (Store.at(tmp_path, name) for name in ("A", "B"))
    na, nb = Node(a, ["B"], max_bytes=1024), Node(b, ["A"], max_bytes=1024)
    rng = random.Random(141)
    files = {}
    for _ in range(6):
        data = rng.randbytes(1400)
        msg = a.queue(dict(kind="mail", to="B", files=[
            dict(name="wx.bin", data=base64.b64encode(data).decode())]))
        files[msg["id"]] = data
    # Simulate a separate courier delivering the reverse direction first.
    b.queue(dict(kind="dm", to="A", body="Are you there?"))
    incoming = export_bundle(b, "A")
    for i in range(4):
        assert na.poll()["peers"]["B"]["waiting"] == i + 1
    assert not na.poll()["peers"]["B"]["published"]
    (na.drop("B").inbox / "incoming.fbn").write_bytes(incoming)
    report = na.poll()["peers"]["B"]
    assert report["received"] == report["offered_acks"] == report["offered_chunks"] == 1
    assert report["wire_bytes"] <= 1024
    drive(Node(Store.at(tmp_path, "A"), ["B"], max_bytes=1024), nb, passes=48)
    assert all(b.attachment(key, 0).data == data for key, data in files.items())
    assert all(m["status"] == "delivered" for station in (a, b)
               for m in station.snapshot()["messages"] if m["sender"] == station.call)


def test_failed_ack_publication_retries_immediately_after_restart(tmp_path, monkeypatch):
    a, b = (Store.at(tmp_path, name) for name in ("A", "B"))
    topic = "skywave/general"
    na, nb = Node(a, ["B"], topics=[topic]), Node(b, ["A"], topics=[topic])
    a.queue(dict(kind="post", topic=topic, body="ACK only"))
    na.poll()

    def interrupted(*args):
        raise OSError("Courier not ready")

    with monkeypatch.context() as local:
        local.setattr("hf_ai_modem.network.node._publish", interrupted)
        report = nb.poll()["peers"]["A"]
        assert report["received"] == 1 and report["errors"]
    restart = Node(Store.at(tmp_path, "B"), ["A"], topics=[topic])
    report = restart.poll()["peers"]["A"]
    assert report["published"] and report["offered_acks"] == 1
    assert na.poll()["peers"]["B"]["acked"] == 1
    drive(na, restart, passes=1)


def test_outgoing_collision_never_overwrites_another_file(tmp_path):
    now = [1710000000]
    a = Store.at(tmp_path, "A", clock=lambda: now[0])
    na = Node(a, ["B"], retry_after=1)
    a.queue(dict(kind="mail", to="B", body="Waiting"))
    na.poll()
    outgoing, = na.drop("B").outbox.glob("*.fbn")
    outgoing.write_bytes(b"foreign")
    now[0] += 1
    a.queue(dict(kind="mail", to="B", body="Unrelated"))
    report = na.poll()["peers"]["B"]
    assert report["errors"] and report["offered_chunks"] == 1
    assert outgoing.read_bytes() == b"foreign"
    outgoing.unlink()
    assert na.poll()["peers"]["B"]["published"]
