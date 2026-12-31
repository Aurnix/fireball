"""Exercise the offline operator commands against isolated station roots."""
import json
import random

import pytest

from hf_ai_modem.network.__main__ import main
from hf_ai_modem.network.airtime import estimate, packet_budget
from hf_ai_modem.network.store import Store
from hf_ai_modem.network.wire import MAX_WIRE


@pytest.fixture()
def cli(tmp_path, capsys):
    def run(call, *args, root=None, error=None):
        argv = ["--root", str(root or tmp_path / "stations")]
        if call:
            argv.extend(("--station", call))
        argv.extend(str(arg) for arg in args)
        if error is not None:
            with pytest.raises(SystemExit) as exc:
                main(argv)
            assert exc.value.code == 2
            assert error in capsys.readouterr().err
            return
        assert main(argv) == 0
        return json.loads(capsys.readouterr().out)
    return run


def test_cli_mail_and_explicit_local_peer(cli, tmp_path):
    body = "Field report · 20 °C"
    path = tmp_path / "chart.bin"
    payload = random.Random(28).randbytes(74)
    path.write_bytes(payload)
    sent = cli("test1/p", "queue", "--to", "T2", "--body", body, "--file", path)
    assert sent["message"]["sender"] == "TEST1/P"
    assert sent["first_attempt"] == estimate(sent["message"]["wire_bytes"])
    cli("TEST1/P", "route", "T2", "--via", "HUB")
    cli("TEST1/P", "sync", "T2", error="No local peer")
    assert cli(None, "stations") == ["TEST1/P"]
    assert cli("TEST1/P", "status")["pending"] == 1
    assert cli("T2", "init") == {"station":"T2", "local":True}
    assert cli("TEST1/P", "route", "T2", "--direct")["routes"] == {}
    result = cli("TEST1/P", "sync", "T2")
    assert result["sent"] == result["receipts"] == 1
    assert cli("T2", "status")["unread"] == 1
    key = sent["message"]["id"]
    cli("T2", "read", key, "--out", path, error="together")
    cli("T2", "read", key, "--attachment", "-1", "--out", path, error="Attachment not found")
    cli("T2", "read", key, "--attachment", "0", "--out", path, error="File exists")
    assert path.read_bytes() == payload and cli("T2", "status")["unread"] == 1
    out = tmp_path / "received.dat"
    assert cli("T2", "read", key, "--attachment", "0", "--out", out)["body"] == body
    assert out.read_bytes() == payload and cli("T2", "status")["unread"] == 0
    assert cli("TEST1/P", "list", "--kind", "mail")[0]["status"] == "delivered"
    cli("TEST1/P", "retry", key, error="Only pending")
    assert cli("T2", "sync", "TEST1/P")["wire_bytes"] == 0


def test_cli_file_peer_has_no_local_double_or_overwrite(cli, tmp_path):
    a, b = tmp_path / "first", tmp_path / "second"
    out, back = tmp_path / "out.fbn", tmp_path / "back.fbn"
    cli("AA", "queue", "--to", "BB", "--dm", "--body", "Hello", root=a)
    preview = cli("AA", "export", "BB", out, root=a)
    assert preview == cli(None, "inspect", out, root=b)
    assert cli(None, "stations", root=b) == []
    assert cli("BB", "import", "AA", out, root=b)["received"] == 1
    original = out.read_bytes()
    cli("BB", "export", "AA", out, error="File exists", root=b)
    assert out.read_bytes() == original
    reply = cli("BB", "export", "AA", back, root=b)
    assert reply["acks"] == reply["chunks"] == 1
    assert cli("AA", "import", "BB", back, root=a)["receipts"] == 1
    assert cli("AA", "list", "--kind", "dm", root=a)[0]["status"] == "delivered"
    assert cli(None, "stations", root=a) == ["AA"]
    assert cli(None, "stations", root=b) == ["BB"]


def test_cli_channel_and_profile_flags(cli):
    for call in ("A", "B"):
        cli(call, "join", "local/weather")
    cli("A", "queue", "--topic", "local/weather", "--body", "Rain")
    assert cli("A", "sync", "B")["sent"] == 1
    assert cli("B", "status")["unread"] == 1
    assert cli("B", "leave", "local/weather")["unread"] == 0
    assert cli("B", "join", "local/weather")["unread"] == 1
    assert cli("B", "relay", "on")["relay"]
    assert not cli("B", "relay", "off")["relay"]
    cli("A", "queue", "--topic", "local/weather", "--dm", "--body", "Hi", error="--dm with --to")
    cli("A", "sync", "B", "--modem", "--wideband", "1m", error="not allowed")
    cli("A", "sync", "B", "--modem", "--snr", "30", error="require --wideband")
    cli("A", "sync", "B", "--modem", "--turnaround-ms", "99999", error="Turnaround")
    cli("A", "sync", "B", "--seed", "-1", error="seed")
    cli("A", "sync", "B", "--resume", "--individual", error="--rounds")
    cli("A", "sync", "B", "--rounds", "1", error="requires --resume")
    cli("A", "sync", "B", "--resume", "--rounds", "5", error="invalid choice")
    cli(None, "list", error="Specify --station")


def test_cli_resume_reopens_prefixes_and_skips_empty_turns(cli, tmp_path, monkeypatch):
    import hf_ai_modem.network.__main__ as operating

    def transmit(raw, sender, peer):
        return raw, dict(verified=True, wire_bytes=len(raw), transport_bytes=len(raw),
                         attempts=1, chunks=1, seconds=2.0, mcs=10)

    monkeypatch.setattr(operating, "_transport", lambda args: transmit)
    file = tmp_path / "data.bin"
    file.write_bytes(random.Random(33).randbytes(10017))
    cli("A", "queue", "--to", "B", "--file", file)
    cli("B", "init")
    r = cli("A", "sync", "B", "--resume", "--rounds", "1")
    assert r["more"] and r["outgoing"]["files"] == 1
    assert cli("A", "progress", "B")["outgoing"] == cli("B", "progress", "A")["incoming"]
    assert cli("A", "sync", "B", "--resume", "--rounds", "4")["sent"] == 1
    assert cli("A", "list")[0]["status"] == "delivered"
    assert not cli("A", "sync", "B", "--resume")["chunks"]


def test_cli_wideband_can_deliver_a_multi_packet_file(cli, tmp_path):
    out = tmp_path / "sample.bin"
    out.write_bytes(random.Random(8).randbytes(75000))
    msg = cli("MA", "queue", "--to", "CA", "--file", out)
    cli("CA", "init")
    r = cli("MA", "sync", "CA", "--individual", "--wideband", "2m", "--snr", "30")
    assert r["chunks"] == 3 and r["sent"] == r["receipts"] == 1
    assert r["transport_bytes"] == r["wire_bytes"] + 38
    peer = Store.at(tmp_path / "stations", "CA")
    assert peer.attachment(msg["message"]["id"], 0).data == out.read_bytes()


@pytest.mark.parametrize("snr", [5, 10, 15, 20])
def test_airtime_plan_matches_modem_at_slot_and_fragment_edges(snr):
    from hf_ai_modem.arq.packet import packet_capacity, plan_blocks
    from hf_ai_modem.network.radio import fragments
    from hf_ai_modem.l3_link.harq import recommend_mcs

    mcs = max(3, recommend_mcs(snr, 3, margin_db=0, max_mcs=10))
    slot = packet_capacity(mcs)
    full = 5 * slot
    assert packet_budget(snr) == full
    sizes = {1, full + 1, 2 * (full - 19), 2 * (full - 19) + 1, MAX_WIRE}
    for i in range(5):
        for n in range(4, 20):
            edge = i * slot + packet_capacity(mcs, n)
            sizes.update((edge - 1, edge, edge + 1))
    for size in sorted(sizes):
        plan = estimate(size, snr_db=snr, turnaround_ms=350)
        parts = list(fragments(bytes(size), mcs))
        blocks = sum(plan_blocks(mcs, len(chunk)) for chunk in parts)
        assert plan["chunks"] == len(parts) and plan["mcs"] == mcs
        assert plan["blocks"] == blocks
        assert plan["seconds"] == pytest.approx(blocks * .05 + len(parts) * (26 / 120 + .15 + .35))
