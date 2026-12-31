"""Real TLS 1.3 over ephemeral loopback sockets, using only test-generated credentials."""
import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
from queue import Queue
import random
import shutil
import socket
import ssl
import subprocess
from time import monotonic

import pytest

from hf_ai_modem.network import server
from hf_ai_modem.network.store import Store


@pytest.fixture(scope="module")
def pki(tmp_path_factory):
    native = Path("C:/Program Files/Git/mingw64/bin/openssl.exe")
    exe = str(native) if os.name == "nt" and native.is_file() else shutil.which("openssl")
    if not exe:
        pytest.skip("TLS fixture generation requires the OpenSSL command-line tool")
    root = tmp_path_factory.mktemp("temporary-pki")
    cfg = root / "openssl.cnf"
    cfg.write_text("[req]\ndistinguished_name=dn\n[dn]\n", encoding="ascii")

    def run(*args):
        subprocess.run([exe, *args], cwd=root, env=dict(os.environ, OPENSSL_CONF=str(cfg)),
                       stdin=subprocess.DEVNULL, capture_output=True, check=True, timeout=10)

    def request(name, *args):
        run("req", "-new", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1",
            "-nodes", "-keyout", name + ".key", "-subj", "/CN=" + name, *args)

    for ca in ("issuer", "other-ca"):
        request(ca, "-x509", "-days", "1", "-out", ca + ".pem",
                "-addext", "basicConstraints=critical,CA:TRUE",
                "-addext", "keyUsage=critical,keyCertSign,cRLSign",
                "-addext", "subjectKeyIdentifier=hash")
    pins = {}
    for serial, name in enumerate(("HUB", "ALICE", "BOB", "OTHER"), 2):
        request(name, "-out", name + ".csr")
        ext = root / "leaf.cnf"
        usage = "serverAuth" if name == "HUB" else "clientAuth"
        ext.write_text(f"basicConstraints=critical,CA:FALSE\nkeyUsage=critical,digitalSignature\n"
                       f"extendedKeyUsage={usage}\nsubjectAltName=DNS:node.test\n"
                       "authorityKeyIdentifier=keyid\nsubjectKeyIdentifier=hash\n", encoding="ascii")
        ca = "other-ca" if name == "OTHER" else "issuer"
        run("x509", "-req", "-in", name + ".csr", "-CA", ca + ".pem", "-CAkey", ca + ".key",
            "-set_serial", str(serial), "-days", "1", "-out", name + ".pem", "-extfile", ext.name)
        der = ssl.PEM_cert_to_DER_cert((root / (name + ".pem")).read_text("ascii"))
        pins[name] = hashlib.sha256(der).hexdigest()
    return root, pins


@pytest.fixture
def setup(tmp_path, pki):
    root, pins = pki

    def make(name, peers=None, *, cert=None, ca="issuer", **options):
        cert = cert or name
        store = Store.at(tmp_path, name)
        if peers is None:
            peers = {"ALICE": {}} if name == "HUB" else {"HUB": {}}
        data = {k: dict({"sha256": pins.get(k)}, **v) for k, v in peers.items()}
        cfg = tmp_path / (name + ".json")
        cfg.write_text(json.dumps(dict(ca=str(root / (ca + ".pem")), cert=str(root / (cert + ".pem")),
                                       key=str(root / (cert + ".key")), peers=data)), encoding="ascii")
        return server.Endpoint(store, cfg, server=name == "HUB", **options)

    return make


@contextmanager
def _listening(hub, *, reject=False):
    """No existing port or service is contacted, even in failure cases."""
    with socket.create_server(("127.0.0.1", 0)) as listener, ThreadPoolExecutor(1) as workers:
        listener.settimeout(4)

        def handle():
            conn, _ = listener.accept()
            with conn:
                return hub.respond(conn)

        job = workers.submit(handle)
        yield listener.getsockname()[1], job
        if reject:
            with pytest.raises((ValueError, OSError)):
                job.result(timeout=5)
        else:
            job.result(timeout=5)


def _poll(hub, client):
    with _listening(hub) as (port, job):
        local = client.poll("HUB", "node.test", port=port)
        remote = job.result(timeout=5)
        assert local["received_bytes"] == remote["sent_bytes"]
        assert local["sent_bytes"] == remote["received_bytes"]
        return local, remote


def _send(station, to="HUB", payload=None):
    files = [] if payload is None else [dict(name="data.bin", data=base64.b64encode(payload).decode())]
    return station.store.queue(dict(kind="mail", body="Mailbox test", to=to, files=files))


def test_poll_cli_and_receipt_followup(setup, tmp_path, capsys):
    a, hub = setup("ALICE"), setup("HUB")
    _send(a)
    _send(hub, "ALICE")
    with _listening(hub) as (port, _):
        assert server.main(["--root", str(tmp_path), "--station", "ALICE", "--config",
                            str(tmp_path / "ALICE.json"), "poll", "--peer", "HUB",
                            "--hostname", "node.test", "--port", str(port)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["received"] == report["acked"] == report["receipts"] == 1
    assert _poll(hub, a)[1]["receipts"] == 1
    for endpoint in (a, hub):
        assert sorted(m["status"] for m in endpoint.store.snapshot()["messages"]) == ["delivered", "received"]
    assert _poll(hub, a)[0]["received"] == 0


def test_listener_cli_uses_loopback_and_recovers_after_failed_handshake(setup, tmp_path, monkeypatch, capsys):
    a = setup("ALICE")
    setup("HUB")
    _send(a)
    port = Queue()
    create = socket.create_server

    @contextmanager
    def fixture(address, **kwargs):
        assert address == ("127.0.0.1", 7943)
        with create(("127.0.0.1", 0), **kwargs) as listener:
            listener.settimeout(5)
            port.put(listener.getsockname()[1])

            class TwoConnections:
                count = 0

                def accept(self):
                    if self.count == 2:
                        raise KeyboardInterrupt
                    self.count += 1
                    return listener.accept()

            yield TwoConnections()

    monkeypatch.setattr(server.socket, "create_server", fixture)
    with ThreadPoolExecutor(1) as executor:
        job = executor.submit(server.main, ["--root", str(tmp_path), "--station", "HUB", "--config",
                                            str(tmp_path / "HUB.json"), "serve"])
        number = port.get(timeout=5)
        with socket.create_connection(("127.0.0.1", number), timeout=3) as sock:
            sock.sendall(b"wrong protocol")
        assert a.poll("HUB", "node.test", port=number)["receipts"] == 1
        assert job.result(timeout=5) == 0
    captured = capsys.readouterr()
    assert "rejected" in json.loads(captured.err)
    assert json.loads(captured.out.splitlines()[-1])["received"] == 1


def test_relay_mailbox_and_return_receipts_across_restarts(setup):
    hub = setup("HUB", {"ALICE": {"accept_relay": True}, "BOB": {"accept_relay": True}})
    hub.store.configure(relay=True)
    a = setup("ALICE", {"HUB": {"trust_relay": True}})
    a.store.configure(destination="BOB", via="HUB")
    _send(a, "BOB")
    assert _poll(hub, a)[1]["relayed"] == 1
    assert not hub.store.snapshot()["messages"]
    assert a.store.snapshot()["messages"][0]["status"] == "forwarded"
    b = setup("BOB", {"HUB": {"trust_relay": True}})
    assert _poll(hub, b)[0]["received"] == 1
    assert b.store.snapshot()["messages"][0]["hops"] == ["HUB"]
    assert _poll(hub, setup("BOB", {"HUB": {"trust_relay": True}}))[1]["relayed"] == 1
    assert _poll(hub, a)[0]["receipts"] == 1
    assert a.store.snapshot()["messages"][0]["status"] == "delivered"


def test_resume_negotiates_smaller_budget_each_poll(setup):
    payload = random.Random(42).randbytes(2900)
    a, hub = setup("ALICE"), setup("HUB", max_bytes=1024)
    msg = _send(a, payload=payload)
    partial = []
    for _ in range(4):
        report, remote = _poll(hub, setup("ALICE"))
        assert max(report["sent_bytes"], report["received_bytes"]) <= 1024
        partial.append(remote["partial_bytes"])
    assert partial == [925, 1850, 2775, 0]
    assert hub.store.attachment(msg["id"], 0).data == payload
    assert a.store.snapshot()["messages"][0]["status"] == "delivered"


def test_channels_require_shared_explicit_permission(setup):
    topic = "skywave/general"
    a = setup("ALICE")
    a.store.queue(dict(kind="post", topic=topic, body="Net is open"))
    hub = setup("HUB")
    assert _poll(hub, a)[1]["received"] == 0
    a = setup("ALICE", {"HUB": {"topics": [topic]}})
    with _listening(hub, reject=True) as (port, _), pytest.raises(OSError):
        a.poll("HUB", "node.test", port=port)
    assert not hub.store.snapshot()["messages"]
    hub = setup("HUB", {"ALICE": {"topics": [topic]}})
    assert _poll(hub, a)[1]["received"] == 1


def test_relay_requires_station_and_link_policy(setup):
    a = setup("ALICE", {"HUB": {"trust_relay": True}})
    a.store.configure(destination="BOB", via="HUB")
    _send(a)
    _send(a, "BOB")
    hub = setup("HUB")
    hub.store.configure(relay=True)
    with _listening(hub, reject=True) as (port, _), pytest.raises(OSError):
        a.poll("HUB", "node.test", port=port)
    assert not hub.store.snapshot()["messages"] and not hub.store.snapshot()["transit"]
    hub = setup("HUB", {"ALICE": {"accept_relay": True}})
    hub.store.configure(relay=False)
    with _listening(hub, reject=True) as (port, _), pytest.raises(OSError):
        a.poll("HUB", "node.test", port=port)
    assert not hub.store.snapshot()["messages"] and not hub.store.snapshot()["transit"]
    with _listening(hub, reject=True) as (port, _), pytest.raises(ValueError, match="trusted relay"):
        setup("ALICE").poll("HUB", "node.test", port=port)


@pytest.mark.parametrize("n", [0, 2000])
def test_reject_untrusted_forwarded_author_even_in_partial(setup, n):
    hub = setup("HUB", {"ALICE": {"accept_relay": True}, "BOB": {}})
    hub.store.configure(relay=True)
    a = setup("ALICE", {"HUB": {"trust_relay": True}})
    a.store.configure(destination="BOB", via="HUB")
    _send(a, "BOB", random.Random(1).randbytes(n))
    _poll(hub, a)
    b = setup("BOB", max_bytes=1024)
    with _listening(hub) as (port, _), pytest.raises(ValueError, match="trusted relay"):
        b.poll("HUB", "node.test", port=port)
    assert not b.store.snapshot()["messages"] and not b.store.snapshot()["receipts"]


@pytest.mark.parametrize("fault", ["server-pin", "client-pin", "wrong-call", "client-ca", "server-ca", "name"])
def test_tls_identity_required_before_data(setup, fault):
    hub = setup("HUB", {"BOB": {}} if fault == "client-pin" else None)
    a = setup("ALICE")
    if fault == "server-pin":
        a = setup("ALICE", {"HUB": {"sha256": "0" * 64}})
    if fault == "wrong-call":
        a = setup("BOB", cert="ALICE")
    if fault == "client-ca":
        hub = setup("HUB", {"OTHER": {}})
        a = setup("OTHER")
    if fault == "server-ca":
        a = setup("ALICE", ca="other-ca")
    _send(a)
    with _listening(hub, reject=True) as (port, _), pytest.raises((ValueError, OSError)):
        a.poll("HUB", "other.test" if fault == "name" else "node.test", port=port)
    assert not hub.store.snapshot()["messages"]
    assert a.store.snapshot()["messages"][0]["status"] == "queued"


def test_frame_limit_and_deadline(setup):
    a, hub = setup("ALICE"), setup("HUB", max_bytes=1024, timeout=1)
    with _listening(hub, reject=True) as (port, _):
        with socket.create_connection(("127.0.0.1", port), timeout=3) as raw:
            with a.context.wrap_socket(raw, server_hostname="node.test") as tls:
                stream = server._Stream(tls, monotonic() + 3)
                stream.read(server._READY.size)
                stream.send(server._FRAME.pack(b"FBQ\x01", 1024, 1025))
                with pytest.raises(OSError):
                    stream.read(1)
    with _listening(hub, reject=True) as (port, job):
        with socket.create_connection(("127.0.0.1", port), timeout=3):
            with pytest.raises(TimeoutError):
                job.result(timeout=3)
    assert not hub.store.snapshot()["messages"]


def test_configuration_fails_closed(setup, tmp_path):
    a = setup("ALICE")
    for peers in ({"HUB": {"topics": ["*"]}}, {"HUB": {"trust_relay": 1}},
                  {"HUB": {"sha256": "bad"}}, {"ALICE": {}}, {"HUB": {"typo": True}},
                  {"HUB": {"sha256": "0"*64}, "BOB": {"sha256": "0"*64}}):
        with pytest.raises(ValueError):
            setup("ALICE", peers)
    cfg = tmp_path / "duplicate.json"
    cfg.write_text('{"peers":{},"peers":{}}')
    with pytest.raises(ValueError, match="Duplicate"):
        server.Endpoint(a.store, cfg)
    for args in (dict(timeout=0), dict(max_bytes=1), dict(timeout=61)):
        with pytest.raises(ValueError):
            setup("ALICE", **args)
    with pytest.raises(ValueError):
        a.poll("BOB", "node.test")
    with pytest.raises(ValueError):
        a.poll("HUB", "node.test", address="not-a-numeric-address")
