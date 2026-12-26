"""Native worker bootstrap, independent hashlib identities and malformed/fragmented TCP streams."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import queue
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading

SOURCE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(SOURCE / "tools"), str(SOURCE / "tools/convert")]
from model_file import ModelFile  # noqa: E402
from glm5next_tiny_pack import build  # noqa: E402

HEADER = struct.Struct("<8sHHI16sQ")
SESSION = bytes(range(1, 17))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", required=True)
    args = parser.parse_args()
    engine = str(Path(args.engine).resolve())
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    cases = 0
    with tempfile.TemporaryDirectory(prefix="basalt-worker-control-") as tmp:
        root = Path(tmp)
        pack = build(str(root / "tiny.basalt"))
        source = ModelFile(str(pack))
        resources = {"schema": 1, "hosts": [
            {"host": i, "ram": {"available": 1 << 40, "reserved": 1 << 30}, "gpus": []} for i in (0, 1)]}
        snapshot = root / "resources.json"
        snapshot.write_text(json.dumps(resources))
        options = ["--model", str(pack), "--resources", str(snapshot), "--host", "1"]
        planned = subprocess.run([engine, "plan-experts", *options[:4]], capture_output=True, text=True,
                                 env=environment, check=True, timeout=10)
        plan = json.loads(planned.stdout)
        # Construct the native identity without the native hash or serialization helpers.
        layout_bytes = bytearray()
        blobs = []
        experts = json.loads(source.read("meta"))["geometry"]["expert_count"]
        for set_id, name in enumerate(("experts.layout", "mtp/experts.layout")):
            raw = source.read(name) if name in source.names() else b""
            layout_bytes += struct.pack("<Q", len(raw)) + raw
            for line in raw.decode().splitlines():
                if not line or line.startswith("#"):
                    continue
                row = line.split()
                blobs += [(set_id, int(row[0]), e, int(row[4])) for e in range(experts)]
        catalog = hashlib.sha256(layout_bytes).digest() + struct.pack("<Q", len(blobs))
        catalog += b"".join(struct.pack("<IIIQ", *blob) for blob in sorted(blobs))
        owners = struct.pack("<Q", len(plan["owners"]))
        owners += b"".join(struct.pack("<IIIII", 0, o["layer"], o["expert"], o["host"], o["gpu"] & 0xffffffff)
                           for o in plan["owners"])
        owned = [o for o in plan["owners"] if o["host"] == 1]
        sizes = {(s, layer, e): size for s, layer, e, size in blobs}
        with pack.open("rb") as f:
            pack_hash = hashlib.sha256(f.read(65536)).digest()
        identity = pack_hash + hashlib.sha256(source.read("meta")).digest() + hashlib.sha256(catalog).digest()
        identity += hashlib.sha256(owners).digest() + struct.pack("<IQQ", 1, len(owned),
                    sum(sizes[(0, o["layer"], o["expert"])] for o in owned))
        version = subprocess.check_output([engine, "--version"], env=environment).strip()
        identity += hashlib.sha256(version).digest()
        assert len(identity) == 180

        def start(persistent=False):
            extra = [] if persistent else ["--once"]
            child = subprocess.Popen([engine, "worker", *extra, "--listen", "127.0.0.1:0", *options],
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=environment)
            lines = queue.Queue()
            reader = threading.Thread(target=lambda: lines.put(child.stdout.readline()), daemon=True)
            reader.start()
            try:
                line = lines.get(timeout=10)
                reader.join()
                event = json.loads(line)
                assert event["event"] == "listening" and event["runtime_ready"] is False
                return child, event["port"]
            except BaseException:
                child.kill()
                child.communicate(timeout=5)
                raise

        def finish(child, code):
            nonlocal cases
            try:
                stdout, stderr = child.communicate(timeout=5)
                assert child.returncode == code, (child.returncode, code, stdout, stderr)
                if not code:
                    assert json.loads(stdout)["event"] == "closed"
                else:
                    assert "error:" in stderr
                cases += 1
            except BaseException:
                child.kill()
                child.communicate(timeout=5)
                raise

        def send(sock, kind, payload=b"", ticket=0, session=SESSION):
            sock.sendall(HEADER.pack(b"BASALTX1", 2, kind, len(payload), session, ticket) + payload)

        def exact(sock, count):
            out = bytearray()
            while len(out) < count:
                part = sock.recv(count - len(out))
                assert part, "unexpected EOF"
                out += part
            return bytes(out)

        def receive(sock):
            for _ in range(32):
                magic, version, kind, size, session, ticket = HEADER.unpack(exact(sock, HEADER.size))
                assert magic == b"BASALTX1" and version == 2 and size <= 2 << 20
                payload = exact(sock, size)
                if kind != 12:
                    return kind, payload, session, ticket
                schema, host, sequence = struct.unpack_from("<IIQ", payload)
                assert 48 <= size <= 16384 and schema == 1 and host == 1 and sequence > 0
            raise AssertionError("unbounded telemetry stream")

        refused = subprocess.run([engine, "worker", "--listen", "0.0.0.0:0", *options],
                                 capture_output=True, text=True, env=environment, timeout=5)
        assert refused.returncode and "--allow-remote" in refused.stderr

        def hello(sock):
            send(sock, 1, identity)
            assert receive(sock) == (2, identity, SESSION, 0)

        child, port = start(persistent=True)
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=3) as sock:
                send(sock, 1, identity[:-1] + bytes([identity[-1] ^ 1]))
                assert receive(sock)[0] == 7
            for _ in range(2):
                with socket.create_connection(("127.0.0.1", port), timeout=3) as sock:
                    hello(sock)
                    send(sock, 5, ticket=1)
                    assert receive(sock)[0] == 6
            assert child.poll() is None
        finally:
            child.kill()
            _, warnings = child.communicate(timeout=5)
        assert "no password" in warnings and "encryption" in warnings

        child, port = start()
        checked = subprocess.run([engine, "worker-check", "--connect", f"127.0.0.1:{port}", *options],
                                 capture_output=True, text=True, env=environment, timeout=10)
        assert checked.returncode == 0, checked.stderr
        report = json.loads(checked.stdout)
        assert report["handshake_ok"] and report["runtime_ready"] is False
        assert report["pack_sha256"] == pack_hash.hex()
        assert [s["bytes"] for s in report["samples"]] == [0, 1, 131072, 1048576, 2097152]
        finish(child, 0)

        child, port = start()
        checked = subprocess.run([engine, "worker-check", "--connect", f"127.0.0.1:{port}", *options, "--load"],
                                 capture_output=True, text=True, env=environment, timeout=15)
        assert checked.returncode == 2 and "refused resident loading" in checked.stderr
        assert json.loads(checked.stdout)["load"]["status"] == 2
        finish(child, 2)

        child, port = start()
        with socket.create_connection(("127.0.0.1", port), timeout=3) as sock:
            frame = HEADER.pack(b"BASALTX1", 2, 1, len(identity), SESSION, 0) + identity
            for byte in frame:
                sock.sendall(bytes([byte]))
            assert receive(sock) == (2, identity, SESSION, 0)
            for ticket, size in enumerate((0, 1, 131072, 1048576, 2097152), 1):
                payload = (bytes(range(256)) * ((size + 255) // 256))[:size]
                send(sock, 3, payload, ticket)
                assert receive(sock) == (4, payload, SESSION, ticket)
            send(sock, 5, ticket=6)
            assert receive(sock) == (6, b"", SESSION, 6)
        finish(child, 0)

        for mode in ("oversize", "version", "partial-header", "partial-body", "duplicate", "foreign-session", "before-hello"):
            child, port = start()
            with socket.create_connection(("127.0.0.1", port), timeout=3) as sock:
                if mode in ("duplicate", "foreign-session"):
                    hello(sock)
                if mode == "oversize":
                    sock.sendall(HEADER.pack(b"BASALTX1", 2, 3, (2 << 20) + 1, SESSION, 1))
                elif mode == "version":
                    sock.sendall(HEADER.pack(b"BASALTX1", 99, 1, len(identity), SESSION, 0))
                elif mode == "partial-header":
                    sock.sendall(b"BASAL")
                    sock.shutdown(socket.SHUT_WR)
                elif mode == "partial-body":
                    sock.sendall(HEADER.pack(b"BASALTX1", 2, 1, len(identity), SESSION, 0) + identity[:5])
                    sock.shutdown(socket.SHUT_WR)
                else:
                    if mode == "duplicate":
                        send(sock, 3, ticket=1)
                        assert receive(sock)[0] == 4
                    send(sock, 3, ticket=1, session=bytes(reversed(SESSION)) if mode == "foreign-session" else SESSION)
                    assert receive(sock)[0] == 7
            finish(child, 2)

        child, port = start()
        original_meta = source.read("meta")
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=3) as sock:
                hello(sock)
                changed_meta = original_meta.replace(b'"name":', b'"nAme":', 1)
                assert changed_meta != original_meta
                with pack.open("r+b") as f:
                    f.seek(source.section("meta")[0])
                    f.write(changed_meta)
                send(sock, 8, ticket=1)
                kind, payload, session, ticket = receive(sock)
                assert kind == 9 and session == SESSION and ticket == 1
                assert struct.unpack_from("<I", payload)[0] == 2
            finish(child, 2)
        finally:
            with pack.open("r+b") as f:
                f.seek(source.section("meta")[0])
                f.write(original_meta)

        changed = copy.deepcopy(resources)
        changed["hosts"][1]["ram"]["available"] = changed["hosts"][1]["ram"]["reserved"]
        altered_snapshot = root / "other-resources.json"
        altered_snapshot.write_text(json.dumps(changed))
        variants = [(options[:4] + ["--host", "0"]),
                    ["--model", str(pack), "--resources", str(altered_snapshot), "--host", "1"]]
        # Hash actual metadata/layout bytes, including when the container header is unchanged.
        for section in ("meta", "experts.layout"):
            target = root / (section.replace(".", "-") + "-altered.basalt")
            shutil.copyfile(pack, target)
            raw = bytearray(source.read(section))
            if section == "meta":
                name = json.loads(raw)["name"].encode()
                position = raw.find(name)
                assert position >= 0
                raw[position] = ord("X") if raw[position] != ord("X") else ord("Y")
            else:
                position = raw.index(b"\n") - 1
                raw[position] = ord("]") if raw[position] != ord("]") else ord(")")
            with target.open("r+b") as f:
                f.seek(source.section(section)[0])
                f.write(raw)
            variants.append(["--model", str(target), *options[2:]])
        for variant in variants:
            child, port = start()
            r = subprocess.run([engine, "worker-check", "--connect", f"127.0.0.1:{port}", *variant],
                               capture_output=True, text=True, env=environment, timeout=10)
            assert r.returncode == 2 and not r.stdout and "rejected" in r.stderr, r.stderr
            finish(child, 2)
    print(f"worker control CLI: {cases} cases passed without visible GPUs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
