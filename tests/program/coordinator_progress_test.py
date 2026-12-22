"""Slow completed expert batches keep prefill alive; a missing result still trips the watchdog."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import queue
import socket
import struct
import subprocess
import tempfile
import threading

from coordinator_test import build, devices

HEADER = struct.Struct("<8sHHI16sQ")


class Worker:
    def __init__(self, hold):
        self.hold = hold
        self.stop = threading.Event()
        self.listener = socket.socket()
        self.listener.bind(("127.0.0.1", 0))
        self.listener.listen(1)
        self.listener.settimeout(.2)
        self.port = self.listener.getsockname()[1]
        self.stream = None
        self.batches = 0
        self.samples = 0
        self.error = None
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.stop.set()
        if self.stream is not None:
            try:
                self.stream.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        self.listener.close()
        self.thread.join(timeout=5)
        assert not self.thread.is_alive(), "mock worker did not stop"
        assert self.error is None, self.error

    def read(self, count):
        out = bytearray()
        while len(out) < count:
            data = self.stream.recv(count - len(out))
            if not data:
                raise EOFError
            out += data
        return bytes(out)

    def run(self):
        try:
            while not self.stop.is_set():
                try:
                    self.stream, _ = self.listener.accept()
                    break
                except socket.timeout:
                    continue
            if self.stream is None:
                return
            self.stream.settimeout(20)
            while not self.stop.is_set():
                magic, version, kind, size, session, ticket = HEADER.unpack(self.read(40))
                assert magic == b"BASALTX1" and version == 2 and size <= 2 << 20
                payload = self.read(size)
                if kind == 1:
                    identity = payload
                    reply_kind = 2
                elif kind == 8:
                    _, count, source = struct.unpack_from("<IQQ", identity, 128)
                    allocation = (source + 4095) & ~4095
                    payload = struct.pack("<IIQQQQ", 1, 1, source, 0, 0, 0)
                    payload += struct.pack("<iIQQQQQQ", -1, count, allocation, source, 128 << 20,
                                           1 << 30, (1 << 30) - allocation, (1 << 30) - allocation)
                    reply_kind = 9
                elif kind == 10:
                    _, width, tokens, picks, count = struct.unpack_from("<IIIII", payload)
                    assert 1 <= tokens <= 8 and 1 <= picks <= 8 and count <= 64
                    assert len(payload) == 20 + count * 8 + tokens * width * 4
                    rows = [struct.unpack_from("<II", payload, 20 + r * 8)[1] for r in range(count)]
                    self.batches += 1
                    if self.hold:
                        host = struct.unpack_from("<I", identity, 128)[0]
                        for sequence in range(1, 16):
                            sample = struct.pack("<IIQIIIQQI", 1, host, sequence, 0, 0, 0xffffffff,
                                                 0xffffffffffffffff, 0xffffffffffffffff, 0)
                            self.stream.sendall(HEADER.pack(magic, version, 12, len(sample), session, ticket) + sample)
                            self.samples += 1
                            if self.stop.wait(1):
                                return
                    elif self.stop.wait(.125):
                        return
                    payload = struct.pack("<IIQQQQII", width, count, 125000, 0, 0, 0, count, 0)
                    payload += struct.pack("<" + "I" * count, *rows) + bytes(count * width * 4)
                    reply_kind = 11
                elif kind == 3:
                    reply_kind = 4
                else:
                    assert kind == 5
                    self.stream.sendall(HEADER.pack(magic, version, 6, 0, session, ticket))
                    return
                self.stream.sendall(HEADER.pack(magic, version, reply_kind, len(payload), session, ticket) + payload)
        except (EOFError, OSError):
            pass
        except BaseException as error:
            self.error = repr(error)
        finally:
            if self.stream is not None:
                self.stream.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", required=True)
    parser.add_argument("--capability", type=int, default=120)
    args = parser.parse_args()
    try:
        cards = devices(args.capability)
    except OSError:
        cards = []
    if not cards:
        return 77
    engine = str(Path(args.engine).resolve())
    with tempfile.TemporaryDirectory(prefix="basalt-coordinator-progress-") as tmp:
        root = Path(tmp)
        pack = build(str(root / "tiny.basalt"))
        resource = root / "resources.json"
        resource.write_text(json.dumps({"schema": 1, "hosts": [
            {"host": h, "ram": {"available": 1 << 30, "reserved": 128 << 20}, "gpus": []} for h in range(2)]}))
        for hold in (False, True):
            with ExitStack() as stack:
                workers = [stack.enter_context(Worker(hold)) for _ in range(2)]
                config = root / "cluster.json"
                config.write_text(json.dumps({"schema": 2, "coordinator_host": 0, "resources": str(resource), "workers": [
                    {"host": h, "endpoint": f"127.0.0.1:{worker.port}"} for h, worker in enumerate(workers)]}))
                error_path = root / "engine.log"
                child = subprocess.Popen([engine, "--model", str(pack), "--gpu", str(cards[0]),
                    "--expert-cluster", str(config), "--spec", "0", "--max-context", "512",
                    "--stall-seconds", "3", "--eos-ids", "0", "--serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                    stderr=stack.enter_context(error_path.open("w")), text=True, bufsize=1)
                lines = queue.Queue()

                def read():
                    for line in child.stdout:
                        lines.put(line)
                    lines.put(None)

                reader = threading.Thread(target=read, daemon=True)
                reader.start()
                output = []
                try:
                    while True:
                        try:
                            line = lines.get(timeout=20)
                        except queue.Empty:
                            raise AssertionError((hold, [w.batches for w in workers], "".join(output),
                                                  error_path.read_text())) from None
                        assert line is not None, error_path.read_text()
                        output.append(line)
                        if line.startswith("READY"):
                            break
                    prompt = ",".join(str(i % 3) for i in range(256))
                    child.stdin.write("GEN 1 temperature=0 " + prompt + "\n")
                    child.stdin.flush()
                    while True:
                        try:
                            line = lines.get(timeout=20)
                        except queue.Empty:
                            raise AssertionError((hold, [w.batches for w in workers], "".join(output),
                                                  error_path.read_text())) from None
                        if line is None:
                            break
                        output.append(line)
                        assert not line.startswith("ERR"), (line, error_path.read_text())
                        if line.startswith("DONE"):
                            assert not hold, "a withheld result completed inference"
                            assert int(line.split()[1]) <= 1 and line.split()[2] == "256", line
                            child.stdin.write("QUIT\n")
                            child.stdin.flush()
                    child.wait(timeout=10)
                    reader.join(timeout=2)
                    assert sum(w.batches for w in workers) > 0, "no remote batch reached the worker"
                    if hold:
                        assert sum(w.samples for w in workers) >= 2, "telemetry must not mask a compute stall"
                        assert child.returncode == 70 and "no progress for 3 s" in error_path.read_text(), (
                            child.returncode, "".join(output), error_path.read_text())
                    else:
                        assert child.returncode == 0 and any(l.startswith("DONE") for l in output), (
                            child.returncode, "".join(output), error_path.read_text())
                        assert sum(w.batches for w in workers) >= 64
                finally:
                    if child.poll() is None:
                        child.kill()
                    child.wait(timeout=10)
                    reader.join(timeout=2)
    print("coordinator progress: slow completed batches survive; a missing result triggers watchdog exit 70")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
