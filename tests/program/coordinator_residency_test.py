"""Serving tokens survive model truncation after READY."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import queue
import shutil
import subprocess
import tempfile
import threading

from coordinator_test import build, devices



def serving(command, error, request, before_request=None):
    with error.open("w") as log:
        child = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True)
        lines = queue.Queue()

        def pump():
            for line in child.stdout:
                lines.put(line)
            lines.put(None)

        reader = threading.Thread(target=pump, daemon=True)
        reader.start()

        def get():
            line = lines.get(timeout=30)
            assert line is not None, error.read_text()
            return line

        try:
            while not get().startswith("READY"):
                pass
            if before_request:
                before_request()
            child.stdin.write(request)
            child.stdin.flush()
            observed = []
            while True:
                line = get()
                assert not line.startswith("ERR"), (line, error.read_text())
                if line.startswith(("T ", "P ")):
                    observed.append(line.strip())
                if line.startswith("DONE"):
                    assert int(line.split()[2]) == 192, line
                    break
            child.stdin.write("QUIT\n")
            child.stdin.flush()
            child.wait(timeout=15)
            reader.join(timeout=5)
            assert child.returncode == 0, error.read_text()
            assert any(line.startswith("T ") for line in observed), observed
            return observed
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=10)
            reader.join(timeout=5)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", required=True)
    parser.add_argument("--baseline")
    parser.add_argument("--capability", type=int, default=120)
    args = parser.parse_args()
    try:
        cards = devices(args.capability)
    except OSError:
        cards = []
    if not cards:
        return 77
    engine = str(Path(args.engine).resolve())
    baseline = str(Path(args.baseline or engine).resolve())
    with tempfile.TemporaryDirectory(prefix="basalt-resident-coordinator-") as tmp, ExitStack() as stack:
        root = Path(tmp)
        original = build(str(root / "original.basalt"))
        prompt = ",".join(str(i % 3) for i in range(192))
        common = ["--gpu", str(cards[0]), "--spec", "0", "--max-context", "256"]
        request = "GEN 1 temperature=0 " + prompt + "\n"
        for mode, gpu_bytes, gpu_experts in (("cpu", 0, 0), ("gpu", 2 << 20, 32)):
            pack = root / f"{mode}.basalt"
            shutil.copy2(original, pack)
            reference = serving([baseline, "--model", str(pack), *common, "--serve", "--eos-ids", "0",
                                 "--diag-tier-vram", str(gpu_experts), "--diag-tier-frozen"],
                                root / f"{mode}-reference.log", request)
            resource = root / f"{mode}-resources.json"
            resource.write_text(json.dumps({"schema": 1, "hosts": [
                {"host": h, "ram": {"available": 1 << 30, "reserved": 128 << 20},
                 "gpus": [] if not gpu_bytes else [{"gpu": cards[0], "memory": {"available": gpu_bytes, "reserved": 0}}]}
                for h in range(2)]}))
            children, endpoints, logs = [], [], []
            try:
                for host in range(2):
                    log = stack.enter_context((root / f"{mode}-worker-{host}.log").open("w"))
                    logs.append(Path(log.name))
                    child = subprocess.Popen([engine, "worker", "--once", "--listen", "127.0.0.1:0", "--model", str(pack),
                                              "--resources", str(resource), "--host", str(host)],
                                             stdout=subprocess.PIPE, stderr=log, text=True)
                    children.append(child)
                    line = queue.Queue()
                    reader = threading.Thread(target=lambda c=child: line.put(c.stdout.readline()), daemon=True)
                    reader.start()
                    first = json.loads(line.get(timeout=15))
                    reader.join()
                    endpoints.append({"host": host, "endpoint": f"127.0.0.1:{first['port']}"})
                config = root / f"{mode}-cluster.json"
                config.write_text(json.dumps({"schema": 2, "coordinator_host": 0,
                                              "resources": str(resource), "workers": endpoints}))
                def truncate():
                    with pack.open("wb") as out:
                        out.truncate(0)

                observed = serving([engine, "--model", str(pack), *common, "--expert-cluster", str(config),
                                    "--eos-ids", "0", "--serve"], root / f"{mode}-coordinator.log", request, truncate)
                assert observed == reference, ("resident embedding tokens changed", observed, reference)
                for worker in children:
                    tail, _ = worker.communicate(timeout=15)
                    assert worker.returncode == 0, (tail, [p.read_text() for p in logs])
            finally:
                for worker in children:
                    if worker.poll() is None:
                        worker.kill()
                        worker.communicate(timeout=10)
    print("coordinator residency: CPU/GPU serving tokens match after private model truncation")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
