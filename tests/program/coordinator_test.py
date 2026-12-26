"""Complete GLM generation through two native expert workers, with exact local-reference logits."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import threading

SOURCE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(SOURCE / "tools"), str(SOURCE / "tools/convert")]
from glm5next_tiny_pack import build  # noqa: E402
from glm_peer_start_test import devices  # noqa: E402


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
    with tempfile.TemporaryDirectory(prefix="basalt-coordinator-") as tmp, ExitStack() as stack:
        root = Path(tmp)
        pack = build(str(root / "tiny.basalt"))
        trace = root / "reference.trace"
        common = ["--model", str(pack), "--gpu", str(cards[0]), "--spec", "0", "--max-context", "64",
                  "--max-new", "32", "--tokens", "0,1,2", "--diag-gpu-check"]
        for mode, gpu_bytes, gpu_experts in (("cpu", 0, 0), ("gpu", 2 << 20, 32)):
            reference = subprocess.run([baseline, *common, "--diag-tier-vram", str(gpu_experts),
                                        "--diag-tier-frozen", "--diag-gpu-trace", str(trace)],
                                       capture_output=True, text=True, timeout=60)
            assert reference.returncode == 0, (reference.stdout, reference.stderr)
            resource = root / f"{mode}-resources.json"
            resource.write_text(json.dumps({"schema": 1, "hosts": [
                {"host": h, "ram": {"available": 1 << 30, "reserved": 128 << 20},
                 "gpus": [] if not gpu_bytes else [{"gpu": cards[0], "memory": {"available": gpu_bytes, "reserved": 0}}]}
                for h in range(2)]}))
            children, endpoints, logs = [], [], []
            try:
                for host in range(2):
                    log = root / f"{mode}-{host}.log"
                    logs.append(log)
                    child = subprocess.Popen([engine, "worker", "--once", "--listen", "127.0.0.1:0", "--model", str(pack),
                                              "--resources", str(resource), "--host", str(host)],
                                             stdout=subprocess.PIPE, stderr=stack.enter_context(log.open("w")), text=True)
                    children.append(child)
                    lines = queue.Queue()
                    reader = threading.Thread(target=lambda c=child: lines.put(c.stdout.readline()), daemon=True)
                    reader.start()
                    first = json.loads(lines.get(timeout=15))
                    reader.join()
                    endpoints.append({"host": host, "endpoint": f"127.0.0.1:{first['port']}"})
                config = root / f"{mode}-cluster.json"
                config.write_text(json.dumps({"schema": 2, "coordinator_host": 0, "resources": str(resource), "workers": endpoints}))
                observed = root / f"{mode}.trace"
                result = subprocess.run([engine, *common, "--expert-cluster", str(config), "--diag-gpu-ref", str(trace),
                                         "--diag-gpu-trace", str(observed)], capture_output=True, text=True, timeout=90)
                print(result.stdout, end="")
                if result.returncode:
                    print(result.stderr, file=sys.stderr)
                assert result.returncode == 0, result.stderr
                assert observed.read_bytes() == trace.read_bytes(), f"{mode}: complete-model logits changed"
                assert "coordinator admitted context=64" in result.stderr
                assert "coordinator holds no main expert weights" in result.stderr
                for child in children:
                    tail, _ = child.communicate(timeout=15)
                    assert child.returncode == 0, (tail, [p.read_text() for p in logs])
            finally:
                for child in children:
                    if child.poll() is None:
                        child.kill()
                        child.communicate(timeout=10)
    print("coordinator: CPU/GPU two-worker complete-model logits and 32 greedy steps match the local reference bitwise")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
