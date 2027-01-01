"""Native expert RPC, mixed CPU/GPU homes and window-position identity on a real tiny pack."""
import argparse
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
    parser.add_argument("--capability", type=int, default=120)
    args = parser.parse_args()
    try:
        cards = devices(args.capability)
    except OSError:
        cards = []
    if not cards:
        print("SKIP: no GPU of the build's compute capability")
        return 77
    engine = str(Path(args.engine).resolve())
    with tempfile.TemporaryDirectory(prefix="basalt-worker-compute-") as tmp:
        root = Path(tmp)
        pack = build(str(root / "tiny.basalt"))
        resources = root / "resources.json"
        resources.write_text(json.dumps({"schema": 1, "hosts": [{"host": 0,
            "ram": {"available": 1 << 30, "reserved": 256 << 20},
            "gpus": [{"gpu": cards[0], "memory": {"available": 2 << 20, "reserved": 0}}]}]}))
        options = ["--model", str(pack), "--resources", str(resources), "--host", "0"]
        child = subprocess.Popen([engine, "worker", "--once", "--listen", "127.0.0.1:0", *options],
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            lines = queue.Queue()
            reader = threading.Thread(target=lambda: lines.put(child.stdout.readline()), daemon=True)
            reader.start()
            first = json.loads(lines.get(timeout=15))
            reader.join()
            assert first["event"] == "listening"
            result = subprocess.run([engine, "worker-check", "--connect", f"127.0.0.1:{first['port']}",
                                     *options, "--execute"], capture_output=True, text=True, timeout=60)
            tail, error = child.communicate(timeout=15)
            assert result.returncode == child.returncode == 0, (result.stdout, result.stderr, tail, error)
            events = [json.loads(line) for line in result.stdout.splitlines()]
            rows = [e for e in events if e["event"] == "expert-result"]
            assert len(rows) == 8
            assert {e["tokens"] for e in rows} == {1, 2, 4, 8}
            for event in rows:
                assert event["rows"] == event["tokens"] * event["picks"]
                assert event["cpu_rows"] > 0 and event["gpu_rows"] > 0
                assert event["cpu_rows"] + event["gpu_rows"] == event["rows"]
                assert len(event["request_sha256"]) == len(event["output_sha256"]) == 64
                assert event["runtime_ready"] is False
            checked = events[-1]
            assert checked["event"] == "worker-check" and checked["released_on_close"]
            assert checked["computed_batches"] == 8
            assert checked["load"]["status"] == 1 and checked["runtime_ready"] is False
        finally:
            if child.poll() is None:
                child.kill()
                child.communicate(timeout=10)
    print("worker compute CLI: 8 mixed CPU/GPU batches passed with bitwise window-position identity")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
