"""Exercise metadata-only placement through the native command, including broken packs and resource snapshots."""
import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

SOURCE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SOURCE / "tools"))
sys.path.insert(0, str(SOURCE / "tools/convert"))
from model_file import ModelFile, ModelWriter  # noqa: E402
from glm5next_tiny_pack import build  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", required=True)
    args = parser.parse_args()
    engine = str(Path(args.engine).resolve())
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    cases = 0
    with tempfile.TemporaryDirectory(prefix="basalt-owner-plan-") as tmp:
        root = Path(tmp)
        pack = build(str(root / "tiny.basalt"))
        source = ModelFile(str(pack))
        layout = source.read("experts.layout").decode().splitlines()
        rows = [line.split() for line in layout if line and not line.startswith("#")]
        meta = json.loads(source.read("meta"))
        experts = meta["geometry"]["expert_count"]
        sizes = {int(row[0]): int(row[4]) for row in rows}
        expected = {(layer, expert) for layer in sizes for expert in range(experts)}
        resources = {"schema": 1, "hosts": [
            {"host": 0, "ram": {"available": 1 << 40, "reserved": 1 << 30}, "gpus": []},
            {"host": 1, "ram": {"available": 1 << 40, "reserved": 1 << 30}, "gpus": []}]}
        snapshot = root / "resources.json"

        def run(data, model=pack, code=0, contains=None, extra=()):
            nonlocal cases
            snapshot.write_text(json.dumps(data))
            result = subprocess.run([engine, "plan-experts", "--model", str(model), "--resources", str(snapshot), *extra],
                                    env=environment, capture_output=True, text=True, timeout=20)
            assert result.returncode == code, (result.returncode, code, result.stderr)
            if code:
                assert not result.stdout, result.stdout
                assert "error:" in result.stderr, result.stderr
                if contains:
                    assert contains in result.stderr, result.stderr
            cases += 1
            return json.loads(result.stdout) if not code else None

        report = run(resources)
        assert report["runtime_ready"] is False and report["replicas"] == []
        assert report["expert_count"] == len(expected)
        assert report["expert_bytes"] == sum(sizes.values()) * experts
        assert report["excluded_draft_count"] == experts
        homes = {(owner["layer"], owner["expert"]) for owner in report["owners"]}
        assert homes == expected and len(report["owners"]) == len(expected)
        for pool in report["pools"]:
            owners = [o for o in report["owners"] if (o["host"], o["gpu"]) == (pool["host"], pool["gpu"])]
            used = sum((sizes[o["layer"]] + 63) // 64 * 64 for o in owners)
            assert pool["expert_bytes"] == used and pool["copies"] == len(owners)
            assert pool["remaining_bytes"] + used == pool["capacity_bytes"]
        changed = copy.deepcopy(resources)
        changed["hosts"].reverse()
        assert run(changed) == report
        changed = copy.deepcopy(resources)
        for host in changed["hosts"]:
            host["ram"]["reserved"] = host["ram"]["available"]
        run(changed, code=1, contains="no remaining pool")
        for key, value in (("available", -1), ("reserved", 1.5), ("available", "100"), ("available", 1 << 64)):
            changed = copy.deepcopy(resources)
            changed["hosts"][0]["ram"][key] = value
            run(changed, code=2)
        for value in (-1, 1.5, 1 << 32):
            changed = copy.deepcopy(resources)
            changed["hosts"][0]["host"] = value
            run(changed, code=2)
        changed = copy.deepcopy(resources)
        changed["hosts"][0]["host"] = 1
        run(changed, code=1, contains="duplicate host")
        changed = copy.deepcopy(resources)
        changed["hosts"][0]["ram"]["reserved"] = (1 << 40) + 1
        run(changed, code=1, contains="reserve exceeds")
        changed = copy.deepcopy(resources)
        changed["hosts"][0]["gpus"] = [{"gpu": 0, "memory": {"available": 1 << 40, "reserved": 0}}] * 2
        run(changed, code=1, contains="duplicate host or GPU")
        for value in (-1, 1 << 31, 1.5):
            changed = copy.deepcopy(resources)
            changed["hosts"][0]["gpus"] = [{"gpu": value, "memory": {"available": 100, "reserved": 0}}]
            run(changed, code=2)
        changed = copy.deepcopy(resources)
        changed["hosts"] *= 33
        run(changed, code=2, contains="at most 64")
        changed = copy.deepcopy(resources)
        changed["hosts"][0]["gpus"] = [{"gpu": 0, "memory": {"available": 100, "reserved": 0}}] * 65
        run(changed, code=2, contains="at most 64")
        for changed in ({"schema": 2, "hosts": []}, {"schema": 1, "hosts": {}}, {"schema": 1, "hosts": [], "typo": 0}):
            run(changed, code=2)
        run(resources, code=2, extra=("--unknown",))
        run(resources, code=2, extra=("--model", str(pack)))

        def broken(lines, contains):
            altered = root / "broken.basalt"
            writer = ModelWriter(str(altered))
            for name in source.names():
                if name == "experts.layout":
                    writer.add_bytes(name, ("\n".join(lines) + "\n").encode())
                else:
                    offset, size = source.section(name)
                    writer.add_file(name, str(pack), offset, size)
            writer.close()
            run(resources, model=altered, code=2, contains=contains)

        text_rows = [" ".join(row) for row in rows]
        header = [line for line in layout if line.startswith("#")]
        broken(header + text_rows + [text_rows[0]], "duplicate layer")
        broken(header + text_rows[1:], "missing expert layout")
        for column, value, contains in (
                (4, "0", "zero-size"), (4, "65", "blob size disagrees"),
                (3, str(1 << 63), "exceeds its section"), (3, "-1", "exceeds its section"),
                (1, "9999", "unsupported expert layout"), (0, "0", "outside its set"),
                (1, "4294967318", "bad line"), (2, "4294967319", "bad line")):
            modified = copy.deepcopy(rows)
            modified[0][column] = value
            broken(header + [" ".join(row) for row in modified], contains)
        modified = copy.deepcopy(rows)
        modified[1][3] = modified[0][3]
        broken(header + [" ".join(row) for row in modified], "overlapping expert layer")
        # A partial resource file and an oversized one are refused before the model is opened.
        for text in ("{", " " * ((1 << 20) + 1)):
            snapshot.write_text(text)
            result = subprocess.run([engine, "plan-experts", "--model", str(pack), "--resources", str(snapshot)],
                                    env=environment, capture_output=True, text=True, timeout=20)
            assert result.returncode == 2 and not result.stdout
            cases += 1
    print(f"expert planning CLI: {cases} cases passed without visible GPUs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
