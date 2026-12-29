"""Live regression test with a partially resident Qwen4-MoE pack and adaptive swapping enabled."""
import argparse
from pathlib import Path
import struct
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools"))
from greedy_identity import Engine


def check_profile(path):
    data = path.read_bytes()
    version, layers, experts, count, slots = struct.unpack_from("<5I", data)
    assert version == 1 and count == slots == layers * experts > 0
    assert len(data) == 20 + count * 8
    rank = struct.unpack_from(f"<{count}i", data, 20 + count * 4)
    for i, (layer, expert) in enumerate(struct.iter_unpack("<HH", data[20:20 + count * 4])):
        assert layer < layers and expert < experts
        assert rank[layer * experts + expert] == i


def run(engine, model, extra, slots, minutes):
    with tempfile.TemporaryDirectory() as tmp:
        profile = Path(tmp) / "learned.prof"
        args = ["--model", model, "--kv", "int8", "--max-running", str(slots),
                "--expert-profile-save", str(profile), "--expert-profile-save-every", str(minutes), *extra]
        proc = Engine("profile", engine, args, Path(tmp))
        ids = [(ROOT / "data/bench" / f"{name}.ids").read_text().strip() for name in ("conv", "prose")]
        try:
            proc.ready()
            for i in range(2):
                if i:
                    time.sleep(minutes * 60 + 0.1)
                if slots == 1:
                    assert proc.gen(ids[i], 96)
                else:
                    assert all(proc.batch({0: ids[i], 1: ids[1 - i]}, 96).values())
            assert profile.exists() == (minutes > 0), "unexpected profile state before QUIT"
            if minutes > 0:
                check_profile(profile)
        except Exception:
            print((Path(tmp) / "profile.err").read_text(errors="replace")[-2000:], file=sys.stderr)
            raise
        finally:
            proc.close()
        assert proc.proc.returncode == 0
        check_profile(profile)
        log = (Path(tmp) / "profile.err").read_text(errors="replace")
        saves = [s for s in log.splitlines() if "expert profile saved to" in s]
        assert any("(exit)" in s for s in saves)
        assert any("(periodic)" in s for s in saves) == (minutes > 0)
        print(f"slots={slots} interval={minutes} periodic={len(saves) - 1} exit=1 OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine")
    parser.add_argument("model")
    parser.add_argument("extra", nargs=argparse.REMAINDER)
    opts = parser.parse_args()
    for slots, minutes in [(1, 0.01), (2, 0.01), (1, 0)]:
        run(opts.engine, opts.model, opts.extra, slots, minutes)
