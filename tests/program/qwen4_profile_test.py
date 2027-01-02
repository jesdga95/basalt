"""Check solo and batch profiles on Qwen4 NVFP4 with experts in RAM: ENGINE PACK [ENGINE ARGS...]."""
from pathlib import Path
import re
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import greedy_identity


def main(engine, pack, *extra):
    args = greedy_identity.build_args(pack, ["--profile", "--max-running", "2", "--spec", "0", "--short-read", "0", *extra])
    prompts = [(ROOT / "data/bench" / name).read_text().strip() for name in ("conv.ids", "prose.ids")]
    with tempfile.TemporaryDirectory() as tmp:
        eng = greedy_identity.Engine("profile", engine, args, Path(tmp))
        elapsed = []
        try:
            eng.ready()
            for prompt, tokens in zip(prompts, (64, 1)):
                start = time.monotonic()
                eng.gen(prompt, tokens)
                elapsed.append((time.monotonic() - start) * 1000)
            start = time.monotonic()
            eng.batch(dict(enumerate(prompts)), 32)
            elapsed.append((time.monotonic() - start) * 1000)
        finally:
            eng.close()
        log = (Path(tmp) / "profile.err").read_text()
    reports = [line for line in log.splitlines() if "GPU stages (ms/window)" in line]
    assert len(reports) == len(elapsed), f"{len(reports)} profiles for two solo requests and one batch"
    host_stages = ("waitA ", "waitB ", "PCIe stage ", "PCIe grp ")
    device_plan = "the MoE tail planned on the device" in log
    for report, elapsed_ms, limit in zip(reports, elapsed, (64, 1, 64)):
        print(report)
        assert "VRAM hits " in report and "copy+combine " in report, report
        for stage in host_stages:
            assert (stage in report) == (not device_plan), (stage, report)
        windows = re.search(r"over (\d+) windows", report)
        assert windows and 0 < int(windows[1]) <= limit, report
        for phase in ("run entry", "graph start->layer0"):
            timing = re.search(rf"{phase} ([\d.]+)", report)
            assert timing and float(timing[1]) * int(windows[1]) <= elapsed_ms, report
    assert "run entry 0.000 " in reports[1], reports[1]


if __name__ == "__main__":
    main(*sys.argv[1:])
