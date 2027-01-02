"""The bench keeps each verify width and excludes suffix windows from the mix."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path


def main(bench, engine):
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "windows.log"
        log.write_text("R temp=0.6 S=32\n"
                       "W 16 1 0 0 8 0\n"
                       "W 16 0 0 0 12 0\n"
                       "W 16 0 0 0 2 0\n"
                       "W 16 0 0 0 5 0\n"
                       "W 17 0 0 0 20 0\n"
                       "W 17 0 0 0 6 0\n"
                       "W 17 0 0 0 12 0\n"
                       "W 32 0 0 0 17 0\n"
                       "W 32 0 1 0 90 0\n")
        cmd = [bench, "--engine", engine, "-t", "prose", "-o", "json", "--power-label", "test", "--", "windows", log]
        row = json.loads(subprocess.check_output(cmd))["results"][0]
        log.write_text("".join(log.read_text().splitlines(keepends=True)[:-1]))
        partial = json.loads(subprocess.check_output(cmd))["results"][0]
    assert "windows" not in partial and partial["tokens_per_pass"] == 9 / 8, partial
    assert row["windows"] == 9 and row["tokens_per_pass"] == 1, row
    assert row["verify_ms_by_t"] == {"16": 8, "17": 12, "32": 17}, row
    assert row["window_share_by_t"] == {"16": 0.5, "17": 0.375, "32": 0.125}, row
    assert row["mix_verify_ms"] == 10.625, row


if __name__ == "__main__":
    main(*sys.argv[1:])
