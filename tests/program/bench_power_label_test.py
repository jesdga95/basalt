"""A community row needs watts. An ordinary report can print a label."""
import json
import subprocess
import sys


def main(bench, engine):
    for value in ("75W", "nan", "inf", "1e500", "1e20", "-1", "0", "0.01", ""):
        r = subprocess.run([bench, "--community", "--model", "m.basalt", "--submitter", "test",
                            "--power-label", value, "--print-command"], capture_output=True, text=True)
        assert r.returncode == 2 and "--power-label" in r.stderr, (value, r)
    # Omitting the submitter stops a valid label before GPU selection.
    r = subprocess.run([bench, "--community", "--model", "m.basalt", "--power-label", "75.5", "--print-command"],
                       capture_output=True, text=True)
    assert r.returncode == 2 and "--submitter" in r.stderr, r
    out = subprocess.check_output([bench, "--engine", engine, "-t", "prose", "-o", "json", "--no-windows",
                                   "--power-label", "test", "--", "continuous"])
    assert json.loads(out)["power_limit"] == "test"


if __name__ == "__main__":
    main(*sys.argv[1:])
