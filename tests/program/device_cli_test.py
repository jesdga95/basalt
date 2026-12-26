"""CPU CLI checks for basalt-device --max-context argument parsing."""
import subprocess
import sys


def main(device):
    def run(*args):
        return subprocess.run([device, *args], capture_output=True, text=True)

    r = run("--help")
    assert r.returncode == 0, r.stderr
    assert "--max-context" in r.stdout, r.stdout

    r = run("--max-context")
    assert r.returncode == 2, (r.returncode, r.stdout, r.stderr)
    assert r.stderr.strip(), "expected error message on stderr"

    for bad in ("0", "-1", "abc", "12abc", "99999999999999999999999"):
        r = run("--max-context", bad)
        assert r.returncode == 2, (bad, r.returncode, r.stdout, r.stderr)
        assert r.stderr.strip(), (bad, "expected error message on stderr")

    r = run("--max-context", "65536", "--help")
    assert r.returncode == 0, r.stderr
    assert "--max-context" in r.stdout, r.stdout

    r = run("--no-such-flag")
    assert r.returncode == 2, (r.returncode, r.stdout, r.stderr)


if __name__ == "__main__":
    main(*sys.argv[1:])
