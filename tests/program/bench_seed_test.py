"""Only a seeded decode or prefill run records a seed in the bench report."""
import json
import subprocess
import sys
import tempfile


def main(bench, engine):
    def report(*args, status=0):
        r = subprocess.run([bench, "--engine", engine, "-o", "json", "--no-windows", "--power-label", "test",
                            *args, "--", "continuous"], capture_output=True)
        assert r.returncode == status, r.stderr
        return json.loads(r.stdout)

    largest = str(2**64 - 1)
    assert report("-t", "prose", "--seed", largest)["seed"] == largest
    assert report("-p", "1024", "--seed", "11")["seed"] == "11"
    assert "seed" not in report("-t", "prose")
    # Missing references give an error report without running a model.
    with tempfile.TemporaryDirectory() as tmp:
        for flags in (["--quality"], ["--kld", "--kld-base"]):
            result = report("--seed", "11", *flags, tmp + "/missing", status=1)
            assert "seed" not in result, result


if __name__ == "__main__":
    main(*sys.argv[1:])
