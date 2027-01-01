"""Check the seed and the prompt counts recorded in the bench report."""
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
    prefill = report("-p", "1024", "--seed", "11")
    assert prefill["seed"] == "11"
    row, = prefill["results"]
    assert row["reused_tokens"] == 2 and row["prompt_ms"] == 2, row
    assert row["engine_tok_s"] == (row["prompt_tokens"] - 2) * 500, row
    assert "seed" not in report("-t", "prose")
    # Missing references give an error report without running a model.
    with tempfile.TemporaryDirectory() as tmp:
        for flags in (["--quality"], ["--kld", "--kld-base"]):
            result = report("--seed", "11", *flags, tmp + "/missing", status=1)
            assert "seed" not in result, result


if __name__ == "__main__":
    main(*sys.argv[1:])
