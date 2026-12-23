"""Check Qwen4 and Flash-Next tier flag handling: ENGINE PACK TOKENS_FILE."""
import subprocess
import sys


def main(engine, pack, prompt):
    cmd = [engine, "--model", pack, "--gpu", "0", "--tokens-file", prompt, "--max-new", "8",
           "--temperature", "0", "--max-context", "8192", "--kv", "int8", "--spec", "8", "--prefill", "256"]
    for args in (["--diag-tier-frozen"], ["--diag-tier-vram", "64"], ["--diag-tier-ram", "0"]):
        run = subprocess.run(cmd + args, capture_output=True, text=True, timeout=180)
        assert run.returncode == 2 and args[0] in run.stderr, (args, run.returncode, run.stderr[-512:])
    control = subprocess.run(cmd + ["--adapt-swaps", "0"], capture_output=True, text=True, check=True, timeout=180)
    output = next(line for line in control.stdout.splitlines() if line.startswith("output "))
    assert len(output.split(":", 1)[1].split()) == 8
    print(output)


if __name__ == "__main__":
    main(*sys.argv[1:])
