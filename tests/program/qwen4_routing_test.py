"""Check a fully resident Qwen4 or Flash-Next pack: ENGINE PACK TOKENS_FILE LAYERS EXPERTS PICKS."""
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def main(engine, pack, prompt, layers, experts, picks):
    layers, experts, picks = map(int, (layers, experts, picks))
    record = struct.Struct(f"<ii{picks}i{picks}f")
    command = [engine, "--model", pack, "--gpu", "0", "--tokens-file", prompt, "--max-new", "64",
               "--temperature", "0", "--max-context", "8192", "--kv", "int8", "--prefill", "256"]
    with tempfile.TemporaryDirectory() as tmp:
        for width, dump in [(8, False), (8, True), (2, True)]:
            path = Path(tmp) / f"routes{width}.bin"
            args = [*command, "--spec", str(width)] + (["--dump-routing", str(path)] if dump else [])
            run = subprocess.run(args, text=True, capture_output=True, check=True, timeout=300)
            assert "100% VRAM resident" in run.stderr, "test needs a fully resident expert cache"
            tokens = next(line for line in run.stdout.splitlines() if line.startswith("output ")).split(":", 1)[1].split()
            assert len(tokens) == 64
            if not dump:
                reference = tokens
                continue
            assert tokens == reference
            data = path.read_bytes()
            assert len(data) == len(tokens) * layers * record.size
            assert f"({len(tokens) * layers} records of layer, k, ids, weights)" in run.stdout
            for i, (layer, k, *values) in enumerate(record.iter_unpack(data)):
                assert layer == i % layers and k == picks
                ids, weights = values[:k], values[k:]
                assert len(set(ids)) == k and 0 <= min(ids) <= max(ids) < experts
                assert all(math.isfinite(x) and x >= 0 for x in weights)
                assert abs(sum(weights) - 1) < 1e-5
            if width == 8:
                reference_trace = data
            else:
                assert data == reference_trace

        # Stop inside a window: neither uncommitted drafts nor rows after the stop belong in the trace.
        stop = reference[5]
        count = reference.index(stop) + 1
        run = subprocess.run([*command, "--spec", "8", "--eos-ids", stop, "--dump-routing", str(path)],
                             text=True, capture_output=True, check=True, timeout=300)
        tokens = next(line for line in run.stdout.splitlines() if line.startswith("output ")).split(":", 1)[1].split()
        assert tokens == reference[:count]
        assert path.read_bytes() == reference_trace[:count * layers * record.size]
        print(f"{layers} layers, {picks} picks, {len(reference)} outputs, {count} through EOS: ok")


if __name__ == "__main__":
    main(*sys.argv[1:])
