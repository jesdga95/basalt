"""Pre-flight checks for the quality suite: everything a GPU run needs, checked on the CPU before the GPU is committed.

  preflight.py --model CHECKPOINT_DIR --data DATA_DIR [--stage gen|score] [--pack PACK.basalt] [--engine basalt]

The suite's reference run costs hours of GPU time, and every check here costs seconds. Each check prints one line; any
failure exits non-zero with the reason, so a run never dies an hour in on a missing package or a dataset that is not
where the script expects it. Nothing here loads the model weights or touches the GPU.

`--stage gen` (the default) checks what gen.py and extract.py need: the vLLM environment, the datasets and the chat
markup. `--stage score` checks what basalt_score.py and score.py need instead, which is the pack, the engine and room
to write rows files."""

import argparse
import glob
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import LLAMA_LEAD, chat_family, llama_turn  # noqa: E402

# the dataset files gen.py reads by pattern; keep in step with tools/quality_suite/gen.py
DATA_PATTERNS = {
    "ultrachat": "ultrachat/data/test_sft*.parquet",
    "magicoder": "magicoder/data-oss_instruct-decontaminated.jsonl",
    "gsm8k": "gsm8k/main/test*.parquet",
    "oasst1": "oasst1/data/train*.parquet",
    "glaive": "glaive/glaive-function-calling-v2.json",
    "cnn": "cnn/3.0.0/validation*.parquet",
}
# vLLM runs the reference, and pandas reads the datasets through pyarrow; both must be in the run's interpreter
NEEDED_GEN = ("vllm", "pandas", "pyarrow", "numpy", "safetensors", "transformers")
NEEDED_SCORE = ("numpy", "safetensors")

bad: list[str] = []


def quantized_pack_is_empty(path):
    """Why a pack holds nothing where its quantized tensors should; "" when the sampled blocks carry values.

    A checkpoint whose dtype was read as the wrong float format (an F16 matrix read as BF16) quantizes to scales that
    underflow to zero and codes that saturate: every weight then decodes as zero, the engine's logits come out flat,
    and the quality run reports a uniform distribution instead of a model. Sampling the blocks costs milliseconds here
    and saves a GPU run that would have measured nothing."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
    from model_file import ModelFile  # noqa: PLC0415, E402

    f = ModelFile(path)
    meta = json.loads(f.read("meta").decode("utf-8"))
    base = f.section("gguf")[0]
    empty = []
    with open(path, "rb") as raw:
        for name, info in meta["tensors"].items():
            if info["type"] not in ("Q8_0", "NVFP4_PLANES", "F8_E4M3"):
                continue
            off, size = base + info["offset"], info["bytes"]
            # the head of the tensor and its middle: an empty conversion is empty everywhere, two samples find it
            for start in (off, off + max(0, size - 4096) // 2):
                raw.seek(start)
                block = raw.read(min(4096, size))
                if info["type"] == "Q8_0":
                    # Q8_0 blocks are an fp16 scale then 32 codes: saturated codes over a zero scale are still nothing
                    blocks = np.frombuffer(
                        block[: len(block) // 34 * 34], dtype=np.uint8
                    ).reshape(-1, 34)
                    scales = blocks[:, :2].copy().view(np.float16).astype(np.float32)
                    if not (np.abs(scales) > 0).any():
                        empty.append(name)
                        break
                elif block.strip(b"\0") == b"":
                    empty.append(name)
                    break
    if not empty:
        return ""
    return (
        f"{len(empty)} quantized tensor(s) hold only zero bytes (first: {', '.join(empty[:3])}): the weights "
        "quantized to nothing, so the engine's logits would be flat — re-convert the pack"
    )


def render(t, messages) -> str:
    """The checkpoint's own template text for these messages. `tokenize=False` makes the call return a string; the
    library's own type hints cannot see that flag, so the cast keeps the comparison below type-checked.
    """
    return str(
        t.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    )


def ok(label, detail=""):
    print(f"  ok    {label}{': ' + detail if detail else ''}")


def fail(label):
    bad.append(label)
    print(f"  FAIL  {label}")


ap = argparse.ArgumentParser()
ap.add_argument(
    "--model", required=True, help="BF16/fp16 checkpoint directory (gen.py --model)"
)
ap.add_argument(
    "--data", required=True, help="directory with the source datasets (gen.py --data)"
)
ap.add_argument(
    "--stage",
    choices=("gen", "score"),
    default="gen",
    help="which part of the suite is about to run",
)
ap.add_argument("--pack", help="the Basalt pack to score, for --stage score")
ap.add_argument("--engine", help="the basalt binary, for --stage score")
ap.add_argument(
    "--need-bytes",
    type=int,
    help="free bytes to keep for the output (default: 60 GiB gen, 8 GiB score)",
)
a = ap.parse_args()
needed = NEEDED_GEN if a.stage == "gen" else NEEDED_SCORE
need_bytes = a.need_bytes or (60 * 2**30 if a.stage == "gen" else 8 * 2**30)

print(f"python {sys.version.split()[0]} ({sys.executable})  stage={a.stage}")
family = None
for m in needed:
    if importlib.util.find_spec(m) is None:
        fail(f"{m} not installed in this interpreter: pip install {m}")
    elif m == "vllm":
        ok(
            m, "present (not imported: the reference run does that)"
        )  # importing vllm here would cost seconds
    else:
        ok(m, str(getattr(importlib.import_module(m), "__version__", "?")))

if not os.path.isdir(a.model):
    fail(f"--model {a.model}: not a directory")
else:
    try:
        family = chat_family(a.model)
        ok("chat_family", family)
    except SystemExit as e:
        fail(str(e))

if a.stage == "gen":
    for label, rel in DATA_PATTERNS.items():
        hits = glob.glob(os.path.join(a.data, rel))
        if not hits:
            fail(
                f"{label}: no file matches {os.path.join(a.data, rel)} (gen.py reads exactly this pattern)"
            )
        else:
            ok(label, f"{len(hits)} file")

if family:
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(
            a.model, trust_remote_code=family == "qwen4"
        )
        if family == "llama":
            # the harness's continuation must be the template's own text, or the model reads a chat it was never trained on
            call, resp = '{"name":"x","parameters":{}}', '{"n":1}'
            msgs = [
                {"role": "user", "content": "A"},
                {"role": "assistant", "content": call},
                {"role": "tool", "tool_call_id": "c", "content": resp},
                {"role": "assistant", "content": "B"},
            ]
            ref = render(tok, msgs)
            mine = (
                render(tok, msgs[:1])
                + call
                + "<|eot_id|>"
                + llama_turn("tool", resp)
                + LLAMA_LEAD
                + "B"
                + "<|eot_id|>"
                + LLAMA_LEAD
            )
            if mine != ref:
                fail(
                    "the harness's Llama-3 turns differ from the checkpoint's template; check common.llama_turn"
                )
            else:
                ok("Llama-3 turns", "identical to the checkpoint's template")
        control = {"llama": "<|eot_id|>", "qwen4": "<|im_end|>"}.get(family, "<turn|>")
        ids = tok.encode(control, add_special_tokens=False)
        if len(ids) != 1:
            fail(f"{control} is not one token in {a.model}: {ids}")
        else:
            ok("tokenizer", f"{tok.vocab_size} entries, {control} resolves to one id")
    except Exception as e:  # noqa: BLE001
        fail(f"tokenizer for {a.model}: {type(e).__name__}: {e}")

for label, path in (("--pack", a.pack), ("--engine", a.engine)):
    if a.stage == "score" and not path:
        fail(f"--stage score needs --{label.replace(' ', '-').lower()}")
    elif path:
        if not os.path.isfile(path):
            fail(f"{label} {path}: no such file")
        else:
            ok(label, f"{os.path.getsize(path) / 2**30:.2f} GiB")
            if label == "--pack":
                try:
                    why = quantized_pack_is_empty(path)
                    (
                        fail(why)
                        if why
                        else ok(
                            "pack weights", "sampled quantized tensors carry values"
                        )
                    )
                except Exception as e:  # noqa: BLE001
                    fail(f"reading {path}'s tensors: {type(e).__name__}: {e}")

free = shutil.disk_usage(os.path.dirname(os.path.abspath(a.model))).free
if free < need_bytes:
    fail(
        f"only {free / 2**30:.1f} GiB free where the output is written ({need_bytes / 2**30:.0f} GiB wanted)"
    )
else:
    ok("disk", f"{free / 2**30:.1f} GiB free")

print("PREFLIGHT_DONE" if not bad else f"PREFLIGHT_FAILED: {len(bad)} problem(s)")
for b in bad:
    print("  -", b)
sys.exit(1 if bad else 0)
