"""Shared tiny Qwen4-MoE checkpoint and tokenizer fixtures."""
import json
from pathlib import Path

import numpy as np

import checkpoint as C
import model_sections as S
import qwen4moe_spec as Q
from test_checkpoint import bf16, write_safetensors

FIXTURE = json.loads((Path(__file__).resolve().parent / "testdata" / "qwen4moe_tiny.json").read_text())
PREFIX = "model.language_model."


def build(d: Path, variant: str = "base", seed: int = 0, drop=(), experts: str = "nvfp4", extra=()):
    """Writes the variant's checkpoint (config, tokenizer, one shard) and returns (spec, values of the BF16 tensors).
    `experts`: "nvfp4" (random codes), "bf16" (per-expert BF16 matrices), "fused" (transformers' fused BF16 tensors) or
    "fp8" / "fp8bf16" (Qwen's block FP8: E4M3 codes and 128 x 128 `weight_scale_inv` in F32 / BF16); the BF16 experts'
    values are in the returned dict, the FP8 ones' decoded values under their weight names."""
    cfg = FIXTURE[variant]["config"]
    spec = Q.Spec.from_text_config(cfg)
    rng = np.random.default_rng(seed)
    tens, vals = {}, {}
    ple = {PREFIX + f"layers.{l}.ple.ple_embedding." for l in spec.ple_layers}
    for name, shape in spec.tensors().items():
        if name in drop:
            continue
        if ".mlp.experts." in name and experts.startswith("fp8"):
            rows, cols = shape
            codes = rng.integers(0, 0x7F, shape, np.uint8) | rng.integers(0, 2, shape, np.uint8) * np.uint8(0x80)
            sshape = (-(-rows // 128), -(-cols // 128))
            sc = bf16_round(rng.uniform(0.001, 0.02, sshape).astype(np.float32)) if experts == "fp8bf16" \
                else rng.uniform(0.001, 0.02, sshape).astype(np.float32)
            vals[name] = C.E4M3[codes] * np.repeat(np.repeat(sc, 128, 0), 128, 1)[:rows, :cols]
            p = name[:-len("weight")]
            tens[name] = ("F8_E4M3", shape, codes.tobytes())
            tens[p + "weight_scale_inv"] = ("BF16", sshape, bf16(sc).tobytes()) if experts == "fp8bf16" \
                else ("F32", sshape, sc.tobytes())
        elif ".mlp.experts." in name and experts != "nvfp4":
            x = (rng.integers(-64, 64, size=shape) / 512).astype(np.float32)
            vals[name] = x
            if experts == "bf16":
                tens[name] = ("BF16", shape, bf16(x).tobytes())
        elif ".mlp.experts." in name:
            rows, cols = shape
            p = name[:-len("weight")]
            tens[p + "weight"] = ("U8", (rows, cols // 2), rng.integers(0, 256, (rows, cols // 2), np.uint8).tobytes())
            tens[p + "weight_scale"] = ("F8_E4M3", (rows, cols // 16), rng.integers(1, 0x70, (rows, cols // 16), np.uint8).tobytes())
            tens[p + "weight_scale_2"] = ("F32", (), np.float32(0.01).tobytes())
        elif any(name.startswith(x) for x in ple) and name.rsplit(".", 1)[1] in (
                "layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"):
            layer = int(name[len(PREFIX + "layers."):].split(".")[0])
            t = spec.ple_layers.index(layer)
            x = {"layer_multipliers": spec.ple_multipliers(t), "ngram_heads_vocab_sizes": spec.ple_head_vocab(t)[0],
                 "ngram_heads_offsets": spec.ple_head_vocab(t)[1]}[name.rsplit(".", 1)[1]]
            tens[name] = ("I64", shape, np.array(x, "<i8").tobytes())
        else:
            x = (rng.integers(-64, 64, size=shape) / 64).astype(np.float32)
            vals[name] = x
            tens[name] = ("BF16", shape, bf16(x).tobytes())
    if experts == "fused":
        for l in range(spec.layers):
            p = PREFIX + f"layers.{l}.mlp.experts."
            gu = np.stack([np.concatenate([vals[f"{p}{e}.gate_proj.weight"], vals[f"{p}{e}.up_proj.weight"]]) for e in range(spec.experts)])
            dn = np.stack([vals[f"{p}{e}.down_proj.weight"] for e in range(spec.experts)])
            tens[p + "gate_up_proj"] = ("BF16", gu.shape, bf16(gu).tobytes())
            tens[p + "down_proj"] = ("BF16", dn.shape, bf16(dn).tobytes())
    tens.update(extra)
    write_safetensors(d / "model-00001-of-00001.safetensors", tens)
    cfg = dict(cfg)
    (d / "config.json").write_text(json.dumps({"text_config": cfg, "image_token_id": 7, "model_type": "qwen4_moe"}))
    return spec, vals


def bf16_round(x):
    return S._bf16_to_f32(C._round_bf16(x))


def tokenizer_files(d: Path, vocab: int):
    tokens = {chr(0x100 + i): i for i in range(vocab - 3)}
    added = [{"id": vocab - 3 + i, "content": c, "special": True} for i, c in enumerate(("<|end|>", "<|a|>", "<|b|>"))]
    tj = {"model": {"type": "BPE", "vocab": tokens, "merges": []},
          "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
              {"type": "Split", "pattern": {"Regex": C.QWEN35_HF_SPLIT}}, {"type": "ByteLevel"}]},
          "added_tokens": added}
    (d / "tokenizer.json").write_text(json.dumps(tj))
    (d / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<|end|>", "pad_token": "<|end|>", "add_bos_token": False}))
