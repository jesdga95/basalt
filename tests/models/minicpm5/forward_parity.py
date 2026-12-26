"""Compare teacher-forced Basalt logits to an independent, layer-streamed checkpoint forward.

Run from the repository root. Requires torch, safetensors and a CUDA device.
All prompt rows participate, so this is a diagnostic and does not score the quality suite.
"""
import argparse
import json
import subprocess
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

# Two turns, thinking off. "Назови столицу Франции одним словом." / "Париж", "And Japan?" / "Tokyo."
IDS = [0, 130072, 8448, 220, 11598, 8729, 1462, 504, 42651, 504, 44433, 23389, 12712, 9464, 88830,
       46175, 2066, 35, 130073, 220, 130072, 130071, 220, 8, 130063, 9, 130063, 8418, 27926, 2290,
       130073, 220, 130072, 8448, 220, 2959, 5505, 52, 130073, 220, 130072, 130071, 220, 8, 130063,
       9, 130063, 81583, 35, 130073]


# Rows predicting the two answers including their end-of-turn markers.
ANSWERS = [26, 27, 28, 29, 46, 47, 48]


def reference(root, stack, mode):
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    shards = {f: stack.enter_context(safe_open(root / f, framework="pt")) for f in set(index.values())}
    mag = [0., .5, 1., 1.5, 2., 3., 4., 6.]
    lut = torch.tensor(mag + [-v for v in mag], device="cuda")

    def read(key):
        return shards[index[key]].get_tensor(key).cuda()

    def bf(x):
        return x.bfloat16().float() if mode == "rounded" else x

    def half(x):
        return x.half().float() if mode == "rounded" else x

    def linear(x, name):
        if ".experts." in name:
            x = half(x)
        elif not name.endswith(".gate"):
            x = bf(x)
        if name + ".weight" in index:
            return F.linear(x, read(name + ".weight").float())
        packed = read(name + ".weight_packed")
        codes = torch.stack((packed & 15, packed >> 4), -1).reshape(len(packed), -1, 16)
        scales = read(name + ".weight_scale").float().unsqueeze(-1)
        g = read(name + ".weight_global_scale")
        values = lut[codes.long()] * scales
        weight = values * g.reciprocal() if mode != "direct" else (values.double() / g.double()).float()
        return F.linear(x, weight.flatten(1))

    def mlp(x, prefix):
        return linear(F.silu(linear(x, prefix + ".gate_proj")) * linear(x, prefix + ".up_proj"),
                      prefix + ".down_proj")

    def norm(x, prefix):
        return F.rms_norm(x, (2048,), read(prefix + ".weight").float(), 1e-6)

    t = len(IDS)
    x = read("model.embed_tokens.weight")[IDS].float()
    angles = torch.outer(torch.arange(t, device="cuda"), 5e6 ** (-torch.arange(64, device="cuda") / 64))
    c, s = angles.cos()[:, None], angles.sin()[:, None]

    def rope(y):
        a, b = y.chunk(2, -1)
        return torch.cat((a * c - b * s, b * c + a * s), -1)

    mask = torch.ones(t, t, dtype=torch.bool, device="cuda").triu(1)
    for layer in range(28):
        base = f"model.layers.{layer}."
        att = base + "self_attn."
        z = norm(x, base + "input_layernorm")
        q, gate = linear(z, att + "q_proj").view(t, 32, 256).chunk(2, -1)
        k = half(rope(linear(z, att + "k_proj").view(t, 2, 128))).repeat_interleave(16, 1)
        v = half(linear(z, att + "v_proj").view(t, 2, 128)).repeat_interleave(16, 1)
        scores = torch.einsum("thd,shd->hts", rope(q), k) / 128**.5
        probs = scores.masked_fill(mask, -torch.inf).softmax(-1)
        out = torch.einsum("hts,shd->thd", probs, v) * gate.sigmoid()
        x = bf(x + linear(out.flatten(1), att + "o_proj"))
        z = norm(x, base + "post_attention_layernorm")
        ff = base + "mlp"
        if not layer:
            x = bf(x + mlp(z, ff))
            continue
        p = linear(z, ff + ".gate").sigmoid()
        biased = p + read(ff + ".gate.e_score_correction_bias").float()
        ids = biased.argsort(dim=1, descending=True, stable=True)[:, :16]
        w = p.gather(1, ids)
        w = 3.66 * w / (w.sum(1, keepdim=True) + 1e-20)
        rows = torch.empty(t, 16, 2048, device="cuda")
        routes = ids.cpu().numpy()
        for expert in np.unique(routes):
            i, j = np.where(routes == expert)
            rows[i, j] = mlp(z[i], f"{ff}.experts.{expert}")
        x = bf(x + (rows * w[..., None]).sum(1) + mlp(z, ff + ".shared_experts"))
    return linear(norm(x, "model.norm"), "lm_head").cpu()


def compare(label, ref, candidate):
    if not torch.isfinite(ref).all() or not torch.isfinite(candidate).all():
        raise ValueError("nonfinite logits")
    p, q = (v.double().log_softmax(1) for v in (ref, candidate))
    kl = (p.exp() * (p - q)).sum(1)
    same = p.argmax(1) == q.argmax(1)
    delta = (p - q)[range(len(IDS) - 1), IDS[1:]]
    print(f"{label} KL mean={kl.mean():.7g} max={kl.max():.7g} at {kl.argmax()} "
          f"top1={same.sum()}/{len(IDS)} PPL ratio={delta.mean().exp():.6f} "
          f"answer KL={kl[ANSWERS].mean():.7g} top1={same[ANSWERS].sum()}/{len(ANSWERS)} "
          f"mismatches={torch.where(~same)[0].tolist()}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", default="bin/basalt")
    parser.add_argument("--pack", required=True)
    parser.add_argument("--nvfp4", type=Path, required=True)
    parser.add_argument("--tiers", type=int, nargs="+", help="fixed VRAM expert counts per layer")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    engines = {}
    for count in args.tiers or [None]:
        name = f"tier{count}" if count is not None else "engine"
        raw = args.out / (name + ".f32")
        extra = ["--diag-tier-vram", str(count)] if count is not None else []
        with (args.out / (name + ".log")).open("w") as log:
            subprocess.run([args.engine, "--model", args.pack, "--max-context", "8192", "--max-new", "1",
                            "--greedy", "--diag-serial-prompt", "--diag-tier-frozen", "--diag-logits", str(raw),
                            "--tokens", ",".join(map(str, IDS)), *extra], stdout=log, stderr=log, check=True)
        engines[name] = torch.from_numpy(np.fromfile(raw, dtype="<f4").reshape(len(IDS), 130560))
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(4)
    for label in ("direct", "reciprocal", "rounded"):
        with ExitStack() as stack:
            logits = reference(args.nvfp4, stack, label)
        logits.numpy().tofile(args.out / (label + ".f32"))
        for name, engine in engines.items():
            compare(label + " -> " + name, logits, engine)
        if label == "direct":
            direct = logits
        else:
            compare("direct -> " + label, direct, logits)


if __name__ == "__main__":
    main()
