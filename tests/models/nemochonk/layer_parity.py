"""Compare every captured sublayer against the Nano preview on CPU.

Point --reference at a trusted checkout of mistral/Mistral5-NemoChonk-Preview.
Use revision 16916ca8d880553d3fa46e40715654c1b6d2f2c3. Only the named PyTorch
functions below are compiled, without importing the GPU runtime stack.
See docs/models/nemochonk.md for the matching short Basalt trace command.
"""
import argparse
import ast
import json
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from safetensors import safe_open


def reference(root):
    model = root / "models/mistral/mistral_large5/nvidia"
    ref = {"torch": torch}
    sources = {
        model / "wide_residual.py": ("WideResidualReadout.read", "WideResidualConnection.write"),
        model / "moe.py": ("sigmoid_bias_routing", "clamped_relu2"),
        model / "gdp.py": ("_expand_householder_updates",),
        root / "model_executor/layers/quantization/utils/mxfp4_utils.py":
            ("_E2M1_VALUES", "_MXFP4_BLOCK_SIZE", "dequantize_mxfp4_e8m0"),
    }
    for path, names in sources.items():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        items = []
        for obj in tree.body:
            if isinstance(obj, ast.ClassDef):
                items.extend(m for m in obj.body if isinstance(m, ast.FunctionDef) and f"{obj.name}.{m.name}" in names)
            elif isinstance(obj, ast.Assign) and getattr(obj.targets[0], "id", None) in names:
                items.append(obj)
            elif isinstance(obj, ast.FunctionDef) and obj.name in names:
                items.append(obj)
        if len(items) != len(names):
            raise ValueError(f"{path}: unexpected reference revision")
        code = "from __future__ import annotations\n" + "\n".join(ast.unparse(obj) for obj in items)
        exec(compile(code, str(path), "exec"), ref)
    return SimpleNamespace(**ref)


def rms(x, weight):
    return F.rms_norm(x, (x.shape[-1],), weight, 1e-5)


def gdp(ref, x, weight):
    n = len(x)

    def conv(c):
        raw = F.linear(x, weight("w" + c + ".weight"))
        taps = weight(c + "_conv1d.weight")
        window = F.pad(raw, (0, 0, 3, 0)).unfold(0, 4, 1)
        return F.silu((window * taps).sum(-1))

    q = conv("q").view(n, 24, 128)
    k = conv("k").view(n, 24, 3, 128)
    v = conv("v").view(n, 24, 3, 64)
    beta = F.linear(x, weight("w_beta.weight")).view(n, 24, 3).sigmoid()
    dt = F.linear(x, weight("w_decay.weight")) + weight("decay.dt_bias")
    g = -weight("decay.A_log").exp() * F.softplus(dt)
    # Use the actual Mistral expansion and evaluate its FLA steps sequentially.
    qs, ks, vs, gs, bs = ref._expand_householder_updates(q, k, v, g, beta)
    state = torch.zeros(24, 64, 128)
    result = []
    for j in range(3*n):
        key = ks[0, j]
        key = key * (key.square().sum(-1, keepdim=True) + 1e-6).rsqrt()
        state *= gs[0, j].exp()[:, None, None]
        err = vs[0, j] - (state * key[:, None]).sum(-1)
        state += (bs[0, j, :, None] * err)[:, :, None] * key[:, None]
        if j % 3 == 2:
            query = qs[0, j]
            query = query * (query.square().sum(-1, keepdim=True) + 1e-6).rsqrt()
            result.append((state * query[:, None]).sum(-1) / 128**0.5)
    y = torch.stack(result) * F.silu(F.linear(x, weight("wo_gate.weight")).view(n, 24, 64))
    y = rms(y, None).flatten(1) * weight("o_norm.weight")
    return F.linear(y, weight("wo.weight"))


def mqa(x, weight):
    q = F.linear(x, weight("wq.weight")).view(-1, 16, 256)
    k = F.linear(x, weight("wk.weight")).bfloat16().float()
    v = F.linear(x, weight("wv.weight")).bfloat16().float()
    score = q @ k.T / 16
    mask = torch.ones(len(x), len(x), dtype=torch.bool).triu(1)
    prob = score.masked_fill(mask[:, None], -torch.inf).softmax(-1)
    return F.linear((prob @ v).flatten(1), weight("wo.weight"))


def moe(ref, skip, get, p):
    logits = F.linear(skip, get(p+"gate.weight"))
    weights, ids = ref.sigmoid_bias_routing(
        skip, logits, 10, True, router_biases=get(p+"router_biases"),
        routed_scale=3.16, bias_space="score", is_padding=torch.zeros(len(skip), dtype=torch.bool))
    latent = F.linear(skip, get(p+"routed_expert_down_proj.weight"))
    mixed = torch.zeros_like(latent)
    for expert in ids.unique().tolist():
        rows, slot = torch.where(ids == expert)

        def unpack(mat):
            key = p+f"experts.{expert}.{mat}.weight"
            return ref.dequantize_mxfp4_e8m0(get(key), get(key+"_scale"), torch.float32)

        hidden = ref.clamped_relu2(F.linear(latent[rows], unpack("w1")), 16.)
        mixed[rows] += weights[rows, slot, None] * F.linear(hidden, unpack("w2"))
    return F.linear(rms(mixed, get(p+"routed_expert_norm.weight")), get(p+"routed_expert_up_proj.weight"))


@torch.inference_mode()
def run(args, opened):
    torch.set_num_threads(args.threads)
    ref = reference(args.reference / "vllm")
    cfg = json.loads((args.checkpoint / "params.json").read_bytes())
    pattern = cfg["hybrid_layer_pattern"]
    tokens = [int(x) for x in args.tokens.split(",")]
    n = len(tokens)
    assert 1 <= n <= 2048 and len(pattern) == 72
    files = {}
    for shard in args.checkpoint.glob("consolidated*.safetensors"):
        f = opened.enter_context(safe_open(shard, framework="pt", device="cpu"))
        files.update(dict.fromkeys(f.keys(), f))

    def get(key):
        x = files[key].get_tensor(key)
        return x if x.dtype == torch.uint8 else x.float()

    def load(name, shape):
        path = args.dump / name
        assert path.stat().st_size == 4 * torch.Size(shape).numel(), f"{name}: mismatched prompt length"
        return torch.from_file(str(path), size=torch.Size(shape).numel(), dtype=torch.float32).view(*shape)

    trace = load("nemochonk.f32", (n, 72, 3, 3072))
    logits = load("logits.f32", (n, 262144))
    streams = files["tok_embeddings.weight"].get_tensor("tok_embeddings.weight")[tokens].float().repeat(1, 3)
    worst = 0.
    failures = []
    for i, t in enumerate(pattern):
        p = f"layers.{i-1 if t == 'E' else i}."
        layer = p + ("attention" if t in "M*" else "ffn")
        c = layer + "_connection."
        reader = SimpleNamespace(num_residuals=3, read_logit=get(c+"reader.read_logit"))
        x = rms(ref.read(reader, streams), get(layer+"_norm.weight"))
        if t in "M*":
            pre_mixer = streams

            def weight(k):
                return get(layer+"."+k)

            out = gdp(ref, x, weight) if t == "M" else mqa(x, weight)
        else:
            base = p + ("shared_experts." if t == "E" else "ffn.ffn.")
            h = ref.clamped_relu2(F.linear(x, get(base+"w1.weight")), 16.)
            out = F.linear(h, get(base+"w2.weight"))
            if t == "E":
                reader.read_logit = get(p+"shortcut_moe_reader.read_logit")
                skip = rms(ref.read(reader, pre_mixer), get(p+"shortcut_moe_pre_norm.weight"))
                out += moe(ref, skip, get, p)
        writer = SimpleNamespace(num_residuals=3, max_forget=.1,
                                 write_logit=get(c+"writer.write_logit"),
                                 retention_logit=get(c+"writer.discount.retention_logit"))
        expected = ref.write(writer, streams, out)
        # Match each layer on its actual input. Normalize by this layer's update
        # so a large residual cannot conceal a broken branch.
        actual = trace[:, i].flatten(1)
        diff = (actual-expected).abs().amax(1)
        scale = (expected-streams).abs().amax(1).clamp_min(1e-6)
        ratio = (diff/scale).max().item()
        print(f"{i:02} {t} abs={diff.max():.4g} update_rel={ratio:.4g}", flush=True)
        if not ratio < 1e-4:
            failures.append(i)
        worst = max(worst, ratio)
        streams = actual
    reader.read_logit = get("wide_residual_readout.read_logit")
    x = rms(ref.read(reader, streams), get("norm.weight"))
    head = files["output.weight"].get_tensor("output.weight")
    expected = torch.cat([F.linear(x, part.float()) for part in head.split(8192)], -1)
    print(f"head max_abs={(logits-expected).abs().max():.4g}, top1={expected.argmax(1).tolist()}")
    print(f"checked {len(pattern)} layers on {n} tokens, max update-relative error {worst:.4g}, failures {failures}")
    torch.testing.assert_close(logits, expected, atol=1e-4, rtol=1e-5)
    assert torch.equal(logits.argmax(1), expected.argmax(1)) and not failures


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "reference", "dump"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--tokens", default="1,7164,201148,2761,20246,2764")
    parser.add_argument("--threads", type=int, default=8)
    with ExitStack() as stack:
        run(parser.parse_args(), stack)
