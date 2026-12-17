"""Compare the native MTP probe with Mistral's sequential draft head.

Use the --checkpoint, --reference, --dump and --tokens from layer_parity.py
and point --exe at nemochonk_mtp_parity. Only use a trusted reference checkout.
"""
import argparse
import ast
from contextlib import ExitStack
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from safetensors import safe_open

from layer_parity import moe, mqa, reference, rms


def forward_methods(path, latent_moe):
    """Run the two Mistral forward methods with CPU implementations of their submodules."""
    env = {"torch": torch, "MistralLatentMoE": latent_moe}
    for obj in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(obj, ast.ClassDef) and obj.name in ("MistralLarge5MTPModel", "MistralLarge5MTPDecoderLayer"):
            method = next(m for m in obj.body if isinstance(m, ast.FunctionDef) and m.name == "forward")
            method.name = "model" if obj.name.endswith("Model") else "block"
            code = "from __future__ import annotations\n" + ast.unparse(method)
            exec(compile(code, str(path), "exec"), env)
    return SimpleNamespace(**env)


@torch.inference_mode()
def run(args, stack, tmp):
    torch.set_num_threads(8)
    ref = reference(args.reference / "vllm")
    files = {}
    for path in args.checkpoint.glob("consolidated*.safetensors"):
        f = stack.enter_context(safe_open(path, framework="pt", device="cpu"))
        files.update(dict.fromkeys(f.keys(), f))

    def get(key):
        x = files[key].get_tensor(key)
        return x if x.dtype == torch.uint8 else x.float()

    def save(name, value):
        if value.dtype == torch.bfloat16:
            value = value.view(torch.int16)
        value.contiguous().numpy().tofile(tmp / name)

    tokens = [int(x) for x in args.tokens.split(",")]
    n = len(tokens)
    assert 2 <= n <= 16
    trace = torch.from_file(str(args.dump / "nemochonk.f32"), size=n*72*3*3072).view(n, 72, -1)
    reader = SimpleNamespace(num_residuals=3, read_logit=get("wide_residual_readout.read_logit"))
    h = rms(ref.read(reader, trace[:, -1]), get("norm.weight"))
    # Shift the target ids one place. Add a random pair to exercise raw
    # projection numerics without depending on the target's activations.
    torch.manual_seed(31415)
    h[-1] = torch.randn(3072)
    embeds = files["tok_embeddings.weight"].get_tensor("tok_embeddings.weight")[tokens[1:]+[0]].clone()
    embeds[-1] = torch.randn(3072)
    save("hidden", h)
    save("embedding", embeds.flip(0))
    save("embeds", embeds.float())
    for key in files:
        if key.startswith("mtp_") and ".experts." not in key and not key.endswith("qscale_weight"):
            x = files[key].get_tensor(key)
            save(key, x if x.ndim == 2 else x.float())

    p = "mtp_layers.0."
    expected = {}

    def norm(key):
        def apply(x, residual=None):
            if residual is None:
                return rms(x, get(key))
            y = residual + x
            return rms(y, get(key)), y
        return apply

    def project(e, hidden):
        expected["pair"] = torch.cat((e, hidden), -1)
        return F.linear(expected["pair"], get("mtp_linear.weight"))

    def attend(x):
        weight = lambda k: get(p+"attention."+k)
        k = F.linear(x, weight("wk.weight"))
        v = F.linear(x, weight("wv.weight"))
        ik = F.layer_norm(F.linear(x, weight("indexer.wk.weight")), (128,),
                          weight("indexer.k_norm.weight"), weight("indexer.k_norm.bias"), 1e-6)
        expected["cache"] = torch.cat((k, v, ik), -1).bfloat16().float()
        return mqa(x, weight)

    class LatentMoE:
        shortcut_norm = staticmethod(norm(p+"shortcut_moe_pre_norm.weight"))

        def __call__(self, x, skip, down):
            assert down is skip
            _, ids = ref.sigmoid_bias_routing(
                skip, F.linear(skip, get(p+"gate.weight")), 10, True,
                router_biases=get(p+"router_biases"), routed_scale=3.16, bias_space="score",
                is_padding=torch.zeros(n, dtype=torch.bool))
            save("ids", ids.int())
            for expert in ids.unique().tolist():
                pieces = [get(f"{p}experts.{expert}.{m}.weight{s}").flatten()
                          for m in ("w1", "w2") for s in ("", "_scale")]
                save(str(expert), torch.cat(pieces))
            shared = ref.clamped_relu2(F.linear(x, get(p+"shared_experts.w1.weight")), 16.)
            return moe(ref, skip, get, p), F.linear(shared, get(p+"shared_experts.w2.weight"))

    methods = forward_methods(args.reference/"vllm/models/mistral/mistral_large5/nvidia/mtp.py", LatentMoE)
    layer = SimpleNamespace(input_layernorm=norm(p+"attention_norm.weight"), self_attn=attend,
                            has_shortcut=True, post_attention_layernorm=norm(p+"ffn_norm.weight"), mlp=LatentMoE())
    model = SimpleNamespace(norm_e=norm("mtp_norm_e.weight"), norm_h=norm("mtp_norm_h.weight"),
                            norm=norm("mtp_norm.weight"), eagle_linear=project, layer_offset=0,
                            config=SimpleNamespace(num_hidden_layers=1),
                            layers={"0": lambda x, r: methods.block(layer, x, r)})
    expected["output"] = methods.model(model, None, torch.arange(n), h, embeds.float())
    subprocess.run([args.exe, tmp, str(n)], check=True)
    for name, target in expected.items():
        dtype = torch.bfloat16 if name == "cache" else torch.float32
        actual = torch.from_file(str(tmp / name), dtype=dtype, size=target.numel()).float().view_as(target)
        diff = (actual - target).abs().amax(1)
        rel = diff / target.abs().amax(1)
        print(f"{name} max_abs={diff.max():.6g} peak_relative={rel.max():.6g}")
        assert rel.max() < (0.008 if name == "cache" else 1e-4)
        del actual
    print(f"PASS: {n-1} target pairs and one random pair")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("checkpoint", "reference", "dump", "exe"):
        parser.add_argument("--"+arg, required=True, type=Path)
    parser.add_argument("--tokens", default="1,7164,201148,2761,20246,2764")
    with ExitStack() as stack, TemporaryDirectory() as folder:
        run(parser.parse_args(), stack, Path(folder))
