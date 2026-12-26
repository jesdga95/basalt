#!/usr/bin/env python3
"""The inputs of dory2_forward_test: a small seeded Dory 2.0 checkpoint and its reference logits.

  make_reference.py checkpoint RELEASE OUT [--rank N] [--nvfp4]   RELEASE has the release's config and tokenizer files
  make_reference.py reference CHECKPOINT LOOPS TOKENS OUT.bin     the layout is in forward_test.cpp

The checkpoint has every layer kind and a small residual gain, so rounding does not grow from layer to layer. The
reference runs on the CPU in float64 and rounds where the kernels round: the products' activations to bf16, and in the
attention K, V, the scaled query and a chunk's probabilities to fp16."""
import argparse, json, math, pathlib, re, shutil
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

GDP, ATTENTION, MLP = "linear_attention", "full_attention", "mlp"
GAIN = 0.1       # of the matrices that write to the residual
CHUNK = 32       # cells the attention kernel sums at a time
E2M1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float64)
MID = E2M1[:-1] + (E2M1[1:] - E2M1[:-1]) / 2


def tiny_weights(types, rank):
    """The seeded tensors by their release names. The order of the draws is part of the result."""
    torch.manual_seed(7)
    D, C, V, vd, kd, M, Hv = 256, 32, 131072, 12 * 32, 2 * 64, 3, 12
    w = {}

    def mat(n, rows, cols, g=1.0): w[n + ".weight"] = torch.randn(rows, cols) * g / cols**0.5

    def bias(n, size): w[n + ".bias"] = torch.randn(size) * 0.1

    def head(n, out, g=0.3): mat(n, out, C, g); bias(n, out)

    def near1(n): return 1 + 0.2 * torch.randn(n)

    w["model.embed_tokens.weight"] = torch.randn(V, D)
    mat("lm_head", V, D, 2.0)
    w["model.norm_f.weight"] = near1(D)
    for i, t in enumerate(types):
        p = f"model.layers.{i}."
        m = p + "mixer."
        w[p + "norm.weight"] = near1(D)
        if t == MLP:
            mat(m + "up_proj", 512, D); mat(m + "down_proj", D, 512)
        elif t == ATTENTION:
            mat(m + "q_proj", 512, D, 3.0); mat(m + "k_proj", 256, D, 3.0); mat(m + "v_proj", 256, D); mat(m + "o_proj", D, 512)
        else:
            for q, n in (("z", vd), ("v", M * vd), ("k", M * kd), ("q", kd), ("b", M * Hv), ("a", Hv)): mat(m + q + "_proj", n, D)
            mat(m + "out_proj", D, vd)
            w[m + "conv1d.weight"] = torch.randn(M * vd + (M + 1) * kd, 1, 4) * 0.3 + torch.tensor([0, 0, 0, 1.0])
            w[m + "A_log"] = torch.rand(Hv) * 2 - 1
            w[m + "dt_bias"] = torch.rand(Hv) * 3 - 5
            w[m + "norm.weight"] = near1(vd)
        if i >= 3:
            c = p + "loop_conditioning."
            for n in ("gamma_head", "beta_head", "gate_head"): head(c + n, D)
            head(c + "adapter_gate", rank, 1.0); mat(c + "down_proj", rank, D); mat(c + "up_proj", D, rank)
    for n, cols in (("0", 2 * C), ("2", C)):
        mat("model.loop_conditioner.mlp." + n, C, cols, 2.0); bias("model.loop_conditioner.mlp." + n, C)
    for n in ("entry_beta", "entry_gamma", "exit_gate", "input_mix"): head("model.loop_seam." + n, D)
    w["model.loop_seam.entry_norm.weight"] = near1(D)
    mat("model.state_update.proj", D, D); bias("model.state_update.proj", D)
    w["model.state_update.base_alpha_raw"] = torch.randn(D) * 0.2 + 0.5
    for k in w:
        if k.endswith(("mixer.o_proj.weight", "mixer.out_proj.weight", "mixer.down_proj.weight", "loop_conditioning.up_proj.weight")):
            w[k] = w[k] * GAIN
    return {k: v.to(torch.bfloat16).contiguous() for k, v in w.items()}


def nvfp4(w):
    """[out, in] -> packed codes [out, in/2], E4M3 block scales [out, in/16] and the F32 matrix scale."""
    out, n = w.shape
    amax = w.abs().max().item()
    sc2 = torch.tensor(amax / (6 * 448) if amax > 0 else 1.0, dtype=torch.float32)
    blk = w.reshape(out, n // 16, 16)
    s = (blk.abs().amax(-1) / 6 / sc2.double()).clamp(min=2 ** -9, max=448).to(torch.float8_e4m3fn)
    x = blk / (s.double() * sc2.double()).unsqueeze(-1)
    nib = (torch.bucketize(x.abs(), MID) + 8 * (x < 0).long()).reshape(out, n).to(torch.uint8)
    return (nib[:, 0::2] | (nib[:, 1::2] << 4)).contiguous(), s, sc2


def mxfp8(w):
    """[out, in] -> E4M3 codes [out, in] and the biased block exponents [out, in/32]."""
    out, n = w.shape
    blk = w.reshape(out, n // 32, 32)
    amax = blk.abs().amax(-1)
    k = torch.where(amax > 0, torch.ceil(torch.log2(amax / 448).clamp(min=-200)), torch.zeros_like(amax))
    e = (k + 127).clamp(1, 254).to(torch.uint8)
    code = (blk / torch.pow(2.0, e.double() - 127).unsqueeze(-1)).float().to(torch.float8_e4m3fn)
    return code.reshape(out, n).contiguous(), e


def quantize(raw, types):
    """The release's storage: every kind of matrix cycles through formats, and a matrix takes the next one its width fits."""
    cycle = {"head": "M", "gdp": "NMNBNM", "attention": "NMNM", "mlp": "NMNM", "adapter": "NM", "cond": "NMB", "state": "M"}

    def kind(n):
        if n == "lm_head.weight": return "head"
        if n.startswith("model.state_update.proj"): return "state"
        if n.startswith(("model.loop_conditioner.mlp", "model.loop_seam.")): return "cond"
        m = re.match(r"model\.layers\.(\d+)\.(mixer|loop_conditioning)\.(\w+)", n)
        if not m: return None
        if m[2] == "loop_conditioning": return "adapter" if m[3] in ("down_proj", "up_proj", "adapter_gate") else "cond"
        return {MLP: "mlp", ATTENTION: "attention"}.get(types[int(m[1])], "gdp")

    def layer(n): return int(re.search(r"layers\.(\d+)", n)[1]) if "layers." in n else -1

    out, formats, used = {}, {n: "BF16" for n in raw}, {}
    for n in sorted(raw, key=lambda n: (layer(n), n)):
        t, k = raw[n], kind(n)
        f = "B"
        if k and n.endswith(".weight") and t.dim() == 2:
            i = used[k] = used.get(k, -1) + 1
            want = cycle[k][i % len(cycle[k])]
            f = next(g for g in (want, "N", "M", "B") if t.shape[1] % {"N": 64, "M": 128, "B": 1}[g] == 0)
        if f == "N": out[n], out[n + "_scale"], out[n + "_scale_2"] = nvfp4(t.double()); formats[n] = "NVFP4"
        elif f == "M": out[n], out[n + "_scale"] = mxfp8(t.double()); formats[n] = "MXFP8"
        else: out[n] = t
    return out, formats


def write_checkpoint(a):
    release, out = pathlib.Path(a.release), pathlib.Path(a.out)
    c = json.loads((release / "config.json").read_text())
    c.pop("per_tensor_quantization", None)
    types = [GDP, MLP, ATTENTION, GDP, MLP, ATTENTION, MLP, GDP, ATTENTION, MLP]
    c.update(vocab_size=131072, hidden_size=256, intermediate_size=512, num_attention_heads=4, num_key_value_heads=2, head_dim=128,
             linear_num_value_heads=12, linear_value_head_dim=32, linear_num_key_heads=2, linear_key_head_dim=64,
             n_input_layers=3, n_recurrent_layers=4, n_output_layers=3, num_hidden_layers=10,
             loop_conditioning_hidden_size=32, loop_adapter_rank=a.rank, layer_types=types)
    w = tiny_weights(types, a.rank)
    out.mkdir(parents=True, exist_ok=True)
    if a.nvfp4:
        w, formats = quantize(w, types)
        c["per_tensor_quantization"] = {"version": 1, "allocation": "quantization_allocation.json", "activations": "bfloat16"}
        (out / "quantization_allocation.json").write_text(json.dumps({"name": "tiny", "formats": formats}, indent=1))
    save_file(w, str(out / "model.safetensors"), metadata={"format": "pt"})
    (out / "config.json").write_text(json.dumps(c, indent=1))
    for f in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"):
        shutil.copy(release / f, out / f)
    print(f"{out}: {len(w)} tensors")


def dequant(raw):
    """Every tensor in float64; NVFP4 and MXFP8 matrices exactly."""
    out = {}
    for k, t in raw.items():
        if k.endswith(("_scale", "_scale_2")): continue
        if k + "_scale_2" in raw:
            b = t.to(torch.int64)
            nib = torch.stack([b & 15, b >> 4], -1).reshape(t.shape[0], -1)
            scale = raw[k + "_scale"].float().double().repeat_interleave(16, dim=1)
            out[k] = E2M1[nib & 7] * (1 - 2 * ((nib >> 3) & 1)).double() * scale * raw[k + "_scale_2"].double()
        elif k + "_scale" in raw:
            out[k] = t.float().double() * torch.pow(2.0, raw[k + "_scale"].double() - 127).repeat_interleave(32, dim=1)
        else: out[k] = t.double()
    return out


def half(x): return x.half().double()


def l2(x): return x / torch.sqrt((x * x).sum(-1, keepdim=True) + 1e-6)


class Dory2:
    def __init__(self, path):
        p = pathlib.Path(path)
        self.c = json.loads((p / "config.json").read_text())
        with safe_open(str(p / "model.safetensors"), "pt") as s: self.w = dequant({k: s.get_tensor(k) for k in s.keys()})
        self.eps = self.c["rms_norm_eps"]

    def rms(self, x, name): return x / torch.sqrt((x * x).mean(-1, keepdim=True) + self.eps) * self.w[name + ".weight"]

    def lin(self, name, x):
        """The products on the GPU take bf16 activations; the conditioning heads run on the host."""
        if name in ("lm_head", "model.state_update.proj") or ".mixer." in name or name.endswith(("conditioning.up_proj", "conditioning.down_proj")):
            x = x.to(torch.bfloat16).double()
        y, b = x @ self.w[name + ".weight"].T, self.w.get(name + ".bias")
        return y if b is None else y + b

    def cond(self, k, n):
        half_dim, most = self.c["loop_conditioning_hidden_size"] // 2, self.c["loop_conditioning_max_loops"]
        f = torch.exp(-math.log(100.0) * torch.arange(half_dim, dtype=torch.float64) / half_dim)
        x = torch.cat([g(v * f * 100.0) for v in ((k + 1) / n, min(n, most) / most) for g in (torch.cos, torch.sin)])
        return self.lin("model.loop_conditioner.mlp.2", F.silu(self.lin("model.loop_conditioner.mlp.0", x)))

    def attention(self, m, y):
        c, T = self.c, y.shape[0]
        H, G, d = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        q = half(self.lin(m + "q_proj", y).view(T, H, d) / math.sqrt(d) / math.log(2))
        k, v = (half(self.lin(m + n, y).view(T, G, d)) for n in ("k_proj", "v_proj"))
        out = torch.empty(T, H, d, dtype=torch.float64)
        for t in range(T):
            for h in range(H):
                g = h // (H // G)
                s = k[: t + 1, g] @ q[t, h]
                top, o, z = s.max(), 0, 0
                for a in range(0, t + 1, CHUNK):
                    part = s[a : a + CHUNK]
                    p, scale = torch.exp2(part - part.max()), torch.exp2(part.max() - top)
                    o = o + scale * (half(p) @ v[a : min(a + CHUNK, t + 1), g])
                    z = z + scale * p.sum()
                out[t, h] = o / z
        return self.lin(m + "o_proj", out.reshape(T, H * d))

    def gdp(self, m, y):
        c, T = self.c, y.shape[0]
        Hv, V, Hk, K = (c[x] for x in ("linear_num_value_heads", "linear_value_head_dim", "linear_num_key_heads", "linear_key_head_dim"))
        M, taps, VD, KD = c["linear_num_householder"], c["linear_conv_kernel_dim"], Hv * V, Hk * K
        z, v, k, q, b, a = (self.lin(m + r + "_proj", y) for r in "zvkqba")
        mixed = torch.cat([v, k, q], -1)
        rows = torch.cat([torch.zeros(taps - 1, mixed.shape[1], dtype=torch.float64), mixed])
        cw = self.w[m + "conv1d.weight"].view(-1, taps)
        S = torch.zeros(Hv, V, K, dtype=torch.float64)
        kh = torch.arange(Hv) // (Hv // Hk)
        o = torch.empty(T, Hv, V, dtype=torch.float64)
        for t in range(T):
            x = F.silu(sum(rows[t + j] * cw[:, j] for j in range(taps)))
            S = S * torch.exp(-torch.exp(self.w[m + "A_log"]) * F.softplus(a[t] + self.w[m + "dt_bias"]))[:, None, None]
            for s in range(M):
                vs = x[s * VD : (s + 1) * VD].view(Hv, V)
                ks = l2(x[M * VD + s * KD : M * VD + (s + 1) * KD].view(Hk, K))[kh]
                r = (vs - (S * ks[:, None, :]).sum(-1)) * torch.sigmoid(b[t, s * Hv : (s + 1) * Hv])[:, None]
                S = S + r[:, :, None] * ks[:, None, :]
            qs = l2(x[M * (VD + KD) :].view(Hk, K))[kh] * K**-0.5
            o[t] = (S * qs[:, None, :]).sum(-1)
        y = (o.view(T, VD) * F.silu(z)).view(T, Hk, VD // Hk)
        y = (y / torch.sqrt((y * y).mean(-1, keepdim=True) + self.eps)).view(T, VD) * self.w[m + "norm.weight"]
        return self.lin(m + "out_proj", y)

    def layer(self, i, x, cv):
        p, kind = f"model.layers.{i}.", self.c["layer_types"][i]
        m, c = p + "mixer.", p + "loop_conditioning."
        y = self.rms(x, p + "norm")
        if cv is not None:
            y = (1 + self.lin(c + "gamma_head", cv)) * y + self.lin(c + "beta_head", cv)
            y = y + self.lin(c + "up_proj", self.lin(c + "adapter_gate", cv) * self.lin(c + "down_proj", y))
        if kind == MLP: y = self.lin(m + "down_proj", F.relu(self.lin(m + "up_proj", y)) ** 2)
        else: y = (self.attention if kind == ATTENTION else self.gdp)(m, y)
        return x + (y if cv is None else (1 + self.lin(c + "gate_head", cv)) * y)

    def forward(self, tokens, loops):
        """Logits of every token."""
        ni, nr, no = (self.c[f"n_{b}_layers"] for b in ("input", "recurrent", "output"))
        seam, inp = "model.loop_seam.", self.w["model.embed_tokens.weight"][tokens]
        for i in range(ni): inp = self.layer(i, inp, None)
        s = inp
        for k in range(loops):
            cv, x = self.cond(k, loops), s + inp
            beta = torch.sigmoid(self.lin("model.state_update.proj", x)) * F.softplus(self.w["model.state_update.base_alpha_raw"])
            if k:
                x = (1 + self.lin(seam + "entry_gamma", cv)) * self.rms(x, seam + "entry_norm") + self.lin(seam + "entry_beta", cv)
                x = x + self.lin(seam + "input_mix", cv) * inp
            for i in range(ni, ni + nr): x = self.layer(i, x, cv)
            new = s + beta * (x - s)
            s = s + ((1.0 if k == 0 else 0.0) + self.lin(seam + "exit_gate", cv)) * (new - s)
        for i in range(ni + nr, ni + nr + no): s = self.layer(i, s, cv)
        return self.lin("lm_head", self.rms(s, "model.norm_f"))


@torch.no_grad()
def write_reference(a):
    m = Dory2(a.checkpoint)
    tokens = torch.randint(0, m.c["vocab_size"], (a.tokens,), generator=torch.Generator().manual_seed(3))
    y = m.forward(tokens, a.loops)
    with open(a.out, "wb") as f:
        np.array([a.loops, *y.shape], np.int32).tofile(f)
        tokens.numpy().astype(np.int32).tofile(f)
        y.numpy().astype(np.float32).tofile(f)
    print(f"{a.out}: {a.loops} loops, {tuple(y.shape)} logits")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)
    c = sub.add_parser("checkpoint"); c.set_defaults(run=write_checkpoint)
    c.add_argument("release"); c.add_argument("out"); c.add_argument("--rank", type=int, default=16); c.add_argument("--nvfp4", action="store_true")
    r = sub.add_parser("reference"); r.set_defaults(run=write_reference)
    r.add_argument("checkpoint"); r.add_argument("loops", type=int); r.add_argument("tokens", type=int); r.add_argument("out")
    a = ap.parse_args()
    a.run(a)


if __name__ == "__main__":
    main()
