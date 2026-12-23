"""Cases for tests/kernels/block_draft_parity.cpp from a clover_moe checkpoint's own PyTorch code: one real GDN layer's
weights, random rows and committed state.   block_draft_cases.py CHECKPOINT OUT.bin"""
import importlib, json, pathlib, struct, sys, types
import torch
from safetensors import safe_open

ck, out = pathlib.Path(sys.argv[1]).resolve(), sys.argv[2]
pkg = pathlib.Path("/tmp/clover_ref"); pkg.mkdir(exist_ok=True); (pkg / "__init__.py").touch()
for n in ("configuration_clover_moe", "modeling_clover_moe", "sampling_clover_moe"):
    (pkg / f"{n}.py").write_text((ck / f"{n}.py").read_text())
sys.path.insert(0, "/tmp")
try:
    import transformers
except ImportError:      # only base classes and output containers are taken from it: the layer's math is torch alone
    class Stub(types.ModuleType):
        __path__ = []
        def __getattr__(self, n):
            if n.startswith("__"): raise AttributeError(n)
            return type(n, (), {"__init__": lambda s, **k: s.__dict__.update(k)})
    for n in ("", ".configuration_utils", ".modeling_outputs", ".generation", ".generation.utils"):
        sys.modules["transformers" + n] = Stub("transformers" + n)
M = importlib.import_module("clover_ref.modeling_clover_moe")
cfg = types.SimpleNamespace(**json.load(open(ck / "config.json")))
index = json.load(open(ck / "model.safetensors.index.json"))["weight_map"]
torch.manual_seed(0)
perm = torch.tensor([2 * k + j for j in range(2) for k in range(16)])     # the pack's value heads: h meets key head h % 16
with open(out, "wb") as f, torch.no_grad():
    w = lambda t, d="<f4": f.write(t.contiguous().float().numpy().astype(d).tobytes())
    cases = [(l, T) for l in (0, 18, 38) for T in (4, 8, 16)]
    f.write(struct.pack("<i", len(cases)))
    for layer, T in cases:
        g = M.CloverGatedDeltaNet(cfg).float(); p = f"model.layers.{layer}.linear_attn."
        sd = {}
        for k in g.state_dict():
            with safe_open(ck / index[p + k], "pt") as h: sd[k] = h.get_tensor(p + k).float()
        g.load_state_dict(sd)
        x = torch.randn(1, T, cfg.hidden_size) * 0.5
        conv = torch.randn(1, g.channels, 3) * 0.5
        ssm = torch.randn(1, 32, 128, 128) * 0.1       # [head, value, key]
        seen = {}
        g.out_proj.register_forward_pre_hook(lambda m, a: seen.update(y=a[0]))
        g.forward(x, {"conv": conv, "ssm": ssm}, torch.ones(1, T, dtype=torch.bool), True)
        ch = lambda t, dim: torch.cat((t.narrow(dim, 0, 4096), t.narrow(dim, 4096, 4096).unflatten(dim, (32, 128)).index_select(dim, perm).flatten(dim, dim + 1)), dim)
        logits = torch.randn(1, T, 256) * 2.5
        masked = M.coreset_torch(logits, torch.ones(1, T, dtype=torch.bool), 8, cfg.moe_block_coreset_top_p)
        f.write(struct.pack("<7if", T, g.channels, cfg.hidden_size, 16, 32, 256, 8, cfg.moe_block_coreset_top_p))
        w(ssm[0][perm].permute(2, 0, 1)); w(ch(conv[0], 0))
        w(ch(g.in_proj_qkv(x)[0], 1)); w(ch(sd["conv1d.weight"][:, 0], 0)); w(ch(sd["conv_right_weight"][:, 0], 0))
        w(x[0])
        f.write((sd["in_proj_a.weight"][perm].contiguous().numpy().view("<u4") >> 16).astype("<u2").tobytes())
        w(sd["dt_bias"][perm]); w(-sd["A_log"][perm].exp())
        w(g.in_proj_z(x)[0].view(T, 32, 128)[:, perm]); w(sd["norm.weight"])
        w(sd["bd_softmax_logit_scale"][perm]); w(sd["bd_softmax_history_bias"][perm]); w(sd["bd_softmax_history_c"][perm])
        w(seen["y"][0].view(T, 32, 128)[:, perm])
        pad = torch.zeros(T, 1)
        w(torch.cat((logits[0], pad), 1)); w(torch.cat((masked[0].clamp_min(-1e30), pad), 1))
print("wrote", len(cases), "cases")
