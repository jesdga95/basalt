"""PyTorch (CPU, float32) reference forward of the DMTP draft block: the parity oracle for the engine's port.

The drafter (a DFlash2DraftModel with hyper-connections and the MTP T1 residual) takes the 8-slot block
`[A, T1, MASK+1..MASK+6]`, the MTP hidden that proposed T1 and the target's taps for the committed context, and
returns the 6 scored hidden rows plus the T1 conditioner's Delta. Everything here is the design's formulas in
plain torch ops; the C++ test feeds the same case file and diffs `hidden` and `delta`.

    python tools/dmtp_reference.py CKPT_DIR --case CASE.npz --out OUT.npz   # forward, writes OUT.npz
    python tools/dmtp_reference.py --make-case OUT.npz --seed N [--ctx N]    # deterministic random case
    python tools/dmtp_reference.py CKPT_DIR --selftest                       # smoke check + max-abs per stage

The checkpoint has no embedding table, so a case carries the block's embeddings (`emb [8, 2048]`) next to its
token ids; Delta is added to slot 1 here, before the 4x replication.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

H, HC, LOW, HEADS, KVH, HD, FF, LAYERS = 2048, 4, 256, 16, 2, 256, 512, 5
STATE = HC * H          # the block state's width: 4 streams x 2048
ROT, THETA, EPS, WINDOW, MASK, CLIP = 64, 1e7, 1e-6, 2048, 248280, 1000.0
CONV_GROUPS, CONV_GROUP = 128, 16
BLOCK = 8


# ---- checkpoint -------------------------------------------------------------------------------
def tensor_table() -> dict:
    """Every tensor the forward reads with its exact shape."""
    t = {"mtp_prefix_conditioner.norm.weight": (H,), "mtp_prefix_conditioner.down_proj.weight": (LOW, H),
         "mtp_prefix_conditioner.proj.weight": (H, LOW), "fc.weight": (H, 5 * H), "hidden_norm.weight": (H,),
         "hc_mixer.hc_norm.weight": (STATE,), "hc_mixer.input_mix_weight_down.weight": (LOW, STATE),
         "hc_mixer.input_mix_weight_up.weight": (STATE, LOW)}
    for i in range(LAYERS):
        p = f"layers.{i}."
        t |= {p + "self_attn." + n + ".weight": s for n, s in (("q_proj", (HEADS * HD, H)), ("k_proj", (KVH * HD, H)),
                                                                ("v_proj", (KVH * HD, H)), ("o_proj", (H, HEADS * HD)),
                                                                ("output_gate_proj", (HEADS * HD, H)), ("q_norm", (HD,)),
                                                                ("k_norm", (HD,)))}
        t |= {p + "mlp." + n + "_proj.weight": s for n, s in (("gate", (FF, H)), ("up", (FF, H)), ("down", (H, FF)))}
        t |= {p + n + "_conv." + c: s for n in ("attention", "mlp") for c, s in (
            ("base_kernel", (2, 2, H)), ("kernel_projection.weight", (512, H)))}
        t |= {p + n + "_hc." + c: s for n in ("attn", "mlp") for c, s in (
            ("block_inject_weight.weight", (4, STATE)), ("hc_norm.weight", (STATE,)),
            ("input_mix_weight_down.weight", (LOW, STATE)), ("input_mix_weight_up.weight", (STATE, LOW)))}
    return t


def check_config(cfg: dict, path: Path):
    want = {"architectures": ["DFlash2DraftModel"], "hidden_size": H, "num_hidden_layers": LAYERS, "num_attention_heads": HEADS,
            "num_key_value_heads": KVH, "head_dim": HD, "intermediate_size": FF, "vocab_size": 248320, "rms_norm_eps": EPS,
            "rope_theta": THETA, "partial_rotary_factor": 0.25, "is_causal": False, "block_size": BLOCK}
    d = cfg.get("dflash_config") or {}
    dwant = {"mask_token_id": MASK, "mask_mode": "consecutive", "swa_window_size": WINDOW, "full_attention_layer_ids": [4],
             "target_layer_ids": [0, 10, 20, 30, 39], "fc_in_features": 5 * H, "hc_count": 4, "hc_lowrank": LOW,
             "hc_method": "gated_residual_simple", "use_attn_output_gate": True, "use_final_hc_mixer": True,
             "has_final_layernorm": False, "conv_type": "dflash2", "conv_kernel_size": 2, "conv_group_size": CONV_GROUP,
             "clip_mlp_output": CLIP, "mtp_t1_residual": True, "mtp_t1_residual_type": "frozen_t1_lowrank_rmsnorm",
             "mtp_t1_residual_eps": EPS, "mtp_t1_residual_norm_zero_centered_gamma": False, "mtp_t1_input_slot": 1,
             "scored_query_slots": [1, 2, 3, 4, 5, 6], "zero_centered_gamma.hc_norm": True}
    def flat(c):
        out = {k: v for k, v in c.items() if not isinstance(v, dict)}
        for k, v in c.items():
            if isinstance(v, dict):
                out |= {f"{k}.{a}": b for a, b in v.items()}
        return out
    top, df = flat(cfg), flat(d)
    bad = [f"{k}: {top.get(k, '<missing>')!r} != {v!r}" for k, v in want.items() if top.get(k) != v]
    bad += [f"dflash_config.{k}: {df.get(k, '<missing>')!r} != {v!r}" for k, v in dwant.items() if df.get(k) != v]
    bad += [f"layer_types: {cfg.get('layer_types')!r}"] if cfg.get("layer_types") != ["sliding_attention"] * 4 + ["full_attention"] else []
    if bad:
        raise SystemExit(f"{path}: config.json is not the checkpoint this reference implements\n  " + "\n  ".join(bad))


def load_model(ckpt: Path) -> dict:
    """config.json + model.safetensors, every weight float32 (BF16 in the file)."""
    cfg = json.loads((ckpt / "config.json").read_text(encoding="utf-8"))
    check_config(cfg, ckpt / "config.json")
    table = tensor_table()
    from safetensors import safe_open
    with safe_open(ckpt / "model.safetensors", framework="pt") as f:
        present = set(f.keys())
        # the candidate selector is the engine's unchanged DFlash2 walk, not read here
        selector = {f"candidate_selector.{n}" for n in ("hidden_projection.weight", "predecessor_codebook", "successor_codebook")}
        missing, extra = sorted(set(table) - present), sorted(present - set(table) - selector)
        if missing or extra:
            raise SystemExit(f"{ckpt / 'model.safetensors'}: tensor set mismatch\n  missing: {missing}\n  unexpected: {extra}")
        w = {}
        for name, shape in table.items():
            a = f.get_tensor(name)
            if tuple(a.shape) != shape:
                raise SystemExit(f"{ckpt / 'model.safetensors'}: {name} has shape {tuple(a.shape)}, expected {shape}")
            w[name] = a.to(torch.float32)
    return w


def synthetic_model(seed: int = 0) -> dict:
    """Weights of the exact shapes with small deterministic values (plumbing check without a checkpoint)."""
    g = torch.Generator().manual_seed(seed)
    w = {n: torch.randn(s, generator=g) * scale(n) for n, s in tensor_table().items()}
    return {n: v.to(torch.bfloat16).to(torch.float32) for n, v in w.items()}   # what a BF16 file holds


def scale(name: str) -> float:
    """Initializer-like magnitudes: norms near 1, projections ~ 1/sqrt(fan-in), conv base near identity taps."""
    if name.endswith("norm.weight"):
        return 0.02
    if name.endswith("base_kernel"):
        return 0.05
    return 1.0 / (H ** 0.5)


# ---- pieces of the forward -----------------------------------------------------------------------
def gemma_norm(x: torch.Tensor, gamma: torch.Tensor, eps: float = EPS, zero_centered: bool = True) -> torch.Tensor:
    """RMSNorm over the last dim: x * rsqrt(mean(x^2)+eps) * (1+gamma); plain weight when not zero-centered."""
    w = 1.0 + gamma if zero_centered else gamma
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def hc_norm_mix(x: torch.Tensor, w: dict, p: str) -> tuple[torch.Tensor, torch.Tensor]:
    """xhat_i = grouped Gemma norm(x_i); w = sigmoid(W_up silu((W_down xhat)/4)); mixed = mean_i(w_i xhat_i)."""
    xhat = gemma_norm(x, w[p + "hc_norm.weight"])                                   # [8, 8192]
    z = torch.nn.functional.linear(xhat, w[p + "input_mix_weight_down.weight"]) / 4  # [8, 256]
    mix = torch.sigmoid(torch.nn.functional.linear(torch.nn.functional.silu(z), w[p + "input_mix_weight_up.weight"]))
    mix = mix.view(-1, HC, H)                                                        # [8, 4, 2048]
    mixed = (mix * xhat.view(-1, HC, H)).mean(1)                                     # [8, 2048]
    return xhat, mixed


def conv_coefficients(delta_w: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """delta = W_kp @ z, read as [rows, 2 sides, 2 taps, 128 groups]."""
    return torch.nn.functional.linear(z, delta_w).view(z.shape[0], 2, 2, H // CONV_GROUP)


def dyn_conv(z: torch.Tensor, c: torch.Tensor, base: torch.Tensor, side: int) -> torch.Tensor:
    """out[n,g,ch] = (base[side,0,g*16+ch]+c[n,0,g]) z[n,g,ch] + (base[side,1,..]+c[n,1,g]) z[n-1,g,ch] * (n mod 8 >= 1)."""
    rows = z.shape[0]
    zg = z.view(rows, H // CONV_GROUP, CONV_GROUP)
    b0 = base[side, 0].view(H // CONV_GROUP, CONV_GROUP)
    b1 = base[side, 1].view(H // CONV_GROUP, CONV_GROUP)
    cur = (b0 + c[:, 0].unsqueeze(-1)) * zg
    prev = torch.zeros_like(zg)
    prev[1:] = zg[:-1]
    prev *= (torch.arange(rows) % BLOCK >= 1).view(rows, 1, 1).to(z.dtype)  # row 0 of each block of 8 has no previous tap
    return (cur + (b1 + c[:, 1].unsqueeze(-1)) * prev).reshape(rows, H)


def rope(x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """Neox partial rotary on the first ROT dims of each head: rotate_half, absolute positions."""
    half = ROT // 2
    inv = THETA ** (-torch.arange(0, half, dtype=torch.float32) * 2.0 / ROT)
    ang = pos.to(torch.float32)[:, None] * inv[None, :]                            # [rows, 32]
    cos, sin = torch.cos(ang), torch.sin(ang)
    out = x.clone()
    a, b = x[..., :half], x[..., half:ROT]
    out[..., :half] = a * cos[:, None, :] - b * sin[:, None, :]
    out[..., half:ROT] = b * cos[:, None, :] + a * sin[:, None, :]
    return out


def attention(m: torch.Tensor, pos: torch.Tensor, ctx_k, ctx_v, ctx_pos, layer: int, w: dict, p: str, trace: list):
    """q/k/v from the conv-prepared input; per-head Gemma norm; partial RoPE; masked softmax over block + context."""
    q = torch.nn.functional.linear(m, w[p + "q_proj.weight"]).view(BLOCK, HEADS, HD)
    k = torch.nn.functional.linear(m, w[p + "k_proj.weight"]).view(BLOCK, KVH, HD)
    v = torch.nn.functional.linear(m, w[p + "v_proj.weight"]).view(BLOCK, KVH, HD)
    q = rope(gemma_norm(q, w[p + "q_norm.weight"]), pos)
    k = rope(gemma_norm(k, w[p + "k_norm.weight"]), pos)
    trace.append((p + "q_norm+rope", q.abs().max().item()))

    keys = torch.cat([ctx_k[layer], k])                                             # [T+8, 2, 256]
    vals = torch.cat([ctx_v[layer], v])
    kpos = torch.cat([ctx_pos, pos])
    G = HEADS // KVH                                                           # GQA: 8 query heads per kv head
    qh = q.view(BLOCK, KVH, G, HD).permute(1, 2, 0, 3)                            # [2, 8, 8, 256]
    logits = torch.einsum("hgqd,hkd->hgqk", qh, keys.permute(1, 0, 2)) / (HD ** 0.5)
    visible = torch.ones(BLOCK, kpos.shape[0], dtype=torch.bool)                    # every block row sees all 8 rows
    if layer == 4:
        visible[:, BLOCK:] = True                                                   # full layer: all context
    else:
        visible[:, BLOCK:] = ctx_pos[None, :] >= (pos[0] - WINDOW)                  # anchor-relative window
    logits = logits.masked_fill(~visible[None, None], float("-inf"))
    probs = torch.softmax(logits, -1)                                               # [2, 8, 8, T+8]
    attn = torch.einsum("hgqk,hkd->hgqd", probs, vals.permute(1, 0, 2))             # [2, 8, 8, 256]
    attn = attn.permute(2, 0, 1, 3).reshape(BLOCK, HEADS * HD)
    gate = torch.nn.functional.linear(m, w[p + "output_gate_proj.weight"])
    out = torch.nn.functional.linear(attn * torch.sigmoid(gate), w[p + "o_proj.weight"])
    trace.append((p + "attn_probs", probs.abs().max().item()))
    return out


def mlp(m: torch.Tensor, w: dict, p: str) -> torch.Tensor:
    """down(silu(gate(h)) * up(h))."""
    return torch.nn.functional.linear(torch.nn.functional.silu(torch.nn.functional.linear(m, w[p + "gate_proj.weight"]))
                                      * torch.nn.functional.linear(m, w[p + "up_proj.weight"]), w[p + "down_proj.weight"])


def sublayer(x: torch.Tensor, kind: str, w: dict, p: str, ctx, layer: int, trace: list) -> torch.Tensor:
    """GatedResidual hyper-connection sublayer: norm/mix, conv prepare, sublayer, conv finish, gated add per stream."""
    xhat, mixed = hc_norm_mix(x, w, p + kind + "_hc.")
    conv = p + ("attention_conv." if kind == "attn" else "mlp_conv.")
    delta = conv_coefficients(w[conv + "kernel_projection.weight"], mixed)
    m = dyn_conv(mixed, delta[:, 0], w[conv + "base_kernel"], 0)                  # prepare
    if kind == "attn":
        y = attention(m, ctx[0], ctx[1], ctx[2], ctx[3], layer, w, p + "self_attn.", trace)
    else:
        y = mlp(m, w, p + "mlp.")
    y = dyn_conv(y, delta[:, 1], w[conv + "base_kernel"], 1)                      # finish
    if kind == "mlp":
        y = y.clamp(-CLIP, CLIP)
    g = 2 * torch.sigmoid(torch.nn.functional.linear(xhat, w[p + kind + "_hc.block_inject_weight.weight"]) / 4)  # [8, 4]
    x = x.view(BLOCK, HC, H) + g[:, :, None] * y[:, None, :]
    trace.append((f"layer{layer}.{kind}", x.abs().max().item()))
    return x.view(BLOCK, STATE)


def forward(w: dict, emb: torch.Tensor, h_mtp: torch.Tensor, taps: torch.Tensor, ctx_pos, block_pos) -> tuple:
    """The block forward. Returns (hidden [6, 2048], delta [2048], trace of max-abs per stage)."""
    trace = []
    # T1 conditioner: Delta = proj(down(RMSNorm_gamma(h_mtp))), plain weight, added to slot 1 before replication
    hn = h_mtp * torch.rsqrt(h_mtp.pow(2).mean() + EPS) * w["mtp_prefix_conditioner.norm.weight"]
    delta = torch.nn.functional.linear(torch.nn.functional.linear(hn, w["mtp_prefix_conditioner.down_proj.weight"]),
                                       w["mtp_prefix_conditioner.proj.weight"])
    emb = emb.clone()
    emb[1] = emb[1] + delta
    x = emb[:, None, :].expand(BLOCK, HC, H).reshape(BLOCK, STATE)               # E(token) replicated 4x per slot
    trace.append(("delta", delta.abs().max().item()))

    # context: taps -> fc -> hidden_norm -> ctx; per layer k (k_norm + RoPE at its absolute position), v
    ctx = gemma_norm(torch.nn.functional.linear(taps, w["fc.weight"]), w["hidden_norm.weight"])
    pos = block_pos + torch.arange(BLOCK)
    ck = [rope(gemma_norm(torch.nn.functional.linear(ctx, w[f"layers.{i}.self_attn.k_proj.weight"]).view(-1, KVH, HD),
                          w[f"layers.{i}.self_attn.k_norm.weight"]), ctx_pos) for i in range(LAYERS)]
    cv = [torch.nn.functional.linear(ctx, w[f"layers.{i}.self_attn.v_proj.weight"]).view(-1, KVH, HD) for i in range(LAYERS)]
    trace.append(("ctx", ctx.abs().max().item()))

    for i in range(LAYERS):
        x = sublayer(x, "attn", w, f"layers.{i}.", (pos, ck, cv, ctx_pos), i, trace)
        x = sublayer(x, "mlp", w, f"layers.{i}.", (pos, ck, cv, ctx_pos), i, trace)
    xhat, hidden = hc_norm_mix(x, w, "hc_mixer.")                                  # final mixer, no final norm
    trace.append(("hidden", hidden.abs().max().item()))
    return hidden[1:7], delta, trace


# ---- cases ---------------------------------------------------------------------------------------
def make_case(path: Path, seed: int, ctx: int):
    """Random ids with the slot pattern, block embeddings, taps and positions (sliding layers see the last 2048 rows)."""
    torch.manual_seed(seed)
    block_pos = max(ctx, 1000)
    vocab = 248320
    tokens = torch.randint(0, vocab - 40, (BLOCK,), dtype=torch.int64)              # keep away from the mask range
    tokens[2:] = MASK + torch.arange(1, 7)                                         # slot j>=2: mask + (j-1)
    ctx_pos = torch.arange(block_pos - ctx, block_pos, dtype=torch.int64)         # a contiguous run ending at block_pos-1
    np.savez(path, tokens=tokens.to(torch.int32).numpy(),
             emb=torch.randn(BLOCK, H).numpy().astype(np.float32), h_mtp=torch.randn(H).numpy().astype(np.float32),
             taps=torch.randn(ctx, 5 * H).numpy().astype(np.float32), ctx_pos=ctx_pos.numpy(),
             block_pos=np.int64(block_pos))
    print(f"{path}: tokens {tokens.tolist()}, block_pos {block_pos}, ctx rows {ctx}")


def load_case(path: Path) -> dict:
    with np.load(path) as z:
        c = {k: z[k] for k in z.files}
    need = {"tokens": ((BLOCK,), np.int32), "emb": ((BLOCK, H), np.float32), "h_mtp": ((H,), np.float32),
            "taps": ((None, 5 * H), np.float32), "ctx_pos": ((None,), np.int64), "block_pos": ((), np.int64)}
    for k, (s, dt) in need.items():
        if k not in c:
            raise SystemExit(f"{path}: case is missing `{k}`")
        if len(s) != c[k].ndim or any(a is not None and a != b for a, b in zip(s, c[k].shape)) or c[k].dtype != dt:
            raise SystemExit(f"{path}: `{k}` is {c[k].dtype} {c[k].shape}, expected {dt} {s}")
    if c["taps"].shape[0] != c["ctx_pos"].shape[0]:
        raise SystemExit(f"{path}: taps has {c['taps'].shape[0]} rows, ctx_pos {c['ctx_pos'].shape[0]}")
    if c["ctx_pos"].size and int(c["ctx_pos"].max()) >= int(c["block_pos"]):
        raise SystemExit(f"{path}: context rows must lie before block_pos")
    tokens = c["tokens"]
    if tokens[2:].tolist() != [MASK + j for j in range(1, 7)] or not (0 <= tokens[:2]).all() or (tokens[:2] >= 248320).any():
        raise SystemExit(f"{path}: tokens must be [A, T1, MASK+1..MASK+6], got {tokens.tolist()}")
    return c


def run(w: dict, c: dict):
    t = lambda k: torch.from_numpy(np.ascontiguousarray(c[k]))
    return forward(w, t("emb").to(torch.float32), t("h_mtp").to(torch.float32), t("taps").to(torch.float32),
                   t("ctx_pos").to(torch.int64), t("block_pos").to(torch.int64).reshape(()))


def selftest(ckpt: Path, w: dict):
    """Shapes, dtypes, finiteness, determinism and the max-abs of each stage on a small random case."""
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "case.npz"
        make_case(path, 11, 3000)
        c = load_case(path)
    hidden, delta, trace = run(w, c)
    hidden2, delta2, _ = run(w, c)
    ok = (hidden.shape == (6, H) and delta.shape == (H,) and hidden.dtype == delta.dtype == torch.float32
          and bool(torch.isfinite(hidden).all()) and bool(torch.isfinite(delta).all())
          and torch.equal(hidden, hidden2) and torch.equal(delta, delta2))
    print(f"{'stage':28s} {'max |value|':>12s}")
    for name, v in trace:
        print(f"{name:28s} {v:12.6e}")
    print(f"hidden {tuple(hidden.shape)} {hidden.dtype}, max-abs {hidden.abs().max():.6e}; delta max-abs {delta.abs().max():.6e}")
    print(f"deterministic: {torch.equal(hidden, hidden2) and torch.equal(delta, delta2)}")
    print("SELFTEST OK" if ok else "SELFTEST FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    torch.set_default_dtype(torch.float32)
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ckpt", nargs="?", help="the drafter's directory (config.json + model.safetensors)")
    ap.add_argument("--synthetic", action="store_true", help="weights of the exact shapes with deterministic small values")
    ap.add_argument("--make-case", type=Path, help="write a random case and exit")
    ap.add_argument("--case", type=Path, help="run this case")
    ap.add_argument("--out", type=Path, help="write hidden + delta here")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--ctx", type=int, default=3000)
    args = ap.parse_args()
    if args.make_case:
        make_case(args.make_case, args.seed, args.ctx)
        sys.exit(0)
    if not args.ckpt and not args.synthetic:
        raise SystemExit("dmtp_reference: give CKPT_DIR, or --synthetic")
    w = synthetic_model(args.seed) if args.synthetic else load_model(Path(args.ckpt))
    if args.selftest:
        sys.exit(selftest(Path(args.ckpt) if args.ckpt else None, w))
    if not (args.case and args.out):
        raise SystemExit("dmtp_reference: --case needs --out")
    c = load_case(args.case)
    hidden, delta, _ = run(w, c)
    np.savez(args.out, hidden=hidden.numpy().astype(np.float32), delta=delta.numpy().astype(np.float32))
    print(f"{args.out}: hidden {tuple(hidden.shape)} (max-abs {hidden.abs().max():.6e}), delta max-abs {delta.abs().max():.6e}")
