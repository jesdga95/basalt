"""Forward parity of the DMTP block drafter (decode/dmtp.cpp) against tools/dmtp_reference.py, on a two-section mini pack.

The reference is the oracle: a PyTorch (CPU, float32) run of the design's formulas over the checkpoint's BF16 tensors.  The
engine's side is `qwen4exp_dmtp_forward_test`, which loads a pack holding just `meta` (with meta.dmtp as
tools/convert/dmtp_attach.py writes it) and the drafter's safetensors as the `dmtp` section, commits the case's context rows
and runs one block forward from the case's embedding rows (draft_core, before the head).  Both read the same case
(tools/dmtp_reference.py --make-case): the reference its npz, the engine a plain binary form of the same arrays.  The
scored hidden rows [6, 2048] and the T1 conditioner's delta [2048] are diffed: max abs and max rel error reported, the
hidden rows's rel error asserted under 2e-2 (the engine packs its activations to BF16 for the window gemm and rounds the
attention's keys and values to fp16; the reference is float32 throughout).

    python tests/models/qwen4exp/dmtp_parity_test.py                    # the real checkpoint, one seeded case
    python tests/models/qwen4exp/dmtp_parity_test.py --synthetic --seed 3        # weights of the exact shapes, small values
    python tests/models/qwen4exp/dmtp_parity_test.py --seed 5 --ctx 4096

Exits non-zero when the engine's rows leave the tolerance, or the forward does not run.  Needs a display driver on the
device (the test binary runs CUDA) and, for the reference, torch and safetensors.

What the numbers mean: the engine packs its activations to BF16 for the window gemm and rounds the attention's keys and
values to fp16, so its rows carry errors of about 1e-3 against the float32 reference at every stage.  The reference's case
(random rows of unit variance) drives the real checkpoint's attention to probabilities that move by percents for such an
error, and ten gated residual sublayers amplify that: there the hidden rows leave the tolerance although every stage
compares at the 1e-3 level (the conditioner's delta, which has one product pair, stays at 3e-3).  The same case on the
synthetic weights, where nothing amplifies, passes at 4e-3.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
CKPT = Path("D:/AI Models/Basalt/dmtp/Qwen4-35B-A3B-dmtp")
PACK = Path("D:/AI Models/Basalt/Qwen4-35B-A3B-NVFP4.basalt")
H, HC, LOW, HEADS, KVH, HD, FF, LAYERS, VOCAB = 2048, 4, 256, 16, 2, 256, 512, 5, 248320
MASK, WINDOW, CLIP, EPS, THETA, ROT = 248280, 2048, 1000.0, 1e-6, 1e7, 64
HIDDEN_REL_TOL = 2e-2
MAGIC, VERSION = 0x50544D44, 1
# what DmtpConfig::from_meta reads from meta.dmtp
META_KEYS = {"layers", "block", "mask_token_id", "window", "heads", "kv_heads", "head_dim", "rotary", "ff", "conv_group", "rank",
             "top_k", "hc", "hc_lowrank", "t1_slot", "rope_theta", "eps", "clip_mlp", "causal", "target_layers",
             "full_attention_layers", "scored_rows", "mask_mode", "conditioner", "tensors"}


def die(msg: str):
    raise SystemExit(f"dmtp_parity_test: {msg}")


def run(cmd: list[str], what: str):
    env = dict(os.environ, KMP_DUPLICATE_LIB_OK="TRUE", PYTHONIOENCODING="utf-8")
    p = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if p.returncode != 0:
        sys.stdout.write(p.stdout)
        sys.stderr.write(p.stderr)
        die(f"{what} failed (exit {p.returncode})")
    return p.stdout


def write_safetensors(path: Path, tensors: dict):
    """A BF16 safetensors file of float32 arrays (rounded to nearest even), the layout dmtp_attach.py reads."""
    header, at = {}, 0
    for name, a in tensors.items():
        a = np.ascontiguousarray(a, dtype=np.float32)
        u = a.view(np.uint32)
        bf = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
        n = bf.nbytes
        header[name] = {"dtype": "BF16", "shape": list(a.shape), "data_offsets": [at, at + n]}
        at += n
    head = json.dumps(header, separators=(",", ":")).encode("utf-8")
    head += b" " * (-len(head) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(head)))
        f.write(head)
        for name in header:
            a = np.ascontiguousarray(tensors[name], dtype=np.float32)
            u = a.view(np.uint32)
            f.write(((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16).tobytes())


def synthetic_config(path: Path):
    """config.json of the checkpoint's shape, every setting the engine runs."""
    cfg = {"architectures": ["DFlash2DraftModel"], "hidden_size": H, "num_hidden_layers": LAYERS, "num_attention_heads": HEADS,
           "num_key_value_heads": KVH, "head_dim": HD, "intermediate_size": FF, "vocab_size": VOCAB, "rms_norm_eps": EPS,
           "rope_theta": THETA, "partial_rotary_factor": 0.25, "is_causal": False, "block_size": 8, "hidden_act": "silu",
           "layer_types": ["sliding_attention"] * (LAYERS - 1) + ["full_attention"],
           "dflash_config": {"block_size": 8, "mask_token_id": MASK, "mask_mode": "consecutive", "swa_window_size": WINDOW,
                             "full_attention_layer_ids": [LAYERS - 1], "target_layer_ids": [0, 10, 20, 30, 39],
                             "hc_count": HC, "hc_lowrank": LOW,
                             "feature_type": "fuse_hidden", "target_hidden_source": "post_next_hc_mix", "known_prefix_tokens": 2,
                             "mtp_proposal_token_count": 1, "dflash_proposal_token_count": 6, "total_proposal_token_count": 8,
                             "num_target_layers": 40, "fc_in_features": 5 * H, "hc_method": "gated_residual_simple", "use_attn_output_gate": True, "use_final_hc_mixer": True,
                             "has_final_layernorm": False, "conv_type": "dflash2", "conv_kernel_size": 2, "conv_group_size": 16,
                             "selector_rank": LOW, "selector_top_k": 16, "clip_mlp_output": CLIP, "mtp": True, "mtp_prefix": True,
                             "mtp_t1_residual": True, "mtp_t1_residual_type": "frozen_t1_lowrank_rmsnorm",
                             "mtp_t1_residual_rank": LOW, "mtp_t1_residual_eps": EPS, "mtp_t1_residual_norm_zero_centered_gamma": False,
                             "mtp_t1_input_slot": 1, "scored_query_slots": [1, 2, 3, 4, 5, 6], "zero_centered_gamma":
                             {"block_norms": True, "hidden_norm": True, "hc_norm": True}}}
    path.write_text(json.dumps(cfg), encoding="utf-8")


def build_pack(pack: Path, ckpt: Path, synthetic: bool, seed: int, work: Path) -> dict:
    """The two-section mini pack; returns the meta.dmtp record it holds."""
    sys.path.insert(0, str(ROOT / "tools"))
    sys.path.insert(0, str(ROOT / "tools" / "convert"))
    from model_file import ModelWriter
    import dmtp_attach

    src = work / "model.safetensors"
    if synthetic:
        code = ("import sys, torch; sys.path.insert(0, %r); import dmtp_reference as r, numpy as np; "
                "w = r.synthetic_model(%d); np.savez(sys.argv[1], **{k: v.numpy() for k, v in w.items()})" % (str(ROOT / "tools"), seed))
        npz = work / "synthetic.npz"
        run([sys.executable, "-c", code, str(npz)], "the synthetic weights")
        with np.load(npz) as z:
            tensors = {k: z[k] for k in z.files}
        # the selector's tensors (the head's candidates and the walk) are not read before the head: zeros of their shapes
        tensors["candidate_selector.hidden_projection.weight"] = np.zeros((LOW, H), dtype=np.float32)
        for book in ("predecessor_codebook", "successor_codebook"):
            tensors[f"candidate_selector.{book}"] = np.zeros((VOCAB, LOW), dtype=np.float32)
        write_safetensors(src, tensors)
        cfg_dir = work / "ckpt"
        cfg_dir.mkdir(exist_ok=True)
        synthetic_config(cfg_dir / "config.json")
    else:
        cfg_dir = ckpt
        if not (ckpt / "model.safetensors").is_file() or not (ckpt / "config.json").is_file():
            die(f"{ckpt} lacks model.safetensors or config.json")
        if not src.exists():
            import shutil
            shutil.copyfile(ckpt / "model.safetensors", src)
    record = dmtp_attach.dmtp_record(src, json.loads((cfg_dir / "config.json").read_text(encoding="utf-8")), H, VOCAB, 40)
    meta = {"gguf_kv": {"general.architecture": "qwen4exp", "general.name": "Qwen4-35B-A3B",
                        "qwen4exp.embedding_length": H, "qwen4exp.block_count": 40},
            "dmtp": record}
    w = ModelWriter(str(pack))
    w.add_bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    w.add_file("dmtp", str(src))
    w.close()
    return record


def check_record(record: dict):
    """The record carries what the engine reads; beside a real pack, the same keys its meta.dmtp has."""
    missing = sorted(META_KEYS - set(record))
    if missing:
        die(f"meta.dmtp lacks {missing}")
    if PACK.is_file():
        sys.path.insert(0, str(ROOT / "tools"))
        from model_file import ModelFile
        real = json.loads(ModelFile(str(PACK)).read("meta")).get("dmtp")
        if real is None:
            die(f"{PACK} has no meta.dmtp")
        gone = sorted(META_KEYS - set(real))
        if gone:
            die(f"the real pack's meta.dmtp lacks {gone}")
        drift = {k: (real.get(k), record.get(k)) for k in sorted(META_KEYS - {"tensors"}) if real.get(k) != record.get(k)}
        if drift:
            die(f"the mini pack's meta.dmtp differs from the real pack's: {drift}")


def read_case_bin(path: Path) -> dict:
    """The engine's captured case (--exp dmtp_case): the same arrays, header first."""
    raw = path.read_bytes()
    magic, version, t_ctx, n, block_pos = struct.unpack_from("<iiiiq", raw)
    if magic != MAGIC or version != VERSION:
        die(f"{path} is not a DMTP case (magic {magic:#x}, version {version})")
    at = 24
    tokens = np.frombuffer(raw, dtype=np.int32, count=8, offset=at); at += 32
    emb = np.frombuffer(raw, dtype=np.float32, count=8 * n, offset=at).reshape(8, n); at += 8 * n * 4
    h_mtp = np.frombuffer(raw, dtype=np.float32, count=n, offset=at); at += n * 4
    ctx_pos = np.frombuffer(raw, dtype=np.int64, count=t_ctx, offset=at); at += t_ctx * 8
    taps = np.frombuffer(raw, dtype=np.float32, count=t_ctx * 5 * n, offset=at).reshape(t_ctx, 5 * n); at += t_ctx * 5 * n * 4
    if at != len(raw):
        die(f"{path}: {len(raw) - at} trailing bytes")
    return {"tokens": tokens, "emb": emb, "h_mtp": h_mtp, "taps": taps, "ctx_pos": ctx_pos, "block_pos": np.int64(block_pos)}


def write_case_bin(path: Path, c: dict):
    """The engine's case file: the reference's arrays, header first (dmtp_forward_test.cpp reads it)."""
    tokens, emb, h_mtp, taps, ctx_pos = (c[k] for k in ("tokens", "emb", "h_mtp", "taps", "ctx_pos"))
    with open(path, "wb") as f:
        f.write(struct.pack("<iii i q", MAGIC, VERSION, len(ctx_pos), emb.shape[1], int(c["block_pos"])))
        f.write(np.ascontiguousarray(tokens, dtype=np.int32).tobytes())
        f.write(np.ascontiguousarray(emb, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(h_mtp, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(ctx_pos, dtype=np.int64).tobytes())
        f.write(np.ascontiguousarray(taps, dtype=np.float32).tobytes())


def read_out(path: Path):
    raw = path.read_bytes()
    rows, n = struct.unpack_from("<ii", raw)
    need = 8 + (rows * n + n) * 4
    if rows < 1 or n < 1 or len(raw) != need:
        die(f"{path} is not the test's output ({len(raw)} bytes, rows {rows}, n {n})")
    hidden = np.frombuffer(raw, dtype=np.float32, count=rows * n, offset=8).reshape(rows, n)
    delta = np.frombuffer(raw, dtype=np.float32, count=n, offset=8 + rows * n * 4)
    return hidden, delta


def diff(name: str, got: np.ndarray, ref: np.ndarray) -> float:
    got, ref = np.asarray(got, dtype=np.float64), np.asarray(ref, dtype=np.float64)
    if got.shape != ref.shape:
        die(f"{name}: the engine gives {got.shape}, the reference {ref.shape}")
    if not np.isfinite(got).all():
        die(f"{name}: the engine's values are not finite")
    scale = max(float(np.abs(ref).max()), 1e-30)
    mabs = float(np.abs(got - ref).max())
    mrel = mabs / scale
    rms = float(np.sqrt(np.mean((got - ref) ** 2))) / max(float(np.sqrt(np.mean(ref ** 2))), 1e-30)
    print(f"  {name:8s} {str(ref.shape):12s} max abs {mabs:.4e}  max rel {mrel:.4e}  rms rel {rms:.4e}")
    return mrel


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", type=Path, default=CKPT)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--ctx", type=int, default=3000)
    default_exe = ROOT / "build" / ("qwen4exp_dmtp_forward_test.exe" if os.name == "nt" else "qwen4exp_dmtp_forward_test")
    ap.add_argument("--test-exe", type=Path, default=default_exe)
    ap.add_argument("--work", type=Path, help="where the case, the reference's output and the mini pack go (a temp dir)")
    ap.add_argument("--tol", type=float, default=HIDDEN_REL_TOL)
    ap.add_argument("--engine-case", type=Path, help="a case the engine captured (--exp dmtp_case PATH): reference vs engine on it")
    ap.add_argument("--weights", choices=("bf16", "nvfp4"), default="nvfp4",
                    help="the drafter's weights the engine rounds at load (the engine's default nvfp4)")
    a = ap.parse_args()
    base = Path(os.environ.get("TEMP", str(ROOT))) / "opencode"
    work = a.work or Path(tempfile.mkdtemp(prefix="dmtp_parity_", dir=base if base.is_dir() else None))
    work.mkdir(parents=True, exist_ok=True)
    exe = a.test_exe
    if os.name == "nt" and exe.suffix != ".exe" and not exe.is_file():
        exe = exe.with_suffix(".exe")
    if not exe.is_file():
        die(f"{exe} is not built (BUILD_TESTING=ON builds qwen4exp_dmtp_forward_test)")
    ref = ROOT / "tools" / "dmtp_reference.py"
    if not ref.is_file():
        die(f"{ref} is missing: the reference is the oracle")

    case, ref_out = work / "case.npz", work / "ref.npz"
    if a.engine_case:
        if not a.engine_case.is_file():
            die(f"{a.engine_case} is not there: the engine writes it (--exp dmtp_case=PATH)")
        c = read_case_bin(a.engine_case)
        np.savez(case, **c)
        print(f"engine case {a.engine_case}: ctx {len(c['ctx_pos'])} rows, block_pos {int(c['block_pos'])}, "
              f"tokens {c['tokens'].tolist()}")
    else:
        print(run([sys.executable, str(ref), "--make-case", str(case), "--seed", str(a.seed), "--ctx", str(a.ctx)], "the case").strip())
    weights = ["--synthetic", "--seed", str(a.seed)] if a.synthetic else [str(a.ckpt)]   # the synthetic weights take the seed too
    print(run([sys.executable, str(ref), *weights, "--case", str(case), "--out", str(ref_out)], "the reference forward").strip())
    pack = work / "mini.basalt"
    record = build_pack(pack, a.ckpt, a.synthetic, a.seed, work)
    check_record(record)
    case_bin = work / "case.bin"
    if a.engine_case:
        write_case_bin(case_bin, c)   # the engine's own bytes again (the same arrays, the same order)
    else:
        with np.load(case) as z:
            write_case_bin(case_bin, {k: z[k] for k in z.files})
    with np.load(ref_out) as z:
        want_h, want_d = z["hidden"], z["delta"]

    out = run([str(exe), str(pack), str(case_bin), str(work / "out.bin"), "--weights", a.weights], "the engine's forward")
    print(out.strip())
    hidden, delta = read_out(work / "out.bin")
    print(f"case {'engine ' + str(a.engine_case) if a.engine_case else f'seed {a.seed}, ctx {a.ctx}'}; "
          f"weights {'synthetic' if a.synthetic else a.ckpt}; engine --weights {a.weights}")
    rel_h = diff("hidden", hidden, want_h)
    diff("delta", delta, want_d)
    ok = rel_h < a.tol
    print(f"hidden max rel {rel_h:.4e} < {a.tol:.0e}: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
