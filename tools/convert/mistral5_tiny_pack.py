"""Generate a tiny synthetic Mistral 5 .basalt pack for GPU session tests.

Reuses the release builder and converter test fixtures from test_checkpoint_mistral5.py, with the smallest geometry the
engine accepts (2048-wide rows, the narrowest width the MTP draft screen runs): 6 blocks in the release's pattern
(M*EME-: DeltaProduct, sparse attention, MoE, MLP), an MTP block and a two-layer Pixtral vision tower. The weights are random, so the pack checks structure and bitwise mechanics, not quality.

    python3 tools/convert/mistral5_tiny_pack.py [out.basalt]   # default in the system temp directory
"""
from __future__ import annotations

import base64
import pathlib
import subprocess
import sys
import tempfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import test_checkpoint_mistral5 as T  # noqa: E402

N_MERGED = 8   # 1000 specials + 256 byte tokens + 8 merges = 1264 tokens, a multiple of 16 for the output head


def params() -> dict:
    """The release's params.json at the smallest geometry the engine runs (2048-wide rows for the draft screen)."""
    return {
        "dim": 2048, "n_layers": 6, "head_dim": 256, "hidden_dim": 256, "n_heads": 2, "n_kv_heads": 1, "rope_theta": 10000.0,
        "norm_eps": 1e-05, "vocab_size": 1000 + T.N_BYTE_TOKENS + N_MERGED, "tied_embeddings": False,
        "max_position_embeddings": 4096, "nope": "nope", "layer_naming_convention": "megatron", "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0, "hybrid_layer_pattern": "M*EME-",
        "dsa": {"topk": 128, "n_heads": 4, "head_dim": 128, "norm_eps": 1e-06,
                "sharing": "off,off,off,off,off,off"},
        "moe": {"num_experts": 4, "num_experts_per_tok": 2, "routed_scale": 3.16, "expert_hidden_dim": 256,
                "num_shared_experts": 1, "expert_latent_dim": 256, "expert_latent_rms_norm": True, "shortcut_moe_pos1": True,
                "renorm_strategy": "NORMALIZED_SIGMOID", "router_bias_space": "score"},
        "gdp": {"n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4,
                "output_gate": "mamba2", "decay": {"activation": "softplus", "lower_bound": None}, "num_householder": 3},
        "residual": {"wide_residual": {"num_residuals": 3, "retention": {"init": 0.999, "max_forget": 0.1}}},
        "mtp": {"n_layers": 1, "depth": 3},
        "vision_encoder": {"image_token_id": 10, "image_break_token_id": 12, "image_end_token_id": 13,
                           "intermediate_size": 256, "num_hidden_layers": 2, "num_attention_heads": 2,
                           "spatial_merge_size": 2, "hidden_size": 256, "num_channels": 3, "image_size": 56,
                           "max_image_size": 56, "patch_size": 14, "rope_theta": 10000.0},
    }


def tekken() -> dict:
    vocab = [{"rank": i, "token_bytes": base64.b64encode(bytes([i])).decode(), "token_str": chr(i)}
             for i in range(T.N_BYTE_TOKENS)]
    pairs = [b"ab", b"bc", b"abc", b"cd", b"th", b"the", b"de", b"ef"][:N_MERGED]
    for i, pair in enumerate(pairs):
        vocab.append({"rank": T.N_BYTE_TOKENS + i, "token_bytes": base64.b64encode(pair).decode(),
                      "token_str": pair.decode()})
    names = {0: "<unk>", 1: "<s>", 2: "</s>", 3: "<pad>"}
    specials = [{"rank": i, "token_str": names.get(i, f"<SPECIAL_{i}>"), "is_control": True} for i in range(1000)]
    return {"config": {"pattern": "\\p{L}+|\\p{N}+|\\s+|[^\\s\\p{L}\\p{N}]+",
                       "num_vocab_tokens": 1000 + len(vocab), "default_vocab_size": 1000 + len(vocab),
                       "default_num_special_tokens": 1000, "version": "v15"},
            "vocab": vocab, "special_tokens": specials,
            "image": {"image_patch_size": 14, "max_image_size": 56, "spatial_merge_size": 2}}


def build(out: pathlib.Path) -> pathlib.Path:
    out = pathlib.Path(out)
    with tempfile.TemporaryDirectory() as td:
        root = pathlib.Path(td) / "ckpt"
        saved_params, saved_tekken = T.params, T.tekken
        T.params, T.tekken = params, tekken
        try:
            T.make_release(root, np.random.default_rng(5))
        finally:
            T.params, T.tekken = saved_params, saved_tekken
        r = subprocess.run([sys.executable, str(HERE / "convert.py"), "--checkpoint", str(root), "--out", str(out),
                            "--workers", "2", "--force"], capture_output=True, text=True, check=False, timeout=300)
        if r.returncode != 0:
            raise SystemExit(f"convert failed ({r.returncode}):\nstdout:\n{r.stdout}\nstderr:\n{r.stderr}")
    return out


def main(argv: list[str]) -> None:
    out = build(pathlib.Path(argv[1]) if len(argv) > 1 else pathlib.Path(tempfile.gettempdir()) / "mistral5_tiny.basalt")
    print(f"tiny Mistral 5 pack -> {out}  ({out.stat().st_size} bytes), 6 blocks M*EME-, MTP, vision, dim 2048")


if __name__ == "__main__":
    main(sys.argv)
