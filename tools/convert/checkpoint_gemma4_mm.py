"""Gemma 4 vision (gemma4v) and audio (gemma4a) tower conversion for tools/convert/checkpoint_gemma4.py."""
from __future__ import annotations

import json
import math
import pathlib
import sys

import numpy as np

import checkpoint as C
import model_sections as S

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))
from gguf_writer import GGUFWriter  # noqa: E402

TYPE_ID = {"F32": 0, "BF16": 30}


# ------------------------------------------------------------------ the vision tower
VISION = "model.vision_tower."
# checkpoint tensor after `model.vision_tower.encoder.layers.N.` -> (GGUF name after `v.blk.N.`, form)
VISION_BLOCK = {
    "input_layernorm.weight": ("ln1.weight", "F32"),
    "post_attention_layernorm.weight": ("attn_post_norm.weight", "F32"),
    "pre_feedforward_layernorm.weight": ("ln2.weight", "F32"),
    "post_feedforward_layernorm.weight": ("ffn_post_norm.weight", "F32"),
    "self_attn.q_norm.weight": ("attn_q_norm.weight", "F32"),
    "self_attn.k_norm.weight": ("attn_k_norm.weight", "F32"),
    "self_attn.q_proj.linear.weight": ("attn_q.weight", "BF16"),
    "self_attn.k_proj.linear.weight": ("attn_k.weight", "BF16"),
    "self_attn.v_proj.linear.weight": ("attn_v.weight", "BF16"),
    "self_attn.o_proj.linear.weight": ("attn_out.weight", "BF16"),
    "mlp.gate_proj.linear.weight": ("ffn_gate.weight", "BF16"),
    "mlp.up_proj.linear.weight": ("ffn_up.weight", "BF16"),
    "mlp.down_proj.linear.weight": ("ffn_down.weight", "BF16"),
}
CLAMP_BOUNDS = ("input_min", "input_max", "output_min", "output_max")
VISION_CLAMP_LINEARS = (
    ("self_attn.q_proj", "attn_q"),
    ("self_attn.k_proj", "attn_k"),
    ("self_attn.v_proj", "attn_v"),
    ("self_attn.o_proj", "attn_out"),
    ("mlp.gate_proj", "ffn_gate"),
    ("mlp.up_proj", "ffn_up"),
    ("mlp.down_proj", "ffn_down"),
)
VISION_GLOBAL = {
    VISION + "patch_embedder.position_embedding_table": ("v.position_embd.weight", "F32"),   # [2][size][hidden]: columns, then rows
    "model.embed_vision.embedding_projection.weight": ("mm.input_projection.weight", "BF16"),
}
VISION_STD = {
    VISION + "std_bias": ("v.std_bias", "F32"),
    VISION + "std_scale": ("v.std_scale", "F32"),
}


def has_vision(ck: C.Checkpoint) -> bool:
    return bool(ck.config.get("vision_config")) and VISION + "patch_embedder.input_proj.weight" in ck.t


# vision towers the engine runs: (hidden size, heads, head width)
ENGINE_TOWERS = frozenset({(1152, 16, 72), (768, 12, 64)})


def runs_vision(ck: C.Checkpoint) -> bool:
    """The checkpoint has a vision tower the engine's encoder runs; any other is left out of the pack."""
    vc = ck.config.get("vision_config") or {}
    return has_vision(ck) and (vc.get("hidden_size"), vc.get("num_attention_heads"), vc.get("head_dim")) in ENGINE_TOWERS


def _clamp_scalar(ck: C.Checkpoint, key: str) -> float:
    if key not in ck.t:
        raise S.ConvertError(f"use_clipped_linears is True, but the checkpoint has no {key}")
    vals = ck.values(key)
    if vals.size != 1:
        raise S.ConvertError(f"{key} has shape {list(vals.shape)}, expected scalar")
    v = float(vals.reshape(-1)[0])
    if not math.isfinite(v):
        raise S.ConvertError(f"{key} is non-finite ({v})")
    return v


def _vision_layer_clamps(ck: C.Checkpoint, layer: int) -> list[tuple[str, float]]:
    """Reads and validates one vision layer's 7 clipped linears x 4 clamp scalars."""
    base = f"{VISION}encoder.layers.{layer}."
    in_bounds: dict[str, tuple[float, float]] = {}
    out: list[tuple[str, float]] = []
    for hf_name, gguf_name in VISION_CLAMP_LINEARS:
        vals = {b: _clamp_scalar(ck, f"{base}{hf_name}.{b}") for b in CLAMP_BOUNDS}
        if vals["input_min"] > vals["input_max"] or vals["output_min"] > vals["output_max"]:
            raise S.ConvertError(f"vision layer {layer} {hf_name}: inverted clamp bounds {vals}")
        in_bounds[hf_name] = (vals["input_min"], vals["input_max"])
        for b in CLAMP_BOUNDS:
            out.append((f"v.blk.{layer}.{gguf_name}.{b}", vals[b]))
    q_in, k_in, v_in = in_bounds["self_attn.q_proj"], in_bounds["self_attn.k_proj"], in_bounds["self_attn.v_proj"]
    if not (q_in == k_in == v_in):
        raise S.ConvertError(f"vision layer {layer}: q/k/v input clamp bounds differ ({q_in}, {k_in}, {v_in})")
    g_in, u_in = in_bounds["mlp.gate_proj"], in_bounds["mlp.up_proj"]
    if g_in != u_in:
        raise S.ConvertError(f"vision layer {layer}: gate/up input clamp bounds differ ({g_in}, {u_in})")
    return out


def _vision_source_note(vc: dict) -> str:
    parts = ["the checkpoint's BF16 vision tower"]
    if vc.get("use_clipped_linears", False):
        parts.append("with F32 clipped-linear input/output clamp bounds")
    if not vc.get("standardize", True):
        parts.append("with identity v.std_bias/v.std_scale")
    return ", ".join(parts)


def mmproj(ck: C.Checkpoint, out: pathlib.Path, name: str) -> None:
    """The vision tower as the clip GGUF the engine's encoder reads (llama.cpp's gemma4v layout)."""
    vc = ck.config["vision_config"]
    pp = json.loads((ck.dir / "processor_config.json").read_text(encoding="utf-8")).get("image_processor", {})
    for k, want in (("model_type", "gemma4_vision"), ("hidden_activation", "gelu_pytorch_tanh"), ("attention_bias", False)):
        if vc.get(k) != want:
            raise S.ConvertError(f"config.json: vision_config.{k} = {vc.get(k)!r}; the engine runs {want!r}")
    clipped = vc.get("use_clipped_linears", False)
    standardize = vc.get("standardize", True)
    if not isinstance(clipped, bool) or not isinstance(standardize, bool):
        raise S.ConvertError("config.json: vision_config.use_clipped_linears and standardize must be bool")
    h, patch, pool = int(vc["hidden_size"]), int(vc["patch_size"]), int(vc["pooling_kernel_size"])
    n_layers = int(vc["num_hidden_layers"])
    if int(pp.get("patch_size", patch)) != patch or int(pp.get("pooling_kernel_size", pool)) != pool or pp.get("do_normalize"):
        raise S.ConvertError("processor_config.json: an image processor other than the tower's (patch, pooling, no normalisation)")
    if int(vc["num_attention_heads"]) * int(vc["head_dim"]) != h or vc.get("rope_parameters", {}).get("rope_type") != "default":
        raise S.ConvertError("config.json: a vision tower whose heads do not tile its width, or a rope other than the default")
    w = GGUFWriter()
    for k, v, t in (("general.architecture", "clip", "string"), ("general.type", "mmproj", "string"),
                    ("general.name", name + " (mmproj)", "string"), ("clip.has_vision_encoder", True, "bool"),
                    ("clip.vision.projector_type", "gemma4v", "string"),
                    ("clip.vision.projection_dim", int(ck.text["hidden_size"]), "u32"),
                    ("clip.vision.image_size", 224, "u32"),   # unused, as llama.cpp's converter writes it
                    ("clip.vision.patch_size", patch, "u32"),
                    ("clip.vision.embedding_length", h, "u32"),
                    ("clip.vision.feed_forward_length", int(vc["intermediate_size"]), "u32"),
                    ("clip.vision.block_count", n_layers, "u32"),
                    ("clip.vision.attention.head_count", int(vc["num_attention_heads"]), "u32"),
                    ("clip.vision.attention.layer_norm_epsilon", C.f32(vc["rms_norm_eps"]), "f32"),
                    ("clip.vision.projector.scale_factor", pool, "u32"),
                    ("clip.vision.rope.freq_base", C.f32(vc["rope_parameters"]["rope_theta"]), "f32")):
        w.add(k, v, t)
    w.add("clip.vision.image_mean", [float(x) for x in pp.get("image_mean", [0.0] * 3)], "array:f32")
    w.add("clip.vision.image_std", [float(x) for x in pp.get("image_std", [1.0] * 3)], "array:f32")

    def put(gname, x, ty):
        if ty == "BF16":
            u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32) >> 16
            w.add_raw(gname, list(reversed(x.shape)), "BF16", u.astype("<u2").tobytes())
        else:
            a = np.ascontiguousarray(x, dtype="<f4")
            w.add_raw(gname, list(reversed(a.shape)), "F32", a.tobytes())

    used = {VISION + "patch_embedder.input_proj.weight", *VISION_GLOBAL}
    if standardize:
        used |= set(VISION_STD)
    used |= {f"{VISION}encoder.layers.{l}.{k}" for l in range(n_layers) for k in VISION_BLOCK}
    if clipped:
        used |= {f"{VISION}encoder.layers.{l}.{hf}.{b}" for l in range(n_layers)
                 for hf, _ in VISION_CLAMP_LINEARS for b in CLAMP_BOUNDS}
    left = [k for k in ck.t if k.startswith((VISION, "model.embed_vision.")) and k not in used]
    if left:
        raise S.ConvertError("vision tensors with no pack counterpart: " + ", ".join(left[:8]))
    pw = ck.values(VISION + "patch_embedder.input_proj.weight")   # [out, (row, column, channel)]
    if pw.shape != (h, 3 * patch * patch):
        raise S.ConvertError(f"the patch embedding has shape {list(pw.shape)}")
    put("v.patch_embd.weight", pw.reshape(h, patch, patch, 3).transpose(0, 3, 1, 2), "F32")
    for k, (g, ty) in VISION_GLOBAL.items():
        put(g, ck.values(k), ty)
    if standardize:
        for k, (g, ty) in VISION_STD.items():
            if k not in ck.t:
                raise S.ConvertError(f"vision_config.standardize is True, but the checkpoint has no {k}")
            put(g, ck.values(k), ty)
    else:
        put("v.std_bias", np.zeros((h,), dtype=np.float32), "F32")
        put("v.std_scale", np.ones((h,), dtype=np.float32), "F32")
    for l in range(n_layers):
        for k, (g, ty) in VISION_BLOCK.items():
            put(f"v.blk.{l}.{g}", ck.values(f"{VISION}encoder.layers.{l}.{k}"), ty)
        if clipped:
            for gname, val in _vision_layer_clamps(ck, l):
                put(gname, np.array([val], dtype=np.float32), "F32")
    w.write(out)


# ------------------------------------------------------------------ the audio tower
AUDIO = "model.audio_tower."
AUDIO_GLOBAL = {
    AUDIO + "subsample_conv_projection.layer0.conv.weight": ("a.conv1d.0.weight", "F32"),
    AUDIO + "subsample_conv_projection.layer0.norm.weight": ("a.conv1d.0.norm.weight", "F32"),
    AUDIO + "subsample_conv_projection.layer1.conv.weight": ("a.conv1d.1.weight", "F32"),
    AUDIO + "subsample_conv_projection.layer1.norm.weight": ("a.conv1d.1.norm.weight", "F32"),
    AUDIO + "subsample_conv_projection.input_proj_linear.weight": ("a.input_projection.weight", "BF16"),
    AUDIO + "output_proj.weight": ("a.pre_encode.out.weight", "BF16"),
    AUDIO + "output_proj.bias": ("a.pre_encode.out.bias", "F32"),
    "model.embed_audio.embedding_projection.weight": ("mm.a.input_projection.weight", "BF16"),
}
# checkpoint tensor after `model.audio_tower.layers.N.` -> (GGUF name after `a.blk.N.`, form)
# Note: llama.cpp swaps lconv1d.pre_layer_norm -> conv_norm.weight and lconv1d.conv_norm -> norm_conv.weight.
AUDIO_BLOCK = {
    "feed_forward1.pre_layer_norm.weight": ("ffn_norm.weight", "F32"),
    "feed_forward1.ffw_layer_1.linear.weight": ("ffn_up.weight", "BF16"),
    "feed_forward1.ffw_layer_2.linear.weight": ("ffn_down.weight", "BF16"),
    "feed_forward1.post_layer_norm.weight": ("ffn_post_norm.weight", "F32"),
    "norm_pre_attn.weight": ("attn_pre_norm.weight", "F32"),
    "self_attn.q_proj.linear.weight": ("attn_q.weight", "BF16"),
    "self_attn.k_proj.linear.weight": ("attn_k.weight", "BF16"),
    "self_attn.v_proj.linear.weight": ("attn_v.weight", "BF16"),
    "self_attn.post.linear.weight": ("attn_out.weight", "BF16"),
    "self_attn.relative_k_proj.weight": ("attn_k_rel.weight", "BF16"),
    "self_attn.per_dim_scale": ("per_dim_scale.weight", "F32"),
    "norm_post_attn.weight": ("attn_post_norm.weight", "F32"),
    "lconv1d.pre_layer_norm.weight": ("conv_norm.weight", "F32"),
    "lconv1d.linear_start.linear.weight": ("conv_pw1.weight", "BF16"),
    "lconv1d.depthwise_conv1d.weight": ("conv_dw.weight", "F32"),
    "lconv1d.conv_norm.weight": ("norm_conv.weight", "F32"),
    "lconv1d.linear_end.linear.weight": ("conv_pw2.weight", "BF16"),
    "feed_forward2.pre_layer_norm.weight": ("ffn_norm_1.weight", "F32"),
    "feed_forward2.ffw_layer_1.linear.weight": ("ffn_up_1.weight", "BF16"),
    "feed_forward2.ffw_layer_2.linear.weight": ("ffn_down_1.weight", "BF16"),
    "feed_forward2.post_layer_norm.weight": ("ffn_post_norm_1.weight", "F32"),
    "norm_out.weight": ("ln2.weight", "F32"),
}
AUDIO_CLAMP_LINEARS = (
    ("feed_forward1.ffw_layer_1", "ffn_up"),
    ("feed_forward1.ffw_layer_2", "ffn_down"),
    ("self_attn.q_proj", "attn_q"),
    ("self_attn.k_proj", "attn_k"),
    ("self_attn.v_proj", "attn_v"),
    ("self_attn.post", "attn_out"),
    ("lconv1d.linear_start", "conv_pw1"),
    ("lconv1d.linear_end", "conv_pw2"),
    ("feed_forward2.ffw_layer_1", "ffn_up_1"),
    ("feed_forward2.ffw_layer_2", "ffn_down_1"),
)
# audio towers the engine runs: (hidden size, heads, layers, output_proj_dims)
ENGINE_AUDIO_TOWERS = frozenset({(1024, 8, 12, 1536)})


def has_audio(ck: C.Checkpoint) -> bool:
    return bool(ck.config.get("audio_config")) and AUDIO + "subsample_conv_projection.layer0.conv.weight" in ck.t


def runs_audio(ck: C.Checkpoint) -> bool:
    """The checkpoint has an audio tower the engine's encoder runs; any other is left out of the pack."""
    ac = ck.config.get("audio_config") or {}
    key = (ac.get("hidden_size"), ac.get("num_attention_heads"), ac.get("num_hidden_layers"), ac.get("output_proj_dims"))
    return has_audio(ck) and key in ENGINE_AUDIO_TOWERS


def _softplus_f32(x: np.ndarray) -> np.ndarray:
    xd = np.asarray(x, dtype=np.float64)
    return (np.log1p(np.exp(-np.abs(xd))) + np.maximum(xd, 0.0)).astype(np.float32)


def _audio_layer_clamps(ck: C.Checkpoint, layer: int) -> list[tuple[str, float]]:
    """Reads and validates one conformer layer's 10 clipped linears x 4 clamp scalars."""
    base = f"{AUDIO}layers.{layer}."
    in_bounds: dict[str, tuple[float, float]] = {}
    out: list[tuple[str, float]] = []
    for hf_name, gguf_name in AUDIO_CLAMP_LINEARS:
        vals = {b: _clamp_scalar(ck, f"{base}{hf_name}.{b}") for b in CLAMP_BOUNDS}
        if vals["input_min"] > vals["input_max"] or vals["output_min"] > vals["output_max"]:
            raise S.ConvertError(f"audio layer {layer} {hf_name}: inverted clamp bounds {vals}")
        in_bounds[hf_name] = (vals["input_min"], vals["input_max"])
        for b in CLAMP_BOUNDS:
            out.append((f"a.blk.{layer}.{gguf_name}.{b}", vals[b]))
    q_in, k_in, v_in = in_bounds["self_attn.q_proj"], in_bounds["self_attn.k_proj"], in_bounds["self_attn.v_proj"]
    if not (q_in == k_in == v_in):
        raise S.ConvertError(f"audio layer {layer}: q/k/v input clamp bounds differ ({q_in}, {k_in}, {v_in})")
    return out


def _audio_source_note(ac: dict) -> str:
    parts = ["the checkpoint's BF16 audio conformer tower"]
    if ac.get("use_clipped_linears", False):
        parts.append("with F32 clipped-linear input/output clamp bounds")
    return ", ".join(parts)


def audio_mmproj(ck: C.Checkpoint, out: pathlib.Path, name: str) -> None:
    """The audio conformer tower as a clip GGUF (llama.cpp's gemma4a layout)."""
    ac = ck.config["audio_config"]
    pfile = ck.dir / "processor_config.json"
    pcfg = json.loads(pfile.read_text(encoding="utf-8")) if pfile.is_file() else {}
    fe = pcfg.get("feature_extractor", {})
    for k, want in (("model_type", "gemma4_audio"), ("hidden_act", "silu")):
        if ac.get(k) != want:
            raise S.ConvertError(f"config.json: audio_config.{k} = {ac.get(k)!r}; the engine runs {want!r}")
    clipped = ac.get("use_clipped_linears", False)
    if not isinstance(clipped, bool):
        raise S.ConvertError("config.json: audio_config.use_clipped_linears must be bool")
    channels = [int(c) for c in ac.get("subsampling_conv_channels", [])]
    if len(channels) != 2:
        raise S.ConvertError(f"config.json: audio_config.subsampling_conv_channels = {channels!r}; expected 2 layers")
    h, n_heads, n_layers = int(ac["hidden_size"]), int(ac["num_attention_heads"]), int(ac["num_hidden_layers"])
    out_dims = int(ac["output_proj_dims"])
    if h % n_heads != 0:
        raise S.ConvertError(f"config.json: audio hidden_size {h} is not divisible by num_attention_heads {n_heads}")
    n_mel = int(fe.get("feature_size", ac.get("input_feat_size", 128)))

    used = set(AUDIO_GLOBAL)
    used |= {f"{AUDIO}layers.{l}.{k}" for l in range(n_layers) for k in AUDIO_BLOCK}
    if clipped:
        used |= {f"{AUDIO}layers.{l}.{hf}.{b}" for l in range(n_layers)
                 for hf, _ in AUDIO_CLAMP_LINEARS for b in CLAMP_BOUNDS}
    left = [k for k in ck.t if k.startswith((AUDIO, "model.embed_audio.")) and k not in used]
    if left:
        raise S.ConvertError("audio tensors with no pack counterpart: " + ", ".join(left[:8]))
    for k in AUDIO_GLOBAL:
        if k not in ck.t:
            raise S.ConvertError(f"the checkpoint has no {k}")
    ff_dim = int(ck.t[f"{AUDIO}layers.0.feed_forward1.ffw_layer_1.linear.weight"][3][0]) if f"{AUDIO}layers.0.feed_forward1.ffw_layer_1.linear.weight" in ck.t else 4 * h

    w = GGUFWriter()
    for k, v, t in (("general.architecture", "clip", "string"), ("general.type", "mmproj", "string"),
                    ("general.name", name + " (audio mmproj)", "string"), ("clip.has_audio_encoder", True, "bool"),
                    ("clip.audio.projector_type", "gemma4a", "string"),
                    ("clip.audio.projection_dim", int(ck.text["hidden_size"]), "u32"),
                    ("clip.audio.embedding_length", h, "u32"),
                    ("clip.audio.feed_forward_length", ff_dim, "u32"),
                    ("clip.audio.block_count", n_layers, "u32"),
                    ("clip.audio.attention.head_count", n_heads, "u32"),
                    ("clip.audio.attention.layer_norm_epsilon", C.f32(ac["rms_norm_eps"]), "f32"),
                    ("clip.audio.num_mel_bins", n_mel, "u32"),
                    ("clip.audio.chunk_size", int(ac["attention_chunk_size"]), "u32"),
                    ("clip.audio.conv_kernel_size", int(ac["conv_kernel_size"]), "u32"),
                    ("clip.audio.subsampling_factor", 1 << len(channels), "u32"),
                    ("clip.audio.output_proj_dims", out_dims, "u32"),
                    ("clip.audio.attention.context_left", int(ac["attention_context_left"]), "u32"),
                    ("clip.audio.attention.context_right", int(ac["attention_context_right"]), "u32"),
                    ("clip.audio.attention.logit_cap", C.f32(ac["attention_logit_cap"]), "f32"),
                    ("clip.audio.residual_weight", C.f32(ac["residual_weight"]), "f32"),
                    ("clip.audio.sample_rate", int(fe.get("sampling_rate", 16000)), "u32"),
                    ("clip.audio.frame_length", int(fe.get("frame_length", 320)), "u32"),
                    ("clip.audio.hop_length", int(fe.get("hop_length", 160)), "u32"),
                    ("clip.audio.fft_length", int(fe.get("fft_length", 512)), "u32"),
                    ("clip.audio.mel_floor", C.f32(fe.get("mel_floor", 1e-3)), "f32"),
                    ("clip.audio.min_frequency", C.f32(fe.get("min_frequency", 0.0)), "f32"),
                    ("clip.audio.max_frequency", C.f32(fe.get("max_frequency", 8000.0)), "f32"),
                    ("clip.audio.max_seq_length", int(pcfg.get("audio_seq_length", 750)), "u32"),
                    ("clip.audio.ms_per_token", int(pcfg.get("audio_ms_per_token", 40)), "u32")):
        w.add(k, v, t)
    w.add("clip.audio.subsampling_conv_channels", channels, "array:u32")

    def put(gname, x, ty):
        if ty == "BF16":
            u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32) >> 16
            w.add_raw(gname, list(reversed(x.shape)), "BF16", u.astype("<u2").tobytes())
        else:
            a = np.ascontiguousarray(x, dtype="<f4")
            w.add_raw(gname, list(reversed(a.shape)), "F32", a.tobytes())

    for k, (g, ty) in AUDIO_GLOBAL.items():
        put(g, ck.values(k), ty)
    for l in range(n_layers):
        for k, (g, ty) in AUDIO_BLOCK.items():
            src_key = f"{AUDIO}layers.{l}.{k}"
            if src_key not in ck.t:
                raise S.ConvertError(f"the checkpoint has no {src_key}")
            val = ck.values(src_key)
            if k == "self_attn.per_dim_scale":
                val = _softplus_f32(val)
            elif k == "lconv1d.depthwise_conv1d.weight":
                if val.ndim != 3 or val.shape[1] != 1:
                    raise S.ConvertError(f"{src_key} has shape {list(val.shape)}, expected [C, 1, K]")
                val = val.reshape(val.shape[0], val.shape[2])
            put(f"a.blk.{l}.{g}", val, ty)
        if clipped:
            for gname, cval in _audio_layer_clamps(ck, l):
                put(gname, np.array([cval], dtype=np.float32), "F32")
    w.write(out)
