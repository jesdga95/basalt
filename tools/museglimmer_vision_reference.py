"""Muse Glimmer 1.5's vision tower, adapter and projection in float32 on the CPU, on Meta's NVFP4 release (every weight
dequantized exactly: MXFP8 codes x 2^(scale - 127), NVFP4 codes x E4M3 x scale_2, BF16 widened), through transformers'
own modules and processors: the reference the engine's encoder is checked against.

    python tools/museglimmer_vision_reference.py --release DIR --out OUT [--image NAME=FILE ...] [--video NAME=FRAMES.npy@FPS ...]

For each image, OUT/NAME.* : pixels.npy (the processor's patch rows [n][1176]), grid.npy (t, h, w), rows.npy (the projected,
normed rows [n / 4][text width] with float32 activations) and rows_mx8.npy (the same with the inputs of the MXFP8 products
rounded to MXFP8 per 32 values, E8M0 scale 2^ceil(log2(amax / 448)), as the engine and ModelOpt's serving recipe run them).
A video is a uint8 array [frames][h][w][3] read at FPS frames a second, every frame kept (no sampling): its groups' rows one
after the other. Needs torch, torchvision >= 0.27 (the processor's LANCZOS), Pillow and transformers >= 5.24.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open

from transformers.models.muse_glimmer import modeling_muse_glimmer as mg
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerConfig
from transformers.models.muse_glimmer.image_processing_muse_glimmer import MuseGlimmerImageProcessor
from transformers.models.muse_glimmer.video_processing_muse_glimmer import MuseGlimmerVideoProcessor
from transformers.video_utils import VideoMetadata

torch.set_grad_enabled(False)
E2M1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float32)
MXFP8 = ("attn.q_proj", "attn.k_proj", "attn.v_proj", "attn.proj", "mlp.fc2")


class Store:
    def __init__(self, root):
        self.root = root
        self.map = json.load(open(os.path.join(root, "model.safetensors.index.json")))["weight_map"]
        self.open = {}

    def get(self, name):
        f = self.map[name]
        if f not in self.open:
            self.open[f] = safe_open(os.path.join(self.root, f), "pt")
        return self.open[f].get_tensor(name)


def dequant(st, base):
    """[rows][K] float32 of the release's linear `base` (no .weight)."""
    w = st.get(base + ".weight")
    if w.dtype == torch.float8_e4m3fn:                       # MXFP8
        s = st.get(base + ".weight_scale_inv").to(torch.int32)
        return w.float() * torch.ldexp(torch.ones(()), (s - 127).float()).repeat_interleave(32, dim=1)
    if w.dtype == torch.uint8:                               # NVFP4
        c = w.to(torch.int64)
        v = torch.empty(w.shape[0], w.shape[1] * 2)
        v[:, 0::2] = E2M1[c & 15]
        v[:, 1::2] = E2M1[c >> 4]
        sc = st.get(base + ".weight_scale").view(torch.float8_e4m3fn).float()
        return v * sc.repeat_interleave(16, dim=1) * st.get(base + ".weight_scale_2").float().reshape(())
    return w.float()


def mx8(x):
    """x [..., K] rounded to MXFP8 per 32 values along K: E8M0 scale 2^ceil(log2(amax / 448)), E4M3 codes to nearest even,
    saturating; returned dequantized."""
    sh = x.shape
    b = x.reshape(-1, sh[-1] // 32, 32)
    amax = b.abs().amax(-1, keepdim=True)
    e = torch.ceil(torch.log2(torch.where(amax > 0, amax / 448.0, torch.ones_like(amax)))).clamp(-127, 127)
    s = torch.ldexp(torch.ones_like(e), e)
    q = (b / s).clamp(-448, 448).to(torch.float8_e4m3fn).float()
    return (q * s).reshape(sh)


class Tower:
    def __init__(self, release):
        cfg = MuseGlimmerConfig.from_pretrained(release)
        vc = cfg.vision_config
        vc._attn_implementation = "sdpa"
        self.cfg = cfg
        st = Store(release)
        if getattr(vc, "use_ij_pos_encoding", False) and not hasattr(type(vc), "use_ij_pos_encoding"):
            # a transformers that does not know the setting reads the position table as Muse Glimmer 1.0 does, with the two swapped
            look = mg.get_vision_interpolation_indices_and_weights
            mg.get_vision_interpolation_indices_and_weights = lambda grid, **kw: look(grid[:, [0, 2, 1]], **kw)
        self.vision = mg.MuseGlimmerVisionModel(vc).float().eval()
        sd = {}
        P = "model.vision_tower."
        for k in self.vision.state_dict():
            if k.endswith(".weight") and (".attn." in k or ".mlp." in k):
                sd[k] = dequant(st, P + k[:-len(".weight")])
            else:
                sd[k] = st.get(P + k).float()
        self.vision.load_state_dict(sd, strict=True)
        self.adapter = mg.MuseGlimmerVisionAdapter(cfg).float().eval()
        self.adapter.load_state_dict({"fc1.weight": dequant(st, "model.vision_adapter.fc1"),
                                      "fc2.weight": dequant(st, "model.vision_adapter.fc2")}, strict=True)
        self.proj = dequant(st, "model.vision_projection")
        self.eps = cfg.text_config.rms_norm_eps
        self.mx8_on = False
        for layer in self.vision.layers:
            for n in MXFP8:
                mod = layer.get_submodule(n)
                mod.forward = (lambda x, mod=mod: torch.nn.functional.linear(mx8(x) if self.mx8_on else x, mod.weight, mod.bias))

    def rows(self, pixels, grid, mx8_on):
        self.mx8_on = mx8_on
        h = self.vision(pixel_values=pixels, grid_thw=grid).last_hidden_state
        y = self.adapter(h) @ self.proj.T
        return y * torch.pow(y.pow(2).mean(-1, keepdim=True) + self.eps, -0.5)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--release", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--image", action="append", default=[])
    ap.add_argument("--video", action="append", default=[])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    tower = Tower(a.release)
    print(f"tower loaded {time.time() - t0:.0f} s", flush=True)
    ip = MuseGlimmerImageProcessor.from_pretrained(a.release)
    vp = MuseGlimmerVideoProcessor.from_pretrained(a.release)
    jobs = []
    for spec in a.image:
        name, path = spec.split("=", 1)
        f = ip(images=[Image.open(path)], return_tensors="pt")
        jobs.append((name, f["pixel_values"], f["image_grid_thw"]))
    for spec in a.video:
        name, rest = spec.split("=", 1)
        path, fps = rest.rsplit("@", 1)
        frames = np.load(path)
        meta = VideoMetadata(total_num_frames=len(frames), fps=float(fps), width=frames.shape[2], height=frames.shape[1])
        f = vp(videos=[torch.from_numpy(frames).permute(0, 3, 1, 2)], video_metadata=[meta], do_sample_frames=False,
               return_tensors="pt")
        jobs.append((name, f["pixel_values_videos"], f["video_grid_thw"]))
    for name, px, grid in jobs:
        t = time.time()
        base = os.path.join(a.out, name)
        np.save(base + ".pixels.npy", px.float().numpy())
        np.save(base + ".grid.npy", grid.numpy()[0].astype(np.int32))
        r = tower.rows(px.float(), grid, False)
        np.save(base + ".rows.npy", r.numpy())
        r8 = tower.rows(px.float(), grid, True)
        np.save(base + ".rows_mx8.npy", r8.numpy())
        cos = torch.nn.functional.cosine_similarity(r, r8, dim=-1)
        rel = (r - r8).norm() / r.norm()
        print(f"{name}: grid {grid.tolist()[0]}, {r.shape[0]} rows, fp32 vs mx8 cos min {cos.min():.5f} mean "
              f"{cos.mean():.6f}, rel {rel:.5f}, {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
