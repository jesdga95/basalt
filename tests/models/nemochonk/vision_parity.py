"""Compare preprocessing to mistral-common and the packed Pixtral encoder to the source BF16 tensors.

python tests/models/nemochonk/vision_parity.py NATIVE_EXE CHECKPOINT PACK
Requires torch, safetensors, Pillow, numpy, opencv-python-headless and mistral-common >= 2.0.0rc1.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from mistral_common.tokens.tokenizers.image import transform_image
from PIL import Image


def patches(exe, directory):
    rng = np.random.default_rng(42)
    for w, h in [(1, 1), (57, 42), (512, 31), (1545, 518), (1792, 2345), (2048, 1), (187, 149)]:
        image = Image.fromarray(rng.integers(0, 256, (h, w, 4), dtype=np.uint8))
        path = directory / "input.png"
        image.save(path)
        out = directory / "patches.bin"
        subprocess.run([exe, path, out], check=True)
        ratio = max(1., w / 1540, h / 1540)
        gw = max(1, (round(w / ratio) + 27) // 28)
        gh = max(1, (round(h / ratio) + 27) // 28)
        pixels = transform_image(image, (gw * 28, gh * 28))
        pp = pixels.reshape(3, gh * 2, 14, gw * 2, 14).transpose(1, 3, 0, 2, 4).reshape(-1, 588).copy()
        bits = pp.view(np.uint32)
        expected = (((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) << 16).view(np.float32)
        got = (np.fromfile(out, np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(-1, 588)
        error = np.abs(got - expected).max()
        fraction = np.mean(got != expected)
        print(f"resize {w}x{h}: max abs {error:.6g}, differing BF16 fraction {fraction:.6g}")
        if error > 0.016 or fraction > 0.001:
            raise AssertionError("Pixtral pixel mismatch")
    return path, pp, gw, gh


def reference(pp, gw, gh, src):
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open

    names = json.loads((src / "consolidated.safetensors.index.json").read_bytes())["weight_map"]
    shards = {v for k, v in names.items() if k.startswith(("vision_", "pre_mm", "patch_merger"))}
    files = {v: safe_open(src / v, framework="pt", device="cpu") for v in shards}

    def weight(name):
        key = name + ".weight"
        return files[names[key]].get_tensor(key).cuda()

    def norm(x, name):
        inv = torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-5)
        return (x.float() * inv * weight(name).float()).bfloat16()

    def linear(x, name):
        return F.linear(x, weight(name))

    xx = torch.from_numpy(pp).cuda().bfloat16()
    x = norm(F.linear(xx, weight("vision_encoder.patch_conv").flatten(1)), "vision_encoder.ln_pre")
    n = x.shape[0]
    freq = 1. / (10000. ** (torch.arange(0, 128, 2, device="cuda").float() / 128))
    ys = torch.arange(gh * 2, device="cuda").repeat_interleave(gw * 2)
    xs = torch.arange(gw * 2, device="cuda").repeat(gh * 2)
    theta = torch.cat([torch.outer(ys, freq[::2]), torch.outer(xs, freq[1::2])], -1)
    phases = torch.polar(torch.ones_like(theta), theta)[:, None, :]

    def rotate(a):
        t = torch.view_as_complex(a.float().reshape(n, 16, 64, 2))
        return torch.view_as_real(t * phases).reshape(n, 16, 128).bfloat16().transpose(0, 1)

    for layer in range(30):
        b = f"vision_encoder.transformer.layers.{layer}."
        h = norm(x, b + "attention_norm")
        q, k = (rotate(linear(h, b + "attention.w" + s)) for s in ("q", "k"))
        v = linear(h, b + "attention.wv").view(n, 16, 128).transpose(0, 1)
        scores = torch.bmm(q.float(), k.float().transpose(1, 2)) / (128 ** .5)
        a = torch.bmm(torch.softmax(scores, dim=-1).bfloat16(), v)
        x = x + linear(a.transpose(0, 1).reshape(n, -1), b + "attention.wo")
        h = norm(x, b + "ffn_norm")
        b += "feed_forward."
        x = x + linear((F.silu(linear(h, b + "w1").float()) * linear(h, b + "w3")).bfloat16(), b + "w2")
    x = norm(x, "pre_mm_projector_norm").reshape(gh * 2, gw * 2, 2048).permute(2, 0, 1)
    x = F.unfold(x[None], kernel_size=2, stride=2)[0].T
    x = linear(x, "patch_merger.merging_layer")
    x = linear(F.gelu(linear(x, "vision_language_adapter.w_in"), approximate="tanh"), "vision_language_adapter.w_out")
    return x.float().cpu().numpy()


def compare(got, expected, gw, gh):
    if got.shape != (gh * (gw + 1) - 1, 3072):
        raise AssertionError("image span length")
    breaks = np.arange(got.shape[0]) % (gw + 1) == gw
    if not np.all(got[breaks] == 17.):
        raise AssertionError("wrong image row separator")
    actual = got[~breaks]
    diff = expected - actual
    relative = np.linalg.norm(diff) / np.linalg.norm(expected)
    cosine = np.dot(actual.ravel(), expected.ravel()) / (np.linalg.norm(actual) * np.linalg.norm(expected))
    print(f"projection: max abs {np.abs(diff).max():.6g}, mean abs {np.abs(diff).mean():.6g}, "
          f"relative L2 {relative:.6g}, cosine {cosine:.7g}")
    if not (cosine > .998 and relative < .06):
        raise AssertionError("Pixtral projection mismatch")


if __name__ == "__main__":
    binary, source, pack = map(Path, sys.argv[1:])
    with tempfile.TemporaryDirectory() as temp:
        image, pp, gw, gh = patches(binary, Path(temp))
        result = Path(temp) / "rows.bin"
        subprocess.run([binary, image, result, pack], check=True)
        compare(np.fromfile(result, np.float32).reshape(-1, 3072), reference(pp, gw, gh, source), gw, gh)
