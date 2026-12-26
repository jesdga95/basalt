"""The drafter (`dflash.*`) or the vision tower (`v.*`) of an existing museglimmer pack, copied into another one as they are
stored, with their settings (`museglimmer.dflash.*`, `museglimmer.vision.*`): checkpoint_museglimmer.py's
--drafter-from-basalt and --vision-from-basalt, for a machine that holds the pack and not the releases it was built from.
Every byte is the source pack's; its table's types, shapes and moves are kept. verify_museglimmer.py compares them again.
"""
from __future__ import annotations

import json
import pathlib
import struct
import sys

import model_sections as S

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from model_file import ModelFile  # noqa: E402

ARCH = "museglimmer"
CHUNK = 64 << 20
# the tower's settings -> config.json's vision_config, as checkpoint_museglimmer_vision.kv writes them
VISION_KEYS = {"block_count": "num_hidden_layers", "embedding_length": "hidden_size", "feed_forward_length": "intermediate_size",
               "attention.head_count": "num_attention_heads", "patch_size": "patch_size", "merge_size": "merge_size",
               "temporal_patch_size": "patch_temporal", "position_grid": "pos_emb_height"}


class PackPart:
    """The tensors of the pack at `path` that start with `prefix` and the settings that start with `keys`; `rec` is the
    meta's record of the release they came from, `what` their name in errors."""

    def __init__(self, path, option: str, prefix: str, keys: str, rec: str, what: str):
        self.path, self.option, self.rec, self.what = pathlib.Path(path), option, rec, what
        try:
            self.file = ModelFile(str(path))
            self.meta = json.loads(self.file.read("meta"))
        except (OSError, ValueError, KeyError, struct.error) as e:
            raise S.ConvertError(f"{option}: {self.path.name}: {e}") from None
        if self.meta.get("arch") != ARCH:
            raise S.ConvertError(f"{option}: {self.path.name}: arch {self.meta.get('arch')!r}, not {ARCH}")
        self.settings = self.meta["gguf_kv"]
        self.kv = {k: v for k, v in self.settings.items() if k.startswith(keys)}
        self.tensors = {n: t for n, t in self.meta["tensors"].items() if n.startswith(prefix)}
        if not self.kv or not self.tensors:
            raise S.ConvertError(f"{option}: {self.path.name}: the pack has no {what}")

    def same(self, key: str, want) -> None:
        got = self.settings.get(key)
        if got != want:
            raise S.ConvertError(f"{self.option}: {self.path.name}: {key} is {got}, the checkpoint's is {want}")

    def add(self, plan) -> None:
        """The tensors appended to `plan` (checkpoint_museglimmer.Plan) in the source pack's order."""
        for name, t in self.tensors.items():
            ty, ne = t["type"], [int(x) for x in t["shape"]]
            if t.get("section", "gguf") != "gguf" or ty not in ("F32", "BF16", "NVFP4_PLANES", "MXFP8") \
                    or t["bytes"] != plan.type_bytes(ty, ne):
                raise S.ConvertError(f"{self.option}: {self.path.name}: {name} is not a tensor this converter writes")
            if ty in ("NVFP4_PLANES", "MXFP8"):
                plan.add(name, ty, ne, lambda t=t: self.chunks(t), t["how"], [])
            else:
                plan.add(name, ty, ne, lambda t=t: b"".join(self.chunks(t)), t["how"], [])

    def chunks(self, t: dict):
        path, off, _ = self.file.at("gguf")
        with open(path, "rb") as f:
            f.seek(off + t["offset"])
            left = t["bytes"]
            while left > 0:
                b = f.read(min(CHUNK, left))
                if not b:
                    raise S.ConvertError(f"{self.option}: {self.path.name}: truncated")
                yield b
                left -= len(b)

    def record(self, fingerprint) -> dict:
        """The meta's account of the source pack, and the source pack's own of the release (its text model's when the
        tensors came with it)."""
        own = self.meta.get(self.rec)
        if own is None:
            ck = self.meta.get("checkpoint") or {}
            own = {"dir": ck.get("dir"), "config_sha256": ck.get("config_sha256"), "sources": self.meta.get("sources", [])}
        return {"pack": self.path.name,
                "sources": [{"path": p.name, "size": p.stat().st_size,
                             "fingerprint_sha256_first_last_64mib_and_size": fingerprint(p)}
                            for p in map(pathlib.Path, self.file.parts)],
                "release": own.get("release", own)}


def drafter(path, g) -> PackPart:
    """The drafter of the pack at `path`, for a text model of geometry `g`: one of the same width, depth and vocabulary."""
    p = PackPart(path, "--drafter-from-basalt", "dflash.", ARCH + ".dflash.", "drafter", "drafter")
    for key, want in (("embedding_length", g.h), ("block_count", g.n_layers), ("vocab_size", g.n_vocab)):
        p.same(f"{ARCH}.{key}", want)
    return p


def tower(path, ck, g) -> PackPart:
    """The vision tower of the pack at `path`, for the BF16 checkpoint `ck`: the tower its config.json describes, projected
    to the same text width."""
    p = PackPart(path, "--vision-from-basalt", "v.", ARCH + ".vision.", "vision", "vision tower")
    if not g.mx8:
        raise S.ConvertError("--vision-from-basalt goes with a BF16 checkpoint; the NVFP4 release carries its own tower")
    v = ck.config.get("vision_config")
    if not v:
        raise S.ConvertError("--vision-from-basalt: the checkpoint's config.json has no vision_config")
    p.same(f"{ARCH}.embedding_length", g.h)
    for key in ("image_token_id", "video_token_id"):
        p.same(f"{ARCH}.{key}", int(ck.config[key]))
    for key, name in VISION_KEYS.items():
        p.same(f"{ARCH}.vision.{key}", int(v[name]))
    p.same(f"{ARCH}.vision.projector_hidden_size", int(ck.config["projector_hidden_size"]))
    p.same(f"{ARCH}.vision.full_attention_pattern", [k == "full_attention" for k in v["layer_types"]])
    return p


def add_cli_args(ap) -> None:
    """Muse Glimmer checkpoint flags shared by convert.py."""
    ap.add_argument("--vision-from", metavar="DIR", help="with a BF16 Muse Glimmer --checkpoint: the NVFP4 release whose "
                    "vision tower the 8-bit pack carries, byte for byte")
    ap.add_argument("--mx8-layers", metavar="SPEC", help="with a BF16 Muse Glimmer --checkpoint: the layers that are MXFP8 "
                    "(0-5,7,50-51; all, the default; or auto:N, the global layers first, then from both ends inward); the "
                    "others are rounded to NVFP4")
    ap.add_argument("--embd-nvfp4", action="store_true",
                    help="with a BF16 Muse Glimmer --checkpoint: the embedding and the head as NVFP4 and not MXFP8")
    ap.add_argument("--drafter-from-basalt", metavar="PACK", help="with a Muse Glimmer --checkpoint: the drafter copied from "
                    "this Muse Glimmer pack, in place of --drafter")
    ap.add_argument("--vision-from-basalt", metavar="PACK", help="with a BF16 Muse Glimmer --checkpoint: the vision tower "
                    "copied from this Muse Glimmer pack, in place of --vision-from")


def validate_cli_args(a, ap, is_glimmer: bool) -> None:
    """Validate Muse Glimmer checkpoint flags parsed by convert.py."""
    if a.vision_from and not pathlib.Path(a.vision_from).is_dir():
        ap.error(f"missing input: {a.vision_from}")
    if a.vision_from and not is_glimmer:
        ap.error("--vision-from DIR goes with a BF16 Muse Glimmer --checkpoint")
    if a.mx8_layers is not None or a.embd_nvfp4 or a.drafter_from_basalt or a.vision_from_basalt:
        if not is_glimmer:
            ap.error("--mx8-layers, --embd-nvfp4, --drafter-from-basalt and --vision-from-basalt go with a Muse Glimmer --checkpoint")
        if (a.drafter and a.drafter_from_basalt) or (a.vision_from and a.vision_from_basalt):
            ap.error("--drafter or --drafter-from-basalt, and --vision-from or --vision-from-basalt: one of each")
        for pack in (a.drafter_from_basalt, a.vision_from_basalt):
            if pack and not pathlib.Path(pack).is_file():
                ap.error(f"missing input: {pack}")
