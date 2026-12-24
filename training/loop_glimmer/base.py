"""Frozen NVFP4 base of Amuse-Glummer 30B: the text weights `mirror.py` reads from the .basalt pack.

Sources of truth:
  include/basalt/kernels/nvfp4_planes.hpp   layout of NVFP4_PLANES (type 45), scale_index, to_bf16 contract
  src/kernels/cuda/nvfp4_planes.cu          to_bf16_kernel: each E2M1 code times its UE4M3 scale (kE2m1)
  tools/model_file.py                       .basalt sections: the `gguf` section holds every text tensor
  docs/model-file/museglimmer.md            text tensor names: NVFP4_PLANES `<name>.weight` + FP32 `<name>.scale`,
                                            BF16 norms (a layer's four centered norms, the final norm)
  plan 1.2                                  frozen base, values exact in bf16, no fp32 master copy

Tensor layout (nvfp4_planes.hpp): for a `rows` x `K` matrix (rows a multiple of 128, K a multiple of 64) the
buffer is `codes` [rows][K / 2] at offset 0 (byte b of row r: value 2b in the low nibble, 2b + 1 in the high
nibble) followed by `rows * K / 16` UE4M3 scale bytes, one per 16 values, at `scale_index(r, g, K)`:
512-byte tiles of 128 rows x 4 groups, tiles row-block major, within a tile `(r % 32) * 16 + ((r % 128) / 32) * 4
+ g % 4`.  `to_bf16` is "a plane matrix's values without its FP32 tensor scale (each code times its UE4M3 scale,
exact in bf16)": the product's multiplier `<name>.scale` (`weight_scale_2`) is kept separately.

`meta.tensors` shapes are in ggml order `[K, rows]`; the pack's `gguf` section holds the bytes at each entry's
`offset`.  Everything here reads lazily, one tensor at a time: a full text base is 14.59 GiB bf16.
"""

from __future__ import annotations

import json
import math
import os
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from tools.model_file import ModelFile  # noqa: E402

DEFAULT_PACK = os.path.join(os.path.expanduser("~"), "basalt", "models", "Amuse-Glummer-30B-v1-NVFP4.basalt")

NVFP4_PLANES = "NVFP4_PLANES"
GGUF_SECTION = "gguf"

# kE2m1 (src/kernels/cuda/nvfp4_planes.cu): the magnitude index is the low three bits, bit 3 is the sign.
E2M1_VALUES = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32
)


def _ue4m3_table() -> np.ndarray:
    """The 256 E4M3FN scale values as the kernel reads them (`float(__nv_fp8_e4m3)`): sign bit 7, 4-bit
    exponent (bias 7), 3-bit mantissa; subnormal e == 0 is m * 2^-9; e == 15, m == 7 is NaN."""
    tab = np.zeros(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        e = (b >> 3) & 0xF
        m = b & 0x7
        if e == 0:
            v = math.ldexp(m, -9)
        elif e == 15 and m == 7:
            v = float("nan")
        else:
            v = math.ldexp(1.0 + m / 8.0, e - 7)
        tab[b] = sign * v
    return tab


UE4M3_VALUES = _ue4m3_table()


# ---- NVFP4_PLANES layout (nvfp4_planes.hpp) -------------------------------


def fits(rows: int, K: int) -> bool:
    """nvfp4p::fits: rows a multiple of 128, K a multiple of 64."""
    return rows > 0 and K > 0 and rows % 128 == 0 and K % 64 == 0


def scale_offset(rows: int, K: int) -> int:
    """nvfp4p::scale_offset: the scale plane starts after the code plane."""
    return rows * K // 2


def planes_bytes(rows: int, K: int) -> int:
    """nvfp4p::bytes: rows * K / 64 * 36."""
    return rows * K // 64 * 36


def scale_index(row: int, group: int, K: int) -> int:
    """nvfp4p::scale_index: byte of (row, 16-value group g = k / 16) inside the scale plane."""
    return ((row // 128) * (K // 64) + group // 4) * 512 + (row & 31) * 16 + ((row & 127) >> 5) * 4 + (group & 3)


def decode_codes(codes: np.ndarray, rows: int, K: int) -> np.ndarray:
    """E2M1 codes [rows][K / 2] -> values [rows][K] (float32; bit 3 of a code is its sign)."""
    codes = np.ascontiguousarray(codes, dtype=np.uint8).reshape(rows, K // 2)
    out = np.empty((rows, K), dtype=np.float32)
    out[:, 0::2] = E2M1_VALUES[codes & 0x0F]
    out[:, 1::2] = E2M1_VALUES[codes >> 4]
    return out


def decode_scales(scale_plane: np.ndarray, rows: int, K: int) -> np.ndarray:
    """Tile-laid UE4M3 scale bytes -> [rows][K / 16] float32, the inverse of scale_index."""
    if not fits(rows, K):
        raise ValueError(f"NVFP4_PLANES matrix {rows} x {K}: rows a multiple of 128 and K a multiple of 64")
    want = rows * K // 16
    plane = np.asarray(scale_plane, dtype=np.uint8).reshape(-1)
    if plane.size != want:
        raise ValueError(f"NVFP4_PLANES scale plane is {plane.size} bytes, expected {want} for {rows} x {K}")
    tiles = plane.reshape(rows // 128, K // 64, 32, 4, 4)  # (row block, group block, r%32, (r%128)//32, g%4)
    ordered = tiles.transpose(0, 3, 2, 1, 4).reshape(rows, K // 16)
    return UE4M3_VALUES[ordered]


def dequant_planes(raw, rows: int, K: int) -> np.ndarray:
    """to_bf16's values as float32 [rows][K]: each E2M1 code times its UE4M3 scale (no tensor scale)."""
    if not fits(rows, K):
        raise ValueError(f"NVFP4_PLANES matrix {rows} x {K}: rows a multiple of 128 and K a multiple of 64")
    buf = np.frombuffer(raw, dtype=np.uint8)
    want = planes_bytes(rows, K)
    if buf.size != want:
        raise ValueError(f"NVFP4_PLANES buffer is {buf.size} bytes, expected {want} for {rows} x {K}")
    code_bytes = rows * (K // 2)
    codes = buf[:code_bytes].reshape(rows, K // 2)
    scales = buf[code_bytes:scale_offset(rows, K) + rows * K // 16]
    s = decode_scales(scales, rows, K)[:, :, None]
    return (decode_codes(codes, rows, K).reshape(rows, K // 16, 16) * s).reshape(rows, K)


def to_bf16(raw, rows: int, K: int) -> torch.Tensor:
    """kernels::nvfp4p::to_bf16: codes [rows][K/2] + tiled UE4M3 scales -> bf16 [rows][K] (no tensor scale).

    A code has at most 2 significant bits and a scale 4, so every product is exact in bf16 (the cast is
    lossless; `dequant_planes` returns the same values in float32).
    """
    vals = dequant_planes(raw, rows, K)
    return torch.from_numpy(vals).to(torch.bfloat16)


# ---- the pack -------------------------------------------------------------


@dataclass
class Nvfp4Weight:
    """One NVFP4_PLANES matrix: `values` = to_bf16 planes [rows, K] (bf16, no tensor scale), `scale` = the
    FP32 `<name>.scale` multiplier the product applies (`Linear::scale`)."""

    values: torch.Tensor
    scale: float


@dataclass
class LayerBase:
    """A text layer's frozen weights (mirror LayerWeights names; norms are the stored BF16 bytes)."""

    index: int
    attn_norm: torch.Tensor  # [H]  centered: the engine applies 1 + w
    qgkv: Nvfp4Weight  # [2*qd + 2*kd, H] stacked q, gate, k, v rows
    o: Nvfp4Weight  # [H, qd]
    post_attention_norm: torch.Tensor  # [H]  centered
    ffn_norm: torch.Tensor  # [H]  centered
    gate: Nvfp4Weight  # [F, H]
    up: Nvfp4Weight  # [F, H]
    down: Nvfp4Weight  # [H, F]
    post_ffw_norm: torch.Tensor  # [H]  centered


# docs/model-file/museglimmer.md text tensor names, per layer (blk.<i>.) and top level.
LAYER_TENSORS: Dict[str, str] = {
    "attn_norm": "blk.{i}.attn_norm.weight",
    "qgkv": "blk.{i}.attn_qgkv.weight",
    "o": "blk.{i}.attn_output.weight",
    "post_attention_norm": "blk.{i}.post_attention_norm.weight",
    "ffn_norm": "blk.{i}.ffn_norm.weight",
    "gate": "blk.{i}.ffn_gate.weight",
    "up": "blk.{i}.ffn_up.weight",
    "down": "blk.{i}.ffn_down.weight",
    "post_ffw_norm": "blk.{i}.post_ffw_norm.weight",
}
TOP_TENSORS: Dict[str, str] = {
    "token_embd": "token_embd.weight",
    "output": "output.weight",
    "output_norm": "output_norm.weight",
}


def scale_name(name: str) -> str:
    """The FP32 tensor scale beside a text weight: `<stem>.scale` (blk.0.attn_qgkv.weight -> blk.0.attn_qgkv.scale)."""
    if not name.endswith(".weight"):
        raise ValueError(f"{name}: a text weight name ends in .weight")
    return name[: -len(".weight")] + ".scale"


class BasePack:
    """Read-only view of a .basalt pack's text tensors (`meta.tensors` + the `gguf` section).

    Construction reads only the section table and `meta` (a few hundred KiB); `entry`, `read_raw` and the
    weight getters read the bytes they name, one tensor at a time.
    """

    def __init__(self, path: Optional[str] = None):
        self.path = str(path or DEFAULT_PACK)
        self.model = ModelFile(self.path)
        self.meta = json.loads(self.model.read("meta"))
        self.tensors = self.meta["tensors"]
        self._gguf_part, self._gguf_offset, self._gguf_bytes = self.model.at(GGUF_SECTION)

    # ---- tensor table ----------------------------------------------------

    def entry(self, name: str) -> dict:
        e = self.tensors.get(name)
        if e is None:
            raise KeyError(f"{self.path}: no tensor {name}")
        return e

    def rows_k(self, name: str) -> Tuple[int, int]:
        """(rows, K) of a matrix: meta shape is ggml order [K, rows]."""
        shape = tuple(self.entry(name)["shape"])
        if len(shape) != 2:
            raise ValueError(f"{name}: shape {shape} is not a matrix")
        return int(shape[1]), int(shape[0])

    @property
    def n_layers(self) -> int:
        """Text layers: the blk.<i>.attn_norm.weight entries."""
        n = 0
        while f"blk.{n}.attn_norm.weight" in self.tensors:
            n += 1
        return n

    # ---- raw bytes -------------------------------------------------------

    def read_raw(self, name: str) -> bytes:
        """The tensor's bytes (its `bytes` count from the entry's `offset` inside the `gguf` section)."""
        e = self.entry(name)
        off = self._gguf_offset + int(e["offset"])
        n = int(e["bytes"])
        if int(e["offset"]) + n > self._gguf_bytes:
            raise ValueError(f"{name}: runs past the gguf section")
        with open(self._gguf_part, "rb") as f:
            f.seek(off)
            data = f.read(n)
        if len(data) != n:
            raise IOError(f"{name}: short read ({len(data)} of {n} bytes)")
        return data

    def read_f32(self, name: str) -> float:
        e = self.entry(name)
        if e["type"] != "F32" or tuple(e["shape"]) != (1,):
            raise ValueError(f"{name}: a tensor scale is F32 [1], got {e['type']} {e['shape']}")
        return struct.unpack("<f", self.read_raw(name))[0]

    def read_bf16_vector(self, name: str) -> torch.Tensor:
        """A BF16 vector as stored ([n] bf16).  The four layer norms are centered (the engine applies 1 + w)."""
        e = self.entry(name)
        if e["type"] != "BF16" or len(e["shape"]) != 1:
            raise ValueError(f"{name}: expected a BF16 vector, got {e['type']} {e['shape']}")
        raw = self.read_raw(name)
        n = int(e["shape"][0])
        if len(raw) != 2 * n:
            raise ValueError(f"{name}: {len(raw)} bytes for {n} bf16 values")
        bits = np.frombuffer(raw, dtype="<u2").astype(np.uint16)
        return torch.from_numpy(bits.copy()).view(torch.bfloat16).reshape(n)

    # ---- weights ---------------------------------------------------------

    def nvfp4(self, name: str) -> Nvfp4Weight:
        """Read a text weight: to_bf16 values [rows, K] plus its FP32 tensor scale."""
        e = self.entry(name)
        if e["type"] != NVFP4_PLANES:
            raise ValueError(f"{name}: expected {NVFP4_PLANES}, got {e['type']}")
        rows, K = self.rows_k(name)
        if planes_bytes(rows, K) != int(e["bytes"]):
            raise ValueError(f"{name}: {e['bytes']} bytes, expected {planes_bytes(rows, K)} for {rows} x {K}")
        values = to_bf16(self.read_raw(name), rows, K)
        return Nvfp4Weight(values=values, scale=self.read_f32(scale_name(name)))

    def layer(self, i: int) -> LayerBase:
        """Layer i's frozen weights (the five projections + the four norms); reads only this layer."""
        if not (0 <= i < self.n_layers):
            raise IndexError(f"layer {i} outside 0..{self.n_layers - 1}")
        n = {k: v.format(i=i) for k, v in LAYER_TENSORS.items()}
        return LayerBase(
            index=i,
            attn_norm=self.read_bf16_vector(n["attn_norm"]),
            qgkv=self.nvfp4(n["qgkv"]),
            o=self.nvfp4(n["o"]),
            post_attention_norm=self.read_bf16_vector(n["post_attention_norm"]),
            ffn_norm=self.read_bf16_vector(n["ffn_norm"]),
            gate=self.nvfp4(n["gate"]),
            up=self.nvfp4(n["up"]),
            down=self.nvfp4(n["down"]),
            post_ffw_norm=self.read_bf16_vector(n["post_ffw_norm"]),
        )

    def token_embd(self) -> Nvfp4Weight:
        return self.nvfp4(TOP_TENSORS["token_embd"])

    def output(self) -> Nvfp4Weight:
        return self.nvfp4(TOP_TENSORS["output"])

    def output_norm(self) -> torch.Tensor:
        return self.read_bf16_vector(TOP_TENSORS["output_norm"])
