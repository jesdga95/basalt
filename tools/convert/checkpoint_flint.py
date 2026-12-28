"""A flint pack from the release's NVFP4 GGUF and the BF16 checkpoint's token embedding; no value of an NVFP4 or F32 tensor changes.

    python3 tools/convert/checkpoint_flint.py --gguf Flint-v1.1-NVFP4.gguf --embedding FILE.safetensors \\
        --out flint-v1.1-nvfp4.basalt [--force]

  experts             per MoE layer and expert [gate rows | up rows | down rows] as the GGUF's ggml NVFP4 blocks, then the
                        FP32 tail {s_gate, s_up / INNER, s_down * INNER, 0} from the three `ffn_*_exps.scale` tensors
  experts.layout      one `layer gu_type d_type offset blob_bytes` line per MoE layer (the GGUF's layer numbers)
  gguf                the other tensors: every NVFP4 matrix as NVFP4_PLANES (type 45: the same codes and UE4M3 scales,
                        regrouped) with its `<name>.scale`; the F32 tensors as stored; `--embedding`'s BF16 embed_tokens as
                        stored (the GGUF's own token embedding is already rounded to Q8_0, so it is not used)
  tokenizer/*, meta   from the GGUF's metadata; meta.gguf_kv is every key but general.tensor_extra.*

Needs numpy (and regex, for tokenizer.py).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import tempfile
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import checkpoint_qwen35 as Q  # noqa: E402
import model_sections as S  # noqa: E402
import tokenizer  # noqa: E402
from convert_job import fingerprint  # noqa: E402
from gguf_reader import GGUFFile  # noqa: E402
from model_file import TENSOR_ALIGN, ModelFile, Stream  # noqa: E402

ARCH = "flint"
TYPE_ID = {"F32": 0, "BF16": 30, "NVFP4_PLANES": 45}
NVFP4 = 40
ROWS_PER_JOB = 4096
LICENSE = {"apache-2.0": "Apache License 2.0"}


def plane_codes(blocks: np.ndarray) -> np.ndarray:
    """ggml NVFP4 blocks [..., 36] -> their 32 code bytes in plane order (byte b: value 2b low, 2b + 1 high).
    In a block, qs[8s + j] holds value 16s + j low and 16s + j + 8 high."""
    q = blocks[..., 4:]
    q = q.reshape(q.shape[:-1] + (4, 8))
    a, b = q[..., 0::2], q[..., 1::2]
    out = np.empty_like(q)
    out[..., :4] = (a & 0x0F) | (b << 4)
    out[..., 4:] = (a >> 4) | (b & 0xF0)
    return out.reshape(blocks.shape[:-1] + (32,))


class Source:
    """The GGUF's tensors, each mapped when read; `used` names those the pack has taken."""

    def __init__(self, path: pathlib.Path):
        self.path = path
        self.g = GGUFFile(path)
        self.t = {t.name: t for t in self.g.tensors}
        self.used: set[str] = set()

    def raw(self, name: str, type_name: str, shape: list[int]) -> np.ndarray:
        t = self.t.get(name)
        if t is None:
            raise S.ConvertError(f"the GGUF has no tensor {name}")
        if t.type_name != type_name or t.shape != shape:
            raise S.ConvertError(f"{name} is {t.type_name} {t.shape}, expected {type_name} {shape}")
        self.used.add(name)
        return np.memmap(self.path, np.uint8, "r", offset=self.g.data_start + t.offset, shape=(t.expected_bytes(),))

    def f32(self, name: str, shape: list[int]) -> bytes:
        b = self.raw(name, "F32", shape).tobytes()
        if not np.isfinite(np.frombuffer(b, "<f4")).all():
            raise S.ConvertError(f"{name} has a non-finite value")
        return b


# The decode experts keep their inner rows in f16, and Flint's reach past its largest value. The power of two moves them
# into its range exactly: they are linear in the up scale, and the down scale takes it back.
INNER = 1024.0


class Plan:
    """The pack's `gguf` tensors, in order: name -> (type, shape innermost first, bytes or a chunk generator)."""

    def __init__(self, src: Source, embedding: pathlib.Path):
        md = src.g.metadata
        if md.get("general.architecture") != ARCH:
            raise S.ConvertError(f"the GGUF's architecture is {md.get('general.architecture')!r}, not {ARCH}")
        self.src = src
        self.n_layers = int(md["flint.block_count"])
        self.n_dense = int(md["flint.leading_dense_block_count"])
        self.h = int(md["flint.embedding_length"])
        self.n_vocab = len(md["tokenizer.ggml.tokens"])
        self.ff = int(md["flint.feed_forward_length"])
        self.n_expert = int(md["flint.expert_count"])
        self.ff_exp = int(md["flint.expert_feed_forward_length"])
        self.ff_sh = int(md["flint.expert_shared_feed_forward_length"])
        heads, kv = int(md["flint.attention.head_count"]), int(md["flint.attention.head_count_kv"])
        hd = int(md["flint.attention.key_length"])
        h = self.h
        self.tensors: dict[str, tuple[str, list[int], object]] = {}
        self._embedding(embedding)
        self._planes("output.weight", [h, self.n_vocab])
        self._f32("output_norm.weight", [h])
        for l in range(self.n_layers):
            b = f"blk.{l}."
            self._f32(b + "attn_norm.weight", [h])
            self._planes(b + "attn_q.weight", [h, heads * hd])
            self._planes(b + "attn_k.weight", [h, kv * hd])
            self._planes(b + "attn_v.weight", [h, kv * hd])
            self._planes(b + "attn_output.weight", [heads * hd, h])
            self._f32(b + "attn_q_norm.weight", [hd])
            self._f32(b + "attn_k_norm.weight", [hd])
            self._f32(b + "attn_sinks.weight", [heads])
            self._f32(b + "ffn_norm.weight", [h])
            moe = l >= self.n_dense
            sfx, ff = ("_shexp", self.ff_sh) if moe else ("", self.ff)
            self._planes(f"{b}ffn_gate{sfx}.weight", [h, ff])
            self._planes(f"{b}ffn_up{sfx}.weight", [h, ff])
            self._planes(f"{b}ffn_down{sfx}.weight", [ff, h])
            if moe:
                self._f32(b + "ffn_gate_inp.weight", [h, self.n_expert])

    def nbytes(self, name: str) -> int:
        form, ne, _ = self.tensors[name]
        n = ne[0] * (ne[1] if len(ne) > 1 else 1)
        return {"F32": 4 * n, "BF16": 2 * n, "NVFP4_PLANES": n // 64 * 36}[form]

    def _f32(self, name, ne):
        self.tensors[name] = ("F32", ne, self.src.f32(name, ne))

    def _planes(self, name, ne):
        K, rows = ne
        if rows % 128 or K % 64:
            raise S.ConvertError(f"{name}: NVFP4 planes take rows in 128s and K in 64s, not {ne}")
        sname = name[: -len(".weight")] + ".scale"
        scale = self.src.f32(sname, [1])
        self.tensors[name] = ("NVFP4_PLANES", ne, self._plane_chunks(self.src.raw(name, "NVFP4", ne), rows, K))
        self.tensors[sname] = ("F32", [1], scale)

    @staticmethod
    def _plane_chunks(raw, rows, K):
        blocks = raw.reshape(rows, K // 64, 36)
        scales = np.empty((rows, K // 16), np.uint8)
        for r in range(0, rows, ROWS_PER_JOB):
            b = np.array(blocks[r:r + ROWS_PER_JOB])
            scales[r:r + len(b)] = b[..., :4].reshape(len(b), -1)
            yield plane_codes(b).tobytes()
        yield Q.nvfp4_scale_tiles(scales).tobytes()

    def _embedding(self, path):
        name, ne = "token_embd.weight", [self.h, self.n_vocab]
        self.src.raw(name, "Q8_0", ne)   # checked and counted, not stored
        head, start = S.read_safetensors_header(path)
        keys = [k for k in head if k.endswith("embed_tokens.weight")]
        if len(keys) != 1:
            raise S.ConvertError(f"{path}: {len(keys)} tensors end in embed_tokens.weight, expected one")
        info = head[keys[0]]
        if info["dtype"] != "BF16" or info["shape"] != [self.n_vocab, self.h]:
            raise S.ConvertError(f"{path}: {keys[0]} is {info['dtype']} {info['shape']}, "
                                 f"expected BF16 {[self.n_vocab, self.h]}")
        a, b = info["data_offsets"]
        data = np.memmap(path, np.uint8, "r", offset=start + a, shape=(b - a,))
        step = ROWS_PER_JOB * self.h * 2
        chunks = (data[o:o + step].tobytes() for o in range(0, b - a, step))
        self.tensors[name] = ("BF16", ne, chunks)


class Experts:
    """The `experts` section: per MoE layer the NVFP4 blobs of its routed experts."""

    def __init__(self, plan: Plan):
        self.src, self.n_expert, self.h, self.ff = plan.src, plan.n_expert, plan.h, plan.ff_exp
        self.layers = list(range(plan.n_dense, plan.n_layers))
        self.gu_bytes = self.ff * S.nvfp4_row_bytes(self.h)
        self.down_bytes = self.h * S.nvfp4_row_bytes(self.ff)
        self.blob = 2 * self.gu_bytes + self.down_bytes + S.NVFP4_TAIL
        self.total = self.blob * self.n_expert * len(self.layers)
        self.matrices = {}
        for l in self.layers:
            row = []
            for role, ne, size in (("gate", [self.h, self.ff], self.gu_bytes), ("up", [self.h, self.ff], self.gu_bytes),
                                   ("down", [self.ff, self.h], self.down_bytes)):
                n = f"blk.{l}.ffn_{role}_exps."
                w = self.src.raw(n + "weight", "NVFP4", ne + [self.n_expert]).reshape(self.n_expert, size)
                s = np.frombuffer(self.src.f32(n + "scale", [self.n_expert]), "<f4")
                row.append((w, s))
            self.matrices[l] = row

    def layout_text(self) -> bytes:
        per_layer = self.blob * self.n_expert
        return S.nvfp4_layout_text(self.n_expert, self.total,
                                   [(l, NVFP4, NVFP4, i * per_layer, self.blob) for i, l in enumerate(self.layers)])

    def chunks(self):
        for l in self.layers:
            (g, sg), (u, su), (d, sd) = self.matrices.pop(l)   # dropped once written, with their mapped pages
            for e in range(self.n_expert):
                yield b"".join((g[e].tobytes(), u[e].tobytes(), d[e].tobytes(),
                                np.array([sg[e], su[e] / INNER, sd[e] * INNER, 0.0], "<f4").tobytes()))


def convert(gguf: pathlib.Path, embedding: pathlib.Path, out: pathlib.Path, force: bool = False) -> None:
    t0 = time.time()
    if out.exists() and not force:
        raise S.ConvertError(f"{out} exists (use --force to overwrite)")
    src = Source(gguf)
    plan = Plan(src, embedding)
    experts = Experts(plan)
    left = sorted(set(src.t) - src.used)
    if left:
        raise S.ConvertError(f"{len(left)} GGUF tensors with no pack counterpart: " + ", ".join(left[:8]))
    kv = {k: v for k, v in src.g.metadata.items() if not k.startswith("general.tensor_extra.")}

    partial, w = S.stage_pack(out)
    ok = False
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tokenizer.extract_metadata(kv, pathlib.Path(tmp))
            for p in sorted(q for q in (pathlib.Path(tmp) / "tokenizer").iterdir() if q.is_file()):
                w.add_file(f"tokenizer/{p.name}", str(p))
        print("writing experts", flush=True)
        w.add_chunks("experts", experts.chunks())
        w.add_bytes("experts.layout", experts.layout_text())
        print("writing gguf", flush=True)
        parts = [data if isinstance(data, bytes) else Stream(plan.nbytes(n), data)
                 for n, (_, _, data) in plan.tensors.items()]
        offs = w.add_parts("gguf", parts, TENSOR_ALIGN)
        tensors = {n: {"type": form, "type_id": TYPE_ID[form], "shape": ne, "bytes": plan.nbytes(n), "offset": off}
                   for (n, (form, ne, _)), off in zip(plan.tensors.items(), offs)}
        lic = kv.get("general.license", "")
        sources = [gguf, embedding]
        meta = {
            "format": "basalt", "version": 2, "name": kv.get("general.name", "Flint"), "arch": ARCH,
            "converter": {"tool": "tools/convert/checkpoint_flint.py"},
            "sources": [{"path": p.name, "size": p.stat().st_size,
                         "fingerprint_sha256_first_last_64mib_and_size": fingerprint(p)} for p in sources],
            "gguf_kv": kv,
            "tensors": tensors,
            "license": {"name": LICENSE.get(lic, lic)},
            "checkpoint": {
                "experts": f"the GGUF's NVFP4 blocks; up scales / {INNER:.0f}, down scales * {INNER:.0f}",
                "projections": "the GGUF's NVFP4 codes and scales, regrouped into planes",
                "token_embd": "the checkpoint's BF16 embed_tokens"},
        }
        w.add_bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()

        m = ModelFile(str(partial))
        sizes = {n: m.section(n)[1] for n in m.names()}
        end = max(t["offset"] + t["bytes"] for t in tensors.values())
        if sizes["experts"] != experts.total or sizes["gguf"] != end:
            raise S.ConvertError(f"section sizes: experts {sizes['experts']} (expected {experts.total}), "
                                 f"gguf {sizes['gguf']} (expected {end})")
        ok = True
    finally:
        if not ok:
            w.f.close()
            partial.unlink(missing_ok=True)
    S.publish_pack(partial, out, force)
    print(f"GGUF tensors in: {len(src.t)}, taken: {len(src.used)}")
    print(f"out: {len(tensors)} tensors in gguf ({sizes['gguf']} bytes); experts: {len(experts.layers)} layers x "
          f"{experts.n_expert} blobs of {experts.blob} bytes ({sizes['experts']} bytes)")
    print(f"done: {len(sizes)} sections, {out.stat().st_size} bytes, {time.time() - t0:.1f} s -> {out}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Flint NVFP4 GGUF -> .basalt")
    ap.add_argument("--gguf", type=pathlib.Path, required=True)
    ap.add_argument("--embedding", type=pathlib.Path, required=True, help="safetensors file with the BF16 embed_tokens")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    try:
        convert(a.gguf, a.embedding, a.out, a.force)
    except S.ConvertError as e:
        raise SystemExit(f"convert: {e}")


if __name__ == "__main__":
    main()
