"""Preserve Muse Glimmer 1.5 IQ3 GGUF blocks and optional DFlash 2 Q4_K blocks."""
import json
from pathlib import Path
import tempfile

import numpy as np

from gguf_reader import GGUFFile, GGML_TYPES
from model_file import ModelFile, Stream, TENSOR_ALIGN, verify_all
import model_sections as S
import tokenizer


def split_half_rows(part, rows):
    """GGML pairs adjacent dimensions. Basalt pairs the two halves of each head."""
    path, offset, size = part
    if rows <= 0 or rows % 128 or size % rows:
        raise ValueError("invalid Q/K rows")
    blocks = np.memmap(path, mode="r", offset=offset, dtype="u1", shape=(rows // 128, 64, 2, size // rows))
    return blocks.swapaxes(1, 2).tobytes()


def feature_blocks(part, h):
    """Split the Q4_K FC matrix at complete block boundaries within each row."""
    path, offset, size = part
    if not h or h % 256 or size != h * 5 * (h // 256) * 144:
        raise ValueError("invalid Q4_K feature projection dimensions")
    for j in range(5):
        yield Stream(size // 5, feature_chunk(part, h, j))


def check_tensors(src, draft=False):
    """Validate the tensor table and return the shapes to write to the pack."""
    h, f, vocab = 6656, 19968, 202048
    # GGML types per matrix, independent of the file name. The drafter remains Q4_K.
    # Trunk sets match native_matrix() in src/models/museglimmer/native.cpp (5289 gate widening).
    kv = 1024 if draft else 256
    qk = (12,) if draft else (12, 13, 16, 17, 18, 19, 21, 22, 23)
    value = (12,) if draft else (12, 13, 14, 18, 22, 23)
    gate_up = (12,) if draft else (12, 16, 17, 18, 19, 21, 22, 23)
    down = (12,) if draft else (10, 12, 16, 17, 18, 19, 21, 22, 23)
    layers = {
        "attn_q.weight": (qk, h, 4096), "attn_k.weight": (qk, h, kv), "attn_v.weight": (value, h, kv),
        "attn_output.weight": (qk, 4096, h), "ffn_gate.weight": (gate_up, h, f), "ffn_up.weight": (gate_up, h, f),
        "ffn_down.weight": (down, f, h), "attn_norm.weight": (0, h), "ffn_norm.weight": (0, h),
        "attn_q_norm.weight": (0, 128), "attn_k_norm.weight": (0, 128),
    }
    expected = {"output_norm.weight": (0, h)}
    if draft:
        expected.update({"fc.weight": (12, 5 * h, h), "enc.output_norm.weight": (0, h),
                         "selector_hidden.weight": (30, h, 256), "selector_predecessor.weight": (30, 256, vocab),
                         "selector_successor.weight": (30, 256, vocab)})
        for group in ("attn", "ffn"):
            layers[group + "_conv_base"] = (0, h, 2, 2)
            layers[group + "_conv_proj.weight"] = (30, h, h // 4)
    else:
        expected.update({"token_embd.weight": ((10, 11, 12, 18, 21), h, vocab),
                         "output.weight": ((12, 13, 14, 21), h, vocab)})
        layers.update({"attn_gate.weight": ((16, 17, 18, 19, 21, 22, 23), h, 4096),
                       "post_attention_norm.weight": (0, h), "post_ffw_norm.weight": (0, h)})
    for i in range(5 if draft else 52):
        expected.update({f"blk.{i}.{key}": value for key, value in layers.items()})
    shapes = {}
    for t in src.tensors:
        spec = expected.pop(t.name, None)
        if spec is None:
            raise ValueError(f"unexpected or duplicate tensor {t.name}")
        types, *shape = spec
        allowed = types if isinstance(types, tuple) else (types,)
        dims = list(t.shape)
        if t.type_id not in allowed or dims[:len(shape)] != shape or any(n != 1 for n in dims[len(shape):]):
            raise ValueError(f"unexpected tensor {t.name} (type {t.type_id}, shape {dims}), expected {allowed} and {shape}")
        shapes[t.name] = shape
    if expected:
        raise ValueError(f"missing tensor {next(iter(expected))}")
    return shapes


def rotary_chunks(part, rows):
    yield split_half_rows(part, rows)


def feature_chunk(part, h, j):
    path, offset, size = part
    blocks = np.memmap(path, mode="r", offset=offset, dtype="u1", shape=(h, 5, size // (5 * h)))
    yield blocks[:, j, :].tobytes()


def verify(path, table, parts, kv, files):
    pack = ModelFile(path, one_file=True)
    bad = verify_all(path)
    if bad:
        raise ValueError(f"section checksum mismatch: {bad}")
    meta = json.loads(pack.read("meta"))
    kv["general.name"] = meta["name"]
    if meta["arch"] != "museglimmer" or meta["gguf_kv"] != kv:
        raise ValueError("pack metadata differs from GGUF")
    for f in files:
        if pack.read("tokenizer/" + f.name) != f.read_bytes():
            raise ValueError(f"tokenizer mismatch: {f.name}")
    start, size = pack.section("gguf")
    pos = 0
    with open(path, "rb") as fp:
        for (key, t), part in zip(table.items(), parts):
            pos += -pos % TENSOR_ALIGN
            t["offset"] = pos
            fp.seek(start + pos)
            if isinstance(part, Stream):
                chunks = part.chunks
            else:
                src, offset, n = part
                chunks = (np.memmap(src, mode="r", offset=offset, dtype="u1", shape=n),)
            count = 0
            for chunk in chunks:
                view = memoryview(chunk)
                for off in range(0, len(view), 8 << 20):
                    b = view[off:off + (8 << 20)]
                    if fp.read(len(b)) != b:
                        raise ValueError(f"tensor mismatch: {key}")
                    count += len(b)
            if count != t["bytes"]:
                raise ValueError(f"size mismatch: {key}")
            pos += count
    if size != pos or meta["tensors"] != table:
        raise ValueError("tensor table differs from GGUF")
    print(f"verified {len(table)} tensors and all section checksums")


def build(a):
    if (len(a.gguf) != 1 or a.mmproj or a.sections_from or a.checkpoint or a.nvfp4 or a.head or a.mtp_source
            or a.dspark or a.dflash2 or a.draft_vocab or a.mtp_dense or a.hf_dir or (a.verify and a.dry_run)):
        raise ValueError("expected a single Muse Glimmer IQ3 GGUF and optional --drafter GGUF")
    src = GGUFFile(a.gguf[0])
    if src.metadata["general.architecture"] != "muse-glimmer":
        raise ValueError("expected a muse-glimmer GGUF")
    shapes = check_tensors(src)
    table, parts = {}, []
    kv = {k.replace("muse-glimmer.", "museglimmer."): v for k, v in src.metadata.items()}
    name = a.name or src.path.stem
    kv.update({"general.architecture": "museglimmer", "general.name": name,
               "tokenizer.ggml.pre": "museglimmer", "museglimmer.attention.post_norm_epsilon": 1e-8,
               "museglimmer.output_multiplier": kv["museglimmer.logit_scale"],
               "museglimmer.image_token_id": -1, "museglimmer.gguf_native": 1,
               "museglimmer.vocab_size": len(kv["tokenizer.ggml.tokens"])})
    h = kv["museglimmer.embedding_length"]
    if h != 6656 or kv["museglimmer.block_count"] != 52 or kv["museglimmer.vocab_size"] != 202048:
        raise ValueError("expected the 30B Muse Glimmer 1.5 geometry")

    if (kv["museglimmer.feed_forward_length"] != 19968 or kv["museglimmer.attention.head_count"] != 32
            or kv["museglimmer.attention.head_count_kv"] != 2 or kv["museglimmer.attention.key_length"] != 128
            or kv["museglimmer.attention.value_length"] != 128 or kv["museglimmer.attention.sliding_window"] != 2048
            or kv["museglimmer.attention.sliding_window_pattern"] != [True, True, True, False] * 13):
        raise ValueError("unsupported Muse Glimmer attention geometry")

    def add(key, typ, shape, part):
        if key in table:
            raise ValueError(f"duplicate tensor {key}")
        table[key] = dict(type_id=typ, type=GGML_TYPES[typ], shape=shape,
                          bytes=part.size if isinstance(part, Stream) else part[2])
        parts.append(part)

    def data(f, t):
        size = t.expected_bytes()
        off = f.data_start + t.offset
        if not size or off + size > f.path.stat().st_size:
            raise ValueError(f"invalid range for {t.name}")
        return (f.path, off, size)

    q_scale = None
    for t in src.tensors:
        part = data(src, t)
        if t.name.endswith(("attn_q_norm.weight", "attn_k_norm.weight")):
            if t.type_id != 0 or t.elements != 128:
                raise ValueError(f"invalid Q/K norm {t.name}")
            v = np.memmap(part[0], mode="r", dtype="<f4", offset=part[1], shape=t.elements)
            if q_scale is None and t.name.endswith("attn_q_norm.weight"):
                q_scale = float(v[0])
            if not np.all(v == (1 if "attn_k_norm" in t.name else q_scale)):
                raise ValueError(f"unexpected Q/K scale {t.name}")
            continue
        if t.name.endswith(("attn_q.weight", "attn_k.weight")):
            part = Stream(part[2], rotary_chunks(part, t.shape[1]))
        add(t.name, t.type_id, shapes[t.name], part)
    if not q_scale or not np.isfinite(q_scale) or q_scale < 0:
        raise ValueError("no query scale")
    kv["museglimmer.attention.q_scale"] = q_scale

    if a.drafter:
        draft = GGUFFile(a.drafter)
        draft_shapes = check_tensors(draft, draft=True)
        md = draft.metadata
        if (md["general.architecture"] != "dflash" or md["dflash.target_layers"] != [2, 14, 26, 38, 50]
                or md["tokenizer.ggml.tokens"] != kv["tokenizer.ggml.tokens"]):
            raise ValueError("incompatible DFlash target layers or vocabulary")
        d = {k[7:]: v for k, v in md.items() if k.startswith("dflash.")}
        if (d["block_count"], d["block_size"], d["embedding_length"], d["feed_forward_length"],
                d["attention.head_count"], d["attention.head_count_kv"], d["attention.key_length"],
                d["attention.value_length"], d["conv_kernel_size"], d["conv_group_size"],
                d["selector_rank"], d["selector_top_k"], d["attention.sliding_window"]) != (
                5, 16, h, 19968, 32, 8, 128, 128, 2, 16, 256, 16, 2048):
            raise ValueError("unsupported DFlash geometry")
        d.update(mask_token_id=md["tokenizer.ggml.mask_token_id"], target_layers=[i - 1 for i in d["target_layers"]],
                 conv_kernel=d["conv_kernel_size"], conv_group=d["conv_group_size"], sliding_window=d["attention.sliding_window"])
        kv.update({"museglimmer.dflash." + k: v for k, v in d.items()})
        aliases = {"selector_hidden.weight": "selector.hidden.weight", "selector_predecessor.weight": "selector.pred",
                   "selector_successor.weight": "selector.succ", "enc.output_norm.weight": "hidden_norm.weight",
                   "output_norm.weight": "norm.weight"}
        for t in draft.tensors:
            part = data(draft, t)
            if t.name == "fc.weight":
                if t.type_id != 12 or t.shape[:2] != [5 * h, h]:
                    raise ValueError("expected five Q4_K feature projections")
                for j, block in enumerate(feature_blocks(part, h)):
                    add(f"dflash.fc.{j}.weight", 12, [h, h], block)
                continue
            key = aliases.get(t.name, t.name).replace("ffn_norm.", "post_attention_norm.")
            key = key.replace("_conv_proj.weight", "_conv.weight").replace("_conv_base", "_conv.base")
            add("dflash." + key, t.type_id, draft_shapes[t.name], part)
    if a.dry_run:
        print(f"payload: {sum(t['bytes'] for t in table.values()) / 2**30:.3f} GiB")
        return
    if a.verify:
        with tempfile.TemporaryDirectory() as tmp:
            tokenizer.extract_metadata(kv, Path(tmp))
            verify(a.verify, table, parts, kv, (Path(tmp) / "tokenizer").iterdir())
        return
    out = Path(a.out)
    if out.resolve() in {Path(p).resolve() for p in [*a.gguf, a.drafter] if p}:
        raise ValueError("output must be different from input")
    partial, w = S.stage_pack(out)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tokenizer.extract_metadata(kv, Path(tmp))
            for f in sorted((Path(tmp) / "tokenizer").iterdir()):
                if f.is_file():
                    w.add_file("tokenizer/" + f.name, str(f))
        offsets = w.add_parts("gguf", parts)
        for t, off in zip(table.values(), offsets):
            t["offset"] = off
        meta = dict(format="basalt", version=2, name=name, arch="museglimmer", gguf_kv=kv, tensors=table,
                    converter={"tool": "tools/convert/museglimmer_gguf.py"})
        w.add_bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode())
        w.close()
    except BaseException:
        w.f.close()
        partial.unlink(missing_ok=True)
        raise
    S.publish_pack(partial, out, a.force)
    print(f"{len(parts)} tensors, {out.stat().st_size / 2**30:.3f} GiB -> {out}")


def convert(a, ap):
    try:
        build(a)
    except (KeyError, ValueError, OSError, S.ConvertError) as exc:
        ap.error(str(exc))
