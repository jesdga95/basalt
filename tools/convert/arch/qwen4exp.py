"""Flash-Next (and any architecture without its own entry)."""
from __future__ import annotations

import dataclasses
import re
from pathlib import Path

from . import Arch, gguf_stem, register

LICENSE_TEXT = (Path(__file__).resolve().parent.parent / "qwen-community-license-1.0.txt").read_text(encoding="utf-8")
# Qwen's LICENSE file of Qwen/Qwen4-35B-A3B
APACHE_TEXT = (Path(__file__).resolve().parent.parent / "qwen4-apache-2.0.txt").read_text(encoding="utf-8")
QWEN4_35B_WIDTH = 2048   # embedding_length of Qwen4-35B-A3B, the Apache-2.0 model of this architecture

# float form the engine reads each dense tensor in; other forms are converted and recorded in meta.conversions:
#   F32 -> BF16 when exactly BF16 (low 16 bits zero)              exact, by default
#   other F32, F16 or quantized -> BF16                           rounds (nearest-even): only with --compat-bf16
#   F32 -> F16 (ple_conv1d)                                       index kind 3, narrowed by the loader
#   F16 / BF16 -> F32                                             exact widening
# tensors not listed are written as stored (floats) or served from the `gguf` section (quantized)
FORM = {
    "ffn_gate_inp.weight": "BF16", "ffn_gate_inp_shexp.weight": "BF16",
    "hc_attn_down.weight": "BF16", "hc_attn_up.weight": "BF16", "hc_attn_inject.weight": "BF16",
    "hc_ffn_down.weight": "BF16", "hc_ffn_up.weight": "BF16", "hc_ffn_inject.weight": "BF16",
    "output_hc_down.weight": "BF16", "output_hc_up.weight": "BF16",
    "indexer.k_proj.weight": "BF16", "indexer.q_proj.weight": "BF16",
    "ssm_alpha.weight": "BF16", "ssm_beta.weight": "BF16",
    "ple_key.weight": "BF16", "ple_value.weight": "BF16", "ple_conv1d.weight": "F16",
    "attn_q_norm.weight": "F32", "attn_k_norm.weight": "F32", "hc_attn_norm.weight": "F32",
    "hc_ffn_norm.weight": "F32", "output_hc_norm.weight": "F32", "indexer.q_norm.weight": "F32",
    "indexer.k_norm.weight": "F32", "ple_norm_conv.weight": "F32", "ple_norm_key.weight": "F32",
    "ple_norm_query.weight": "F32", "ssm_a": "F32", "ssm_conv1d.weight": "F32", "ssm_dt.bias": "F32",
    "ssm_norm.weight": "F32",
}
# PLE key encodings the engine reads natively; other quantized keys need --compat-bf16
NATIVE_PLE_KEY = {"Q2_0", "Q8_0"}
# The trunk's native dense matrices: the engine's decode path reads them from `gguf` only as quantized blocks.
NATIVE_DENSE = re.compile(r"blk\.\d+\.(attn_qkv|attn_gate|ssm_out|attn_q|attn_k|attn_v|attn_output|"
                          r"ffn_gate_shexp|ffn_up_shexp|ffn_down_shexp)\.weight")
FLOAT_SOURCE = ("F32", "F16", "BF16")


class Qwen4Exp(Arch):
    name = "qwen4exp"
    form_table = FORM
    # the PLE table comes from the `gguf` section, never the dense pool
    not_in_dense = frozenset({"per_layer_token_embd.weight"})
    sampling_kv = {"general.sampling.temp": 1.0, "general.sampling.top_p": 0.95, "general.sampling.top_k": 20}

    def mtp_layers(self, kv):
        n = int(kv.get("qwen4exp.block_count", 0))
        k = int(kv.get("qwen4exp.nextn_predict_layers", 0))
        return list(range(n - k, n)) if k else []

    def gguf_mtp(self, model, kv, compat_bf16):
        """The engine's mtp sections from the GGUF's next-n block, when it is the last block and it is alone."""
        ids = self.mtp_layers(kv)
        if not ids:
            return None
        if len(ids) != 1 or ids[0] != int(kv.get("qwen4exp.block_count", 0)) - 1:
            from model_sections import ConvertError
            raise ConvertError(f"the GGUF has {len(ids)} next-n layers; the engine's MTP sections take exactly one, "
                               "as the last block")
        from qwen4_gguf_mtp import Qwen4GgufMtp
        return Qwen4GgufMtp(model, compat_bf16)

    def requant_gguf(self, name, tensor):
        """A float attention/GDN/shared-expert projection becomes Q8_0 in `gguf`: the engine's native dense path uploads
        only quantized matrices, so a BF16 source tensor would leave it with nothing to serve. Quantized sources keep
        their type (the pack serves them from `gguf` as they are)."""
        if NATIVE_DENSE.fullmatch(name) is None or tensor.type_name not in FLOAT_SOURCE:
            return None
        ne0 = int(tensor.shape[0])
        if ne0 % 32:
            if ne0 < 32:
                # narrower than one Q8_0 block: not a native dense matrix at all, so the dense pool keeps it
                return None
            from model_sections import ConvertError
            raise ConvertError(f"{name}: a row of {ne0} values is not whole Q8_0 blocks of 32, so it cannot be a "
                               "native dense matrix")
        return "Q8_0"

    def pack_kv(self, kv):
        """The trunk's metadata: the next-n block leaves block_count, and every per-layer list loses its row."""
        n = int(kv.get("qwen4exp.block_count", 0))
        k = int(kv.get("qwen4exp.nextn_predict_layers", 0))
        if not k or k >= n:
            return kv
        trunk = n - k
        out = dict(kv)
        out["qwen4exp.block_count"] = trunk
        for key, value in kv.items():
            if key.startswith("qwen4exp.") and isinstance(value, list) and len(value) == n:
                out[key] = value[:trunk]
        return out

    def verify_gguf_mtp(self, src, pack, meta, bad, workers=16):
        if not str((meta.get("mtp") or {}).get("from", "")).startswith("gguf"):
            return set()
        from qwen4_gguf_mtp import verify_gguf_mtp
        return verify_gguf_mtp(src, pack, meta, bad, workers)

    def default_draft_vocab(self, n_vocab):
        from convert import qwen4_draft_vocab
        return qwen4_draft_vocab(n_vocab)

    def native(self, name, type_name):
        return self.form_of(name) is None or (re.fullmatch(r"blk\.\d+\.ple_key\.weight", name) is not None and type_name in NATIVE_PLE_KEY)

    def check_ple_table(self, kv, shape):
        """A `--ple-gguf` table must fit the model: rows of n_embd/16 values (whole 32-value blocks), and at least the
        rows the PLE heads address. Only a GGUF with the PLE metadata is checked."""
        ples = kv.get("qwen4exp.ple.layers")
        offsets, sizes = kv.get("qwen4exp.ple.head_offsets"), kv.get("qwen4exp.ple.head_vocab_sizes")
        if not ples and not offsets:
            return
        from model_sections import ConvertError
        n_embd = int(kv.get("qwen4exp.embedding_length") or 0)
        if n_embd and int(shape[0]) * 16 != n_embd:
            raise ConvertError(f"the PLE table has rows of {int(shape[0])} values; qwen4exp.embedding_length {n_embd} "
                               f"needs {n_embd // 16}")
        if not offsets or not sizes:
            return
        if len(offsets) != len(sizes):
            raise ConvertError(f"qwen4exp.ple.head_offsets has {len(offsets)} values, head_vocab_sizes {len(sizes)}")
        need = max(int(o) + int(s) for o, s in zip(offsets, sizes))
        if int(shape[1]) < need:
            raise ConvertError(f"the PLE table has {int(shape[1])} rows; the heads address {need}")

    def split_source(self, model, kv, drop_nextn=True):
        """llama.cpp's converter writes the matmuls that read one input as one weight [a | b] (rows of a, then rows of b) when the
        checkpoint is not pre-quantized: `attn_qkv_gate`, `ssm_beta_alpha`, `hc_attn_down_inject`, `hc_ffn_down_inject`. The pack
        keeps them apart as Flash-Next's GGUFs did: each half is the rows of the merged tensor, a view of the same bytes.
        `drop_nextn`: a base pack supplies the drafter, so the GGUF's next-n blocks are left out first; keeping them lets
        `gguf_mtp` build the engine's MTP sections from the last one."""
        if drop_nextn:
            kv = self.drop_nextn(model, kv)
        S = int(kv.get("qwen4exp.ssm.state_size", 0))
        k_heads, v_heads = int(kv.get("qwen4exp.ssm.group_count", 0)), int(kv.get("qwen4exp.ssm.time_step_rank", 0))
        lowrank, hc = int(kv.get("qwen4exp.hyper_connection.low_rank", 0)), int(kv.get("qwen4exp.hyper_connection.count", 0))
        halves = {"attn_qkv_gate": (("attn_qkv", 2 * k_heads * S + v_heads * S), ("attn_gate", v_heads * S)),
                  "ssm_beta_alpha": (("ssm_beta", v_heads), ("ssm_alpha", v_heads)),
                  "hc_attn_down_inject": (("hc_attn_down", lowrank), ("hc_attn_inject", hc)),
                  "hc_ffn_down_inject": (("hc_ffn_down", lowrank), ("hc_ffn_inject", hc))}
        where = {}
        for name, (g, t, p) in model.where.items():
            m = re.fullmatch(r"(blk\.\d+\.)(attn_qkv_gate|ssm_beta_alpha|hc_attn_down_inject|hc_ffn_down_inject)\.weight", name)
            if m is None:
                where[name] = (g, t, p)
                continue
            from model_sections import ConvertError
            rows = t.shape[1] if len(t.shape) == 2 else 0
            parts = halves[m.group(2)]
            if rows != sum(r for _, r in parts) or t.expected_bytes() is None or t.expected_bytes() % rows:
                raise ConvertError(f"{name}: [{', '.join(str(d) for d in t.shape)}] does not hold {parts[0][1]} + {parts[1][1]} rows "
                                   f"(check the ssm, hyper_connection keys)")
            row_bytes = t.expected_bytes() // rows
            at = 0
            for part, n in parts:
                where[m.group(1) + part + ".weight"] = (g, dataclasses.replace(
                    t, name=m.group(1) + part + ".weight", shape=[t.shape[0], n], offset=t.offset + at * row_bytes), p)
                at += n
        model.where.clear()
        model.where.update(where)

    @staticmethod
    def drop_nextn(model, kv):
        """Some llama.cpp Qwen4 GGUFs (Unsloth's, bartowski's) store the next-n draft layer as the last `nextn_predict_layers`
        blocks (block_count 41 for Qwen4-35B-A3B, `blk.40.nextn.*` beside an ordinary block's tensors). The engine reads no
        drafter from a qwen4exp GGUF's blocks: kept, the layer would become one more main layer. So its tensors leave the source,
        and the metadata reads as the GGUF without them (llama.cpp's own split of the same model: block_count 40, no
        nextn_predict_layers, the per-layer arrays one entry shorter); the drafter comes from --sections-from or there is none.
        Returns the metadata as the rest of the conversion reads it."""
        k, n = int(kv.get("qwen4exp.nextn_predict_layers", 0) or 0), int(kv.get("qwen4exp.block_count", 0) or 0)
        if k <= 0:
            return kv
        from model_sections import ConvertError
        if k >= n:
            raise ConvertError(f"qwen4exp.nextn_predict_layers {k} leaves no main layer of block_count {n}")
        drop = set(range(n - k, n))
        layer = lambda name: int(m.group(1)) if (m := re.match(r"blk\.(\d+)\.", name)) else None
        for L in sorted(drop):
            if not any(name.startswith(f"blk.{L}.nextn.") for name in model.where):
                raise ConvertError(f"blk.{L} is a next-n layer by qwen4exp.nextn_predict_layers but has no blk.{L}.nextn.* tensors")
        gone = [name for name in model.where if layer(name) in drop]
        for name in gone:
            del model.where[name]

        def trimmed(md):
            out = {}
            for key, v in md.items():
                if key == "qwen4exp.nextn_predict_layers":
                    continue
                if key == "qwen4exp.block_count":
                    v = n - k
                elif key.startswith("qwen4exp.") and isinstance(v, list) and len(v) == n:
                    v = v[:n - k]
                out[key] = v
            return out
        # the shards' own metadata, which the tensor table and the pack's gguf_kv are read from
        for g in getattr(model, "files", ()):
            new = trimmed(g.metadata)
            g.metadata.clear()
            g.metadata.update(new)
        print(f"note: blocks {', '.join(f'blk.{L}' for L in sorted(drop))} are the GGUF's next-n draft layer ({len(gone)} tensors): "
              f"left out; the pack has {n - k} layers and takes its drafter from --sections-from, if given", flush=True)
        return trimmed(kv)

    def license(self, kv):
        """The model's license, with its full text (the license requires it in every copy)."""
        declared = str(kv.get("general.license", "")).lower()
        if declared == "apache-2.0" or (not declared and kv.get("qwen4exp.embedding_length") == QWEN4_35B_WIDTH):
            lic = {"name": "Apache License 2.0", "text": APACHE_TEXT}
        else:
            lic = {"name": "Qwen Community License 1.0", "text": LICENSE_TEXT}
        if kv.get("general.quantized_by"):
            lic["quantized_by"] = kv["general.quantized_by"]
        return lic

    def default_name(self, first_gguf, kv, sections_from=False):
        tag = re.search(r"flash-next[-.](.+)$", gguf_stem(first_gguf), re.I)
        # the quant comes from the file name; without a tag the name carries none rather than a guessed one
        return f"Qwen3.8-Flash-Next {tag.group(1)}" if tag else "Qwen3.8-Flash-Next"


register(Qwen4Exp())
