"""A qwen35moe pack from a clover_moe BF16 checkpoint (a block-diffusion model on the Qwen3.5 hybrid stack).

The transformer, GDN and MoE layout is qwen3_5_moe's; what differs:
  - the config's fields sit at the top level (no text_config) and the layers under "model.layers."
  - no vision tower and no next-token block
  - the draft pass's tensors (conv_right_weight, bd_softmax_*), in files of their own: with them in the checkpoint folder the
    pack drafts for itself (kernels/block_draft.hpp), without them it decodes plainly
"""
from __future__ import annotations

import pathlib
import tempfile
import time
import multiprocessing

import checkpoint as C
import checkpoint_qwen35 as Q
import checkpoint_qwen35moe as M
import model_sections as S

DIFFUSION_SUFFIXES = (
    ".linear_attn.conv_right_weight",
    ".linear_attn.bd_softmax_history_bias",
    ".linear_attn.bd_softmax_history_c",
    ".linear_attn.bd_softmax_logit_scale",
)

# the draft pass's tensors (kernels/block_draft.hpp)
DIFFUSION_RULES = {
    "linear_attn.conv_right_weight": ("ssm_bd_conv_right.weight", "F32", "gconv"),
    "linear_attn.bd_softmax_logit_scale": ("ssm_bd_logit_scale", "F32", "heads"),
    "linear_attn.bd_softmax_history_bias": ("ssm_bd_history_bias", "F32", "heads"),
    "linear_attn.bd_softmax_history_c": ("ssm_bd_history_c", "F32", "heads"),
}

CLOVER_GLOBAL = {
    "model.embed_tokens.weight": ("token_embd.weight", "BF16", "id"),
    "model.norm.weight": ("output_norm.weight", "F32", "norm"),
    "lm_head.weight": ("output.weight", "FP4", "id"),
}


class CloverCheckpoint(C.Checkpoint):
    """Adapter presenting a text-only clover_moe checkpoint with qwen3_5_moe key names."""

    def __init__(self, path):
        super().__init__(path)
        # Re-key model.layers.* -> model.language_model.layers.* and drop diffusion-only tensors.
        new_t = {}
        new_order = []
        for k in self.order:
            nk = k
            if k.startswith("model.layers."):
                nk = "model.language_model." + k[len("model."):]
            elif k == "model.embed_tokens.weight":
                nk = "model.language_model.embed_tokens.weight"
            elif k == "model.norm.weight":
                nk = "model.language_model.norm.weight"
            new_t[nk] = self.t[k]
            new_order.append(nk)
        self.t = new_t
        self.order = new_order
        # Top-level config acts as text_config; label as qwen3_5_moe_text for MoePlan validation.
        tc = dict(self.config)
        tc["model_type"] = "qwen3_5_moe_text"
        tc.setdefault("rope_parameters", self.config.get("rope_parameters", {}))
        self.text = tc
        self.config.setdefault("image_token_id", 248056)
        self.config.setdefault("video_token_id", 248057)
        self.config.setdefault("vision_start_token_id", 248053)


class CloverMoePlan(M.MoePlan):
    TEXT_TYPE = "qwen3_5_moe_text"
    GLOBALS = {k: v for k, v in Q.GLOBAL.items() if not k.startswith("mtp.")}

    def __init__(self, ck, head=None):
        self.diffusion = any(k.endswith(DIFFUSION_SUFFIXES) for k in ck.t)
        if self.diffusion:
            self.RULES = {**M.MOE_RULES, **DIFFUSION_RULES}
        super().__init__(ck, head)

    def make_kv(self, name):
        import json
        tj = json.loads((self.ck.dir / "tokenizer.json").read_text(encoding="utf-8"))
        split = [p.get("pattern", {}).get("Regex") for p in tj["pre_tokenizer"]["pretokenizers"] if p.get("type") == "Split"][0]
        tc = self.ck.text
        kv = Q.model_kv(self.ck, name, M.ARCH, split=split)
        g = self.ck.dir / "generation_config.json"
        if g.is_file() and json.loads(g.read_text(encoding="utf-8")).get("do_sample") is False:
            kv["general.sampling.temp"] = 0.0     # greedy, whatever temperature the file also names
        A = M.ARCH + "."
        kv.pop(A + "feed_forward_length", None)
        kv.update({
            A + "expert_count": self.n_expert,
            A + "expert_used_count": int(tc["num_experts_per_tok"]),
            A + "expert_feed_forward_length": self.ff,
            A + "expert_shared_feed_forward_length": int(tc["shared_expert_intermediate_size"]),
        })
        if sum(kv.get(A + "rope.dimension_sections", [0, 0, 0, 0])[:3]) == 0:
            rot = int(kv[A + "rope.dimension_count"])
            kv[A + "rope.dimension_sections"] = [rot // 2, 0, 0, 0]
        if self.diffusion:
            kv["qwen35.block_draft.mask_token_id"] = int(tc["mask_token_id"])
            kv["qwen35.block_draft.coreset_top_p"] = float(tc["moe_block_coreset_top_p"]) if tc.get("moe_block_coreset_enabled") else 0.0
        return kv


def build(a, Job, fingerprint, die) -> None:
    import tokenizer
    out = pathlib.Path(a.out)
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    try:
        ck = CloverCheckpoint(a.checkpoint)
        plan = CloverMoePlan(ck, getattr(a, "head", None))
        name = a.name or "Clover-35B-A3B-Preview NVFP4"
        kv = plan.make_kv(name)
    except S.ConvertError as e:
        die(str(e))
    partial, w = S.stage_pack(out)
    job = Job(w)
    ok = False
    try:
        with tempfile.TemporaryDirectory() as tmp, multiprocessing.Pool(a.workers) as pool:
            tokenizer.extract_metadata(kv, pathlib.Path(tmp))
            print("writing sections:", flush=True)
            for p in sorted(q for q in (pathlib.Path(tmp) / "tokenizer").iterdir() if q.is_file()):
                job.file(f"tokenizer/{p.name}", p)
            t = time.time()
            parts, names, scale_n = [], [], {}
            for n, info in plan.tensors.items():
                if info.type_name in ("Q8_0", "NVFP4_PLANES", "F8_E4M3"):
                    parts.append(Q.Stream(info.expected_bytes(), plan.chunks(n, pool)))
                else:
                    parts.append(plan.float_bytes(n))
                names.append(n)
                if info.type_name in ("NVFP4_PLANES", "F8_E4M3"):
                    sv = plan.scale_value(n)
                    parts.append(sv.tobytes())
                    names.append(n[:-len(".weight")] + ".scale")
                    scale_n[names[-1]] = sv.size
            offs = w.add_parts("gguf", parts, Q.TENSOR_ALIGN)
            job._report("gguf", w.entries[-1][2], time.time() - t)
            extra = plan.write_sections(job, w, pool)
            tens = {}
            for n, off in zip(names, offs):
                if n in plan.tensors:
                    t_ = plan.tensors[n]
                    tens[n] = {"type": t_.type_name, "type_id": t_.type_id, "shape": [int(d) for d in t_.ne],
                               "bytes": t_.expected_bytes(), "offset": off}
                else:
                    tens[n] = {"type": "F32", "type_id": 0, "shape": [scale_n[n]], "bytes": 4 * scale_n[n], "offset": off}
            meta = {
                "format": "basalt", "version": 2, "name": name, "arch": plan.ARCH,
                "converter": {"tool": "tools/convert/convert.py"},
                "sources": [{"path": p.name, "size": p.stat().st_size,
                             "fingerprint_sha256_first_last_64mib_and_size": fingerprint(p)} for p in ck.shards],
                "gguf_kv": kv,
                "tensors": tens,
                **extra,
            }
            import json
            job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    finally:
        if not ok:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
    S.publish_pack(partial, out, a.force)
    print(f"done: {len(job.rows)} sections, {out.stat().st_size / (1 << 30):.3f} GiB, {time.time() - job.t0:.1f} s -> {out}", flush=True)
