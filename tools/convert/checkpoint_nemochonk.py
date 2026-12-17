"""Pack the Nano preview decoder, three-step MTP drafter and optional Pixtral tower."""
import base64
import json
import math
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import model_sections as sections
import tiktoken_tokenizer as tt
import tokenizer

PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
EXPERT_BYTES = 2 * 768 * 4096 * 17 // 32
ROUTED = [i - 1 for i, t in enumerate(PATTERN) if t == "E"]


def check(ok, message):
    if not ok:
        raise SystemExit("convert: " + message)


def vocabulary(folder):
    tek = json.loads((folder / "tekken.json").read_bytes())
    ranks = {base64.b64decode(v["token_bytes"]): v["rank"] for v in tek["vocab"]}
    special = [s["token_str"] for s in sorted(tek["special_tokens"], key=lambda s: s["rank"])]
    tokens = special + [tt.spell(b) for b in sorted(ranks, key=ranks.get)]
    check(tek["config"]["version"] == "v15" and len(special) == 1000 and len(tokens) == 262144,
          "expected a Tekken v15 vocabulary with 262144 tokens")
    return {"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "tekken-v15",
            "tokenizer.ggml.tokens": tokens, "tokenizer.ggml.token_type": [3]*len(special) + [1]*len(ranks),
            "tokenizer.ggml.merges": tt.merges(ranks), "tokenizer.ggml.bos_token_id": 1,
            "tokenizer.ggml.eos_token_id": 2, "tokenizer.ggml.padding_token_id": 11,
            "tokenizer.ggml.add_bos_token": False}


def tensors(folder):
    entries = {}
    for p in sorted(folder.glob("consolidated*.safetensors")):
        with p.open("rb") as f:
            n = int.from_bytes(f.read(8), "little")
            check(0 < n <= 100_000_000, f"{p.name}: invalid safetensors header size")
            header = json.loads(f.read(n))
        payload = p.stat().st_size - n - 8
        for name, spec in header.items():
            if name == "__metadata__":
                continue
            begin, end = spec["data_offsets"]
            check(0 <= begin <= end <= payload and name not in entries, f"invalid tensor {name}")
            entries[name] = (p, 8+n+begin, end-begin, spec["dtype"], spec["shape"])
    return entries


def expert_chunks(entries, layers):
    with ExitStack() as stack:
        files = {p: stack.enter_context(p.open("rb")) for p in {v[0] for v in entries.values()}}
        for prefix in layers:
            print(f"Packing {prefix} (512 MXFP4 experts)", flush=True)
            for e in range(512):
                for mat, rows, cols in (("w1",4096,768), ("w2",768,4096)):
                    for suffix, divisor in (("weight",2), ("weight_scale",32)):
                        key = f"{prefix}.experts.{e}.{mat}.{suffix}"
                        path, off, size, dtype, shape = entries[key]
                        check(shape == [rows, cols//divisor] and dtype == "U8" and size == rows*cols//divisor, key)
                        f = files[path]
                        f.seek(off)
                        buf = f.read(size)
                        check(len(buf) == size, f"short read in {key}")
                        yield buf


def build(args):
    folder, out = Path(args.checkpoint), Path(args.out)
    check(args.force or not out.exists(), f"{out} exists")
    cfg = json.loads((folder / "params.json").read_bytes())
    check(cfg.get("hybrid_layer_pattern") == PATTERN and cfg["dim"] == 3072 and cfg["vocab_size"] == 262144
          and cfg["moe"]["num_experts"] == 512 and cfg["gdp"]["num_householder"] == 3,
          "expected the NemoChonk Nano 95B MXFP4 preview")
    entries = tensors(folder)
    mtp = cfg.get("mtp") or {}
    check(mtp.get("n_layers") == 1 and mtp.get("depth") == 3 and mtp.get("norm_strategy") == "megatron"
          and mtp.get("is_moe") and mtp.get("shortcut_moe") and mtp.get("dsa", {}).get("topk") == 2048,
          "expected Nano preview MTP geometry")
    name = args.name or "NemoChonk-Nano-95B-A7B"
    kv = {"general.architecture":"nemochonk", "general.name":name, "nemochonk.block_count":72,
          "nemochonk.embedding_length":3072, "nemochonk.expert_count":512, "nemochonk.expert_used_count":10,
          "nemochonk.context_length":1048576, "nemochonk.pattern":PATTERN, "nemochonk.mtp_depth":3,
          "general.sampling.temp":1.0, "general.sampling.top_p":1.0, "general.sampling.min_p":0.005,
          "nemochonk.expert_layout":"e2m1-paired-e8m0-v1", **vocabulary(folder)}
    partial, w = sections.stage_pack(out)
    try:
        with TemporaryDirectory() as d:
            tokenizer.extract_metadata(kv, Path(d))
            for p in sorted((Path(d)/"tokenizer").iterdir()):
                w.add_file("tokenizer/" + p.name, str(p))
        dense = {k:v for k,v in entries.items() if k in ("tok_embeddings.weight", "norm.weight",
                 "wide_residual_readout.read_logit", "output.weight") or
                 (k.startswith(("layers.", "mtp_")) and ".experts." not in k and not k.endswith("qscale_weight"))}
        print("Packing the BF16 trunk and FP32 router biases", flush=True)
        offsets = w.add_parts("gguf", [v[:3] for v in dense.values()])
        meta = {}
        for (k, (_, _, size, dtype, shape)), off in zip(dense.items(), offsets):
            check(size == math.prod(shape) * {"BF16":2, "F32":4}[dtype], k)
            meta[k] = {"shape":shape[::-1], "type":dtype, "type_id":{"BF16":30,"F32":0}[dtype],
                       "bytes":size, "offset":off}
        total = w.add_chunks("experts", expert_chunks(entries, [f"layers.{i}" for i in ROUTED]))
        check(total == len(ROUTED)*512*EXPERT_BYTES, "invalid expert length")
        layout = "".join(f"{i} 39 39 {j*512*EXPERT_BYTES} {EXPERT_BYTES}\n" for j,i in enumerate(ROUTED))
        w.add_bytes("experts.layout", layout.encode())
        total = w.add_chunks("mtp/experts", expert_chunks(entries, ["mtp_layers.0"]))
        check(total == 512*EXPERT_BYTES, "invalid MTP expert length")
        if not args.no_vision:
            from nemochonk_vision import add_vision
            print("Packing the BF16 Pixtral encoder and projector", flush=True)
            add_vision(w, entries)
        pack = {"format":"basalt", "version":2, "name":name, "arch":"nemochonk", "gguf_kv":kv,
                "tensors":meta, "hf_config":cfg,
                "license":{"name":"Mistral 5 Ecosystem Open-Weight License"}}
        if not args.no_vision:
            pack["vision"] = {"projector":"pixtral", "encoder":"nemochonk"}
        w.add_bytes("meta", json.dumps(pack, ensure_ascii=False, separators=(",",":")).encode())
        w.close()
        sections.publish_pack(partial, out, args.force)
    finally:
        w.f.close()
        partial.unlink(missing_ok=True)
    print(f"Packed {out} ({out.stat().st_size/2**30:.2f} GiB)", flush=True)
