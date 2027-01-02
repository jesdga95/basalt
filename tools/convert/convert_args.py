"""Converter options and validation shared by the conversion paths."""
import argparse
import json
import sys
from pathlib import Path

import qwen4moe_spec as Q4
from model_file import ModelWriter


def checkpoint_model_type(d: Path) -> str | None:
    """The `model_type` of a checkpoint directory's config.json (None when it has none)."""
    cfg = d / "config.json"
    if not cfg.is_file():
        return None
    return json.loads(cfg.read_text(encoding="utf-8")).get("model_type")


def check_replace_dspark(a, ap) -> None:
    if not a.replace_dspark:
        return
    # In-place replacement accepts only these options, even if an extra option repeats its default.
    allowed = {"--replace-dspark", "--dspark", "--into", "--undo-dir"}
    extra = any(arg.startswith("--") and arg.partition("=")[0] not in allowed for arg in sys.argv[1:])
    if extra or not (a.into and a.undo_dir and a.dspark):
        ap.error("--replace-dspark takes --dspark, --into and --undo-dir, and nothing else")


def parse_args(description):
    ap = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sections-from", metavar="PACK.basalt",
                    help="with --checkpoint or --gguf: the drafter and vision projector come from this .basalt; everything "
                         "else from the checkpoint or the GGUF")
    ap.add_argument("--gguf", action="append", metavar="FILE",
                    help="the model's GGUF: shard 1 of a split model (the others are found beside it), or repeat per shard")
    ap.add_argument("--mmproj", help="vision projector GGUF (required unless --no-vision)")
    ap.add_argument("--hf-dir", metavar="DIR", help="hy_v4_flash: checkpoint directory (with --dfly --into: BF16 drafter config)")
    ap.add_argument("--verify", metavar="PACK.basalt", help="read PACK back against its source --gguf and report; writes nothing")
    ap.add_argument("--dspark", metavar="FILE|DIR", help="deepseek41: DSpark GGUF or (with --gguf) the matching release directory")
    ap.add_argument("--dfly", metavar="FILE", help="hy4flash: the DFly2 drafter's safetensors (model.dfly_layers.*), stored whole as dfly")
    ap.add_argument("--experts-mxfp8", metavar="LAYERS",
                    help="the layers (e.g. 0,5,10-12) whose routed experts are MXFP8, rounded once from BF16: with a gemma4 "
                         "--checkpoint (the others NVFP4), or with --splice PACK, a qwen4exp BF16 --checkpoint DIR and --out "
                         "(the others keep PACK's experts)")
    ap.add_argument("--nvfp4", action="store_true", help="Hy4 BF16 GGUF: use NVFP4 routed experts (Hy4.1 defaults to Q6_K and Q5_K, needs --hf-dir)")
    ap.add_argument("--experts-q5k", metavar="LAYERS", help="Hy4.1 BF16 GGUF: Q5_K, not Q6_K, routed experts in these layers (default 1-16,34-41; none: all Q6_K)")
    ap.add_argument("--dense-q6k", action="store_true", help="with --nvfp4: the attention, shared-expert and dense FFN projections as Q6_K")
    ap.add_argument("--into", metavar="PACK.basalt", help="with --dspark, --dfly, --drafter or --dmtp: add it to this pack, whose other sections stay as they are")
    ap.add_argument("--undo-dir", metavar="DIR", help="with --into: a new directory for what --roll-back restores")
    ap.add_argument("--roll-back", action="store_true", help="with --into and --undo-dir: restore the pack as it was")
    ap.add_argument("--replace-dspark", action="store_true",
                    help="with --dspark, --into and --undo-dir: replace the existing dspark/gguf section in a deepseek41 pack")
    ap.add_argument("--out", help="the .basalt file to write")
    ap.add_argument("--max-part-gb", type=float, default=480, metavar="GB",
                    help="largest file of a pack, in GB of 10^9 bytes (default 480; Hugging Face takes 500): a pack over it "
                         "is cut at section boundaries into NAME-01.basalt, NAME-02.basalt, ...; one section over it is an error")
    ap.add_argument("--mtp-source", metavar="DIR", help="the drafter's BF16 tensors written by tools/convert/mtp_fetch.py fetch")
    ap.add_argument("--mtp-dense", metavar="FILE", help="a tuned (self-distilled) mtp/dense section to embed (needs --mtp-source)")
    ap.add_argument("--draft-vocab", metavar="FILE", help="int32 token ids the draft head may propose (needs --mtp-source)")
    ap.add_argument("--name")
    ap.add_argument("--compat-bf16", action="store_true",
                    help="convert small projections stored in another form to BF16 (rounds)")
    ap.add_argument("--no-vision", action="store_true")
    ap.add_argument("--no-checkpoint-mtp", action="store_true",
                    help="omit the embedded draft layer from a standalone Qwen4 MoE checkpoint")
    ap.add_argument("--expert-stats", metavar="STATS.npz",
                    help="round each routed expert to NVFP4 against its inputs' statistics (tools/convert/"
                         "qwen4_expert_stats.py; see checkpoint.expert_stats): mean squares weigh each column's error, "
                         "and second moments, when the file has them, feed each column's error forward (GPTQ); a BF16 or "
                         "FP8 checkpoint")
    ap.add_argument("--expert-device", choices=("cpu", "cuda"), default="cpu",
                    help="where a BF16 or FP8 checkpoint's routed experts are rounded to NVFP4: cpu (the default) or "
                         "cuda (torch on the GPU, a layer at a time, --expert-batch experts at once; the same rule, its "
                         "float sums in another order, so a few near-tied codes may differ)")
    ap.add_argument("--expert-batch", type=int, default=32, metavar="N",
                    help="with --expert-device cuda: experts rounded at once (32 fits a 32 GB card for Qwen4-35B-A3B)")
    ap.add_argument("--dense-i8", choices=("both", "only"),
                    help="qwen4 --checkpoint: the dense projections also as int8 (the dense_i8 section: codes "
                         "[out][in], then one scale per row [out]; the layers' Q6_K/Q8_0 projections, the indexer's q "
                         "and k, the draft layer's Q8_0 projections, the hyper-connections' down and up matrices). "
                         "both: beside their other copies (with --into PACK --undo-dir DIR, added to a qwen4exp pack "
                         "built from the same checkpoint); only: in place of the layers' Q6_K/Q8_0 projections (the "
                         "indexer's BF16 q and k, the draft layer's Q8_0 and the hyper-connections' BF16 copies stay)")
    ap.add_argument("--head-i8", action="store_true",
                    help="with --splice PACK, --checkpoint DIR and --out: PACK plus the head_i8 section (the output head "
                         "as int8 rows, one FP32 scale per row, rounded once from DIR's BF16 lm_head)")
    ap.add_argument("--hc-fp8", action="store_true",
                    help="with --splice PACK, --checkpoint DIR and --out: PACK plus the hc_fp8 section (the "
                         "hyper-connections' down and up matrices as E4M3 codes with one BF16 scale per row, rounded "
                         "once from DIR's BF16 matrices; NInfer's fp8_row rounding)")
    ap.add_argument("--one-copy", action="store_true",
                    help="with --splice PACK and --out: PACK (qwen4exp, with its hc_fp8 section) with every tensor in one "
                         "form: the hyper-connection down and up matrices only as hc_fp8, the draft layer's int8 rows out of "
                         "dense_i8, the dense pool's tensors out of gguf, the head only as head_i8")
    ap.add_argument("--mtp", action="store_true",
                    help="with --splice PACK, --checkpoint DIR and --out: PACK (qwen4exp, --one-copy) with its draft layer "
                         "converted again from DIR's mtp.* tensors (mtp/dense, mtp/experts and the draft layer's hc_fp8 "
                         "matrices); DIR holds the same tensors at the same shapes, every other section is copied byte "
                         "for byte")
    ap.add_argument("--splice", metavar="PACK.basalt",
                    help="with --dense-i8 only, --checkpoint DIR and --out: PACK (built from DIR, without an int8 copy) "
                         "with the int8 copy in place of the layers' Q6_K/Q8_0 projections; the rest of gguf keeps its "
                         "tensors' bytes and every other section is copied byte for byte")
    ap.add_argument("--dense-i8-scale", choices=("fp32", "fp16"), default="fp32",
                    help="with --dense-i8: the scales' type (default fp32); the codes are rounded against the stored scale")
    ap.add_argument("--ple", type=Path, metavar="TABLE.gguf|DONOR.basalt",
                    help="with --splice PACK and --out: copy the matching Qwen n-gram table verbatim; "
                         "--dry-run checks the headers and prints both formats")
    ap.add_argument("--ple-q", choices=("iq4_nl", "q8_0"),
                    help="the PLE n-gram table's rows: iq4_nl (90 B/row, what the engine calls the model's own format "
                         "and 24 GiB smaller) or q8_0 (170 B/row, the default; the FP8 source is re-rounded either way); "
                         "with --splice PACK, --checkpoint DIR and --out: PACK with its table rounded again from DIR")
    ap.add_argument("--requant-dense-q6k", metavar="PACK.basalt",
                    help="copy PACK with its Q8_0 dense projections requantized to Q6_K")
    ap.add_argument("--checkpoint", metavar="DIR",
                    help="an NVFP4, FP4-Local, or ERNIE-5.5 safetensors checkpoint: with --sections-from, the language model is read from it; "
                         "with --requant-dense-q6k, the BF16 projections; alone, a whole qwen35, inkling2, or ernie55 pack")
    ap.add_argument("--dense-q8-0", action="store_true",
                    help="with --sections-from and --checkpoint or --exl3: Q8_0 projections instead of Q6_K")
    ap.add_argument("--stream-shards", action="store_true",
                    help="with a DeepSeek-V4.1 --checkpoint: shards arrive in file order and are deleted once used")
    ap.add_argument("--exl3", metavar="DIR",
                    help="an EXL3 checkpoint: with --sections-from, the language model is read from it")
    ap.add_argument("--chat-template", metavar="FILE",
                    help="with --exl3: FILE becomes the pack's chat template instead of --sections-from's")
    ap.add_argument("--ngram-from-base", action="store_true",
                    help="with --exl3: the n-gram table is BASE's even when DIR holds ngram_embedding.safetensors")
    ap.add_argument("--workers", type=int, default=16, help="with --checkpoint or --exl3: converter processes")
    ap.add_argument("--drafter", metavar="DIR", help="with a qwen35 --checkpoint: a DFlash 2 block drafter (z-lab's "
                    "DFlash2DraftModel safetensors and config.json) added as dflash.* tensors; with a gemma4 "
                    "--checkpoint: Google's assistant drafter added as assistant.* tensors; with --into a qwen4exp pack: "
                    "a DFlash 2 block drafter as the dflash2 section (its projections rounded to Q8_0); with --splice PACK and --out: "
                         "that section in place of PACK's")
    ap.add_argument("--drafter-hc-mean", action="store_true", help="with --drafter and --into: it was trained on the mean of the hyper-connection streams")
    ap.add_argument("--vision-from", metavar="DIR", help="with a BF16 Muse Glimmer --checkpoint: the NVFP4 release whose "
                    "vision tower the 8-bit pack carries, byte for byte")
    ap.add_argument("--dmtp", metavar="DIR", help="with --into a qwen4exp pack: the DMTP block drafter (a DFlash2DraftModel over hyper-connections with the T1 conditioner: model.safetensors and config.json) stored whole as dmtp; the pack's model must be one a published draft exists for")
    ap.add_argument("--dflash2", metavar="DIR", help="with an inkling2 --checkpoint: a DFlash 2 block drafter "
                    "(DFlash2DraftModel safetensors and config.json) embedded as dflash2.* tensors in place of dspark.*")
    ap.add_argument("--trunk", choices=("q8", "bf16"),
                    help="with an inkling2 --checkpoint: store the fused attention projections (q, k, v, output, gate, "
                         "rel, sink) as BF16 instead of Q8_0, so the pack carries the trunk losslessly; decode then "
                         "reads twice the trunk bytes")
    ap.add_argument("--head", choices=("fp8", "nvfp4"),
                    help="with a qwen35 --checkpoint whose head is BF16: round it to FP8 rows with a scale per row "
                         "(default) or to NVFP4")
    ap.add_argument("--mlp-nvfp4", action="store_true",
                    help="with a gemma4 --checkpoint: the MLP's projections as NVFP4 (the attention's stay FP8)")
    ap.add_argument("--force", action="store_true", help="overwrite --out")
    ap.add_argument("--dry-run", action="store_true",
                    help="with --gguf (except inkling2): print every section's offset and size without writing the output pack")
    a = ap.parse_args()
    if a.vision_from and not Path(a.vision_from).is_dir():
        ap.error(f"missing input: {a.vision_from}")
    if a.vision_from and not (a.checkpoint and checkpoint_model_type(Path(a.checkpoint)) == "muse_glimmer"):
        ap.error("--vision-from DIR goes with a BF16 Muse Glimmer --checkpoint")
    if a.drafter_hc_mean and not (a.drafter and a.into):
        ap.error("--drafter-hc-mean goes with --drafter DIR --into a qwen4exp pack")
    if a.max_part_gb <= 0:
        ap.error("--max-part-gb must be above 0")
    ModelWriter.section_limit = int(a.max_part_gb * 1e9)
    if a.ple is not None:
        allowed = {"splice", "ple", "out", "force", "dry_run", "max_part_gb"}
        if not a.splice or not a.out or any(v != ap.get_default(k) for k, v in vars(a).items() if k not in allowed):
            ap.error("--ple requires --splice PACK --out NEW [--dry-run] [--force] [--max-part-gb GB]")
        return ap, a
    if a.no_checkpoint_mtp:
        if not a.checkpoint or a.sections_from or a.requant_dense_q6k or a.drafter or a.dflash2 or a.splice or a.into:
            ap.error("--no-checkpoint-mtp needs a standalone Qwen4 MoE --checkpoint")
        model_type = checkpoint_model_type(Path(a.checkpoint))
        if model_type not in Q4.TEXT_TYPES or model_type in Q4.DENSE_TYPES:
            ap.error("--no-checkpoint-mtp needs a Qwen4 MoE checkpoint")
    if a.ngram_from_base and not a.exl3:
        ap.error("--ngram-from-base needs --exl3")
    if a.exl3 and (a.verify or a.dspark or a.dfly or a.dmtp or a.into or a.undo_dir or a.roll_back or a.requant_dense_q6k
                   or a.experts_mxfp8 or a.mlp_nvfp4 or a.dense_q6k):
        ap.error("--exl3 takes --sections-from, --out, --dense-q8-0, --chat-template, --ngram-from-base, --name, "
                         "--workers and --force, and no other operation")
    if a.chat_template and not a.exl3:
        ap.error("--chat-template goes with --exl3; a --checkpoint pack takes the checkpoint's own chat_template.jinja")
    if a.mlp_nvfp4 and (not a.checkpoint or a.sections_from or a.requant_dense_q6k):
        ap.error("--mlp-nvfp4 goes with a gemma4 --checkpoint")
    if (a.dense_q6k and not a.nvfp4) or (a.experts_q5k is not None and (a.nvfp4 or a.verify or not a.gguf)):
        ap.error("--dense-q6k needs --nvfp4; --experts-q5k takes a Hy4.1 BF16 GGUF, without --nvfp4 or --verify")
    if a.experts_mxfp8 and (not a.checkpoint or a.sections_from):
        ap.error("--experts-mxfp8 goes with a --checkpoint (gemma4 or Qwen4 MoE) and no --sections-from, or with --splice and a qwen4exp --checkpoint")
    a.trunk_bf16 = (a.trunk == "bf16")
    if a.dry_run and (
        a.mtp or a.splice or a.into or a.roll_back or a.undo_dir or a.verify
        or (not a.gguf and not (a.requant_dense_q6k or a.exl3 or a.checkpoint))
    ):
        ap.error("--dry-run goes with --gguf conversion only")
    check_replace_dspark(a, ap)
    return ap, a
