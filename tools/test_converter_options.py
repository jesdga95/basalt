"""Converter option combinations and part sizes, before opening a pack."""
import sys
from pathlib import Path

import pytest


@pytest.fixture
def options(monkeypatch):
    here = Path(__file__).resolve().parent / "convert"
    monkeypatch.syspath_prepend(str(here.parent))
    monkeypatch.syspath_prepend(str(here))
    import convert_args

    monkeypatch.setattr(convert_args.ModelWriter, "section_limit", None)

    def parse(*words):
        monkeypatch.setattr(sys, "argv", ["convert.py", *words])
        return convert_args.parse_args("convert")[1]
    return parse


@pytest.mark.parametrize("words, expected", [
    ("--gguf a --gguf b --mmproj images --name small --out pack --force",
     dict(gguf=["a", "b"], mmproj="images", name="small", out="pack", force=True)),
    ("--gguf a --no-vision --dry-run --hf-dir cfg --experts-q5k 1-4,9",
     dict(no_vision=True, dry_run=True, hf_dir="cfg", experts_q5k="1-4,9")),
    ("--gguf a --nvfp4 --dense-q6k", dict(nvfp4=True, dense_q6k=True)),
    ("--gguf a --verify pack", dict(verify="pack", gguf=["a"])),
    ("--gguf a --mtp-source draft --mtp-dense dense --draft-vocab ids",
     dict(mtp_source="draft", mtp_dense="dense", draft_vocab="ids")),
    ("--into pack --undo-dir previous --roll-back", dict(into="pack", undo_dir="previous", roll_back=True)),
    ("--into pack --drafter draft --drafter-hc-mean", dict(drafter="draft", drafter_hc_mean=True)),
    ("--exl3 src --sections-from base --chat-template file --ngram-from-base --dense-q8-0 --workers 3",
     dict(exl3="src", sections_from="base", chat_template="file", ngram_from_base=True, dense_q8_0=True, workers=3)),
    ("--checkpoint src --expert-stats stats --expert-device cuda --expert-batch 4 --compat-bf16",
     dict(checkpoint="src", expert_stats="stats", expert_device="cuda", expert_batch=4, compat_bf16=True)),
    ("--checkpoint src --mlp-nvfp4 --experts-mxfp8 0,2-4", dict(mlp_nvfp4=True, experts_mxfp8="0,2-4")),
    ("--checkpoint src --dflash2 draft --trunk bf16", dict(dflash2="draft", trunk_bf16=True)),
    ("--checkpoint src --trunk q8", dict(trunk_bf16=False)),
    ("--checkpoint src --head nvfp4", dict(head="nvfp4")),
    ("--checkpoint src --stream-shards", dict(stream_shards=True)),
    ("--checkpoint src --requant-dense-q6k pack", dict(requant_dense_q6k="pack")),
    ("--checkpoint src --splice pack --dense-i8 only --dense-i8-scale fp16 --out copy",
     dict(splice="pack", dense_i8="only", dense_i8_scale="fp16")),
    ("--checkpoint src --splice pack --ple-q iq4_nl --out copy", dict(ple_q="iq4_nl")),
    ("--checkpoint src --splice pack --hc-fp8 --out copy", dict(hc_fp8=True)),
    ("--checkpoint src --splice pack --head-i8 --out copy", dict(head_i8=True)),
    ("--checkpoint src --splice pack --mtp --out copy", dict(mtp=True)),
    ("--splice pack --one-copy --out copy", dict(one_copy=True)),
    ("--into pack --dmtp draft", dict(dmtp="draft")),
    ("--into pack --dfly draft", dict(dfly="draft")),
    ("--into pack --dspark draft", dict(dspark="draft")),
])
def test_converter_operations(options, words, expected):
    args = options(*words.split())
    assert {k: getattr(args, k) for k in expected} == expected


@pytest.mark.parametrize("words", [
    "--gguf a --experts-q5k 1 --nvfp4", "--gguf a --dense-q6k", "--gguf a --max-part-gb 0",
    "--gguf a --dry-run --verify pack", "--gguf a --mlp-nvfp4", "--gguf a --chat-template file",
    "--exl3 src --roll-back", "--exl3 src --experts-mxfp8 2", "--checkpoint src --ngram-from-base",
    "--checkpoint src --drafter draft --drafter-hc-mean", "--checkpoint src --sections-from base --no-checkpoint-mtp",
    "--checkpoint src --trunk fp16", "--checkpoint src --expert-device other",
])
def test_incompatible_options_are_usage_errors(options, words):
    with pytest.raises(SystemExit) as error:
        options(*words.split())
    assert error.value.code == 2


@pytest.mark.parametrize("model, flag, accepted", [
    ("qwen4_moe", "--no-checkpoint-mtp", True), ("qwen4", "--no-checkpoint-mtp", False),
    ("muse_glimmer", "--vision-from", True), ("qwen4_moe", "--vision-from", False),
])
def test_checkpoint_specific_inputs(options, model, flag, accepted, tmp_path):
    (tmp_path / "config.json").write_text('{"model_type":"' + model + '"}', encoding="utf-8")
    words = ["--checkpoint", str(tmp_path), flag]
    if flag == "--vision-from":
        words.append(str(tmp_path))
    if accepted:
        args = options(*words)
        assert getattr(args, flag[2:].replace("-", "_")) == (str(tmp_path) if flag == "--vision-from" else True)
    else:
        with pytest.raises(SystemExit) as error:
            options(*words)
        assert error.value.code == 2


@pytest.mark.parametrize("dry_run", [False, True])
def test_fractional_decimal_part_limit(options, dry_run):
    import convert_args
    words = ["--gguf", "source", "--out", "pack", "--max-part-gb", "1.25"]
    args = options(*words, *(["--dry-run"] if dry_run else []))
    assert args.dry_run is dry_run
    assert convert_args.ModelWriter.section_limit == 1_250_000_000


def test_one_copy_splits_the_output_not_the_source(options, monkeypatch):
    import convert
    seen = []
    monkeypatch.setattr(convert, "_PART_CUT", None)
    monkeypatch.setattr(convert, "splice_one_copy", lambda args: seen.append((args.splice, args.out)))
    monkeypatch.setattr(sys, "argv", ["convert.py", "--splice", "source", "--one-copy", "--out", "copy",
                                     "--max-part-gb", "1.25"])
    convert.main()
    assert seen == [("source", "copy")]
    assert convert._PART_CUT == ("copy", 1_250_000_000)
