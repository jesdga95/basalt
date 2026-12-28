"""Read a museglimmer pack back against the checkpoint it was built from (Meta's NVFP4 release, or a BF16 checkpoint for
an 8-bit pack): this file as a command, or tools/convert/convert.py --verify PACK --checkpoint DIR.

  * every section's SHA-256 (the header's) against its bytes, and the section alignments;
  * the release's shards (names, sizes, fingerprints) and config.json against what the meta records;
  * the tensor table against the plan the converter makes of the release (names, types, shapes, sizes, offsets);
  * every tensor of `gguf` against the conversion repeated from the release (bytes moved, never rounded), the metadata and
    the tokenizer sections against theirs;
  * the release's bits, independently of the converter: every pack tensor's moves undone (the stacked matrices split, the
    zero padding rows checked and dropped, the block scales taken back out of their tiles) and compared byte for byte with
    the release's tensors, and every text and vision tensor of the release found in the pack;
  * with --drafter DIR (the pack carries dflash.*), the drafter release likewise: its file and config against the meta,
    every dflash.* tensor repeated from it, and every drafter tensor byte for byte;
  * an 8-bit pack (text matrices MXFP8, rounded from BF16): the rounding repeated and compared byte for byte in the
    repeated conversion above, the norms as the release's bits; with --vision-from DIR (the pack carries v.*), that
    release's files and config against the meta and its tower's bits as an NVFP4 pack's. A mixed pack's NVFP4 layers are
    rounded again likewise, by the layers its meta names;
  * a drafter or a tower copied from another pack (--drafter-from-basalt, --vision-from-basalt): that pack's files against
    the meta and every copied tensor's bytes and settings.
Writes nothing; returns True when everything agrees. Needs numpy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import tempfile
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import checkpoint_museglimmer as M  # noqa: E402
import checkpoint_museglimmer_drafter as D  # noqa: E402
import checkpoint_museglimmer_pack as PK  # noqa: E402
import checkpoint_museglimmer_vision as V  # noqa: E402
import convert_job  # noqa: E402
import model_sections as S  # noqa: E402
from model_file import SECTION_ALIGN, TENSOR_ALIGN, ModelFile, Stream  # noqa: E402


def verify(pack: str, checkpoint: str, drafter: str | None = None, vision_from: str | None = None,
           drafter_from_basalt: str | None = None, vision_from_basalt: str | None = None, workers: int = 1) -> bool:
    import tokenizer
    t0 = time.time()
    problems: list[str] = []

    def bad(msg):
        problems.append(msg)
        print("  FAIL", msg, flush=True)

    m = ModelFile(pack)
    meta = json.loads(m.read("meta"))
    if meta.get("arch") != M.ARCH:
        raise S.ConvertError(f"{pack}: arch {meta.get('arch')!r}, not {M.ARCH}")
    ck = M.Checkpoint(checkpoint)
    print(f"{pack}: {len(m.names())} sections, {m.total_bytes} bytes; release {len(ck.shards)} shards, {len(ck.t)} tensors")
    for n in m.names():
        off, size = m.section(n)
        ok = m.verify(n)
        print(f"  {n:<24} {off:>16} {size:>16}  {'sha256 ok' if ok else 'sha256 MISMATCH'}")
        if not ok or off % SECTION_ALIGN:
            bad(f"section {n}: " + ("checksum differs" if not ok else "not 2 MiB aligned"))

    have = {s["path"]: s for s in meta.get("sources", [])}
    for p in ck.shards:
        s = have.pop(p.name, None)
        if s is None:
            bad(f"{p.name}: not a source of the pack")
        elif s["size"] != p.stat().st_size or s["fingerprint_sha256_first_last_64mib_and_size"] != convert_job.fingerprint(p):
            bad(f"{p.name}: differs from the source the pack records")
    for name in have:
        bad(f"{name}: a source of the pack the release lacks")
    if meta["checkpoint"]["config_sha256"] != hashlib.sha256((ck.dir / "config.json").read_bytes()).hexdigest():
        bad("config.json: differs from the one the pack was built from")

    def copied(part, rec):
        """The pack a drafter or a tower was copied from, against the meta's record of it."""
        want = {s["path"]: s for s in rec.get("sources", [])}
        for s in part.record(convert_job.fingerprint)["sources"]:
            if want.pop(s["path"], None) != s:
                bad(f"{part.option} {s['path']}: differs from the source the pack records")
        for name in want:
            bad(f"{part.option} {name}: a source of the pack that was not given")

    g = M.Geometry(ck)
    mix = meta["checkpoint"]
    if "mx8_layers" in mix:
        g.mix(mix["mx8_layers"], mix["embd_nvfp4"])
    dck = dpart = None
    if "pack" in meta.get("drafter", {}):
        if drafter or not drafter_from_basalt:
            bad("the pack's drafter was copied from another pack: give --drafter-from-basalt PACK")
        else:
            dpart = PK.drafter(drafter_from_basalt, g)
            copied(dpart, meta["drafter"])
    elif drafter_from_basalt:
        bad("the pack records no --drafter-from-basalt pack")
    elif ("drafter" in meta) != bool(drafter):
        bad("the pack carries a drafter: give --drafter DIR" if drafter is None else "the pack carries no drafter")
    elif drafter:
        dck = M.Checkpoint(drafter, single=True)
        rec = meta["drafter"]
        if rec["config_sha256"] != hashlib.sha256((dck.dir / "config.json").read_bytes()).hexdigest():
            bad("drafter config.json: differs from the one the pack was built from")
        dh = {s["path"]: s for s in rec.get("sources", [])}
        for p in dck.shards:
            s = dh.pop(p.name, None)
            if s is None or s["size"] != p.stat().st_size or \
                    s["fingerprint_sha256_first_last_64mib_and_size"] != convert_job.fingerprint(p):
                bad(f"drafter {p.name}: differs from the source the pack records")
        for name in dh:
            bad(f"drafter {name}: a source of the pack the drafter release lacks")
    vck = vpart = None
    if "pack" in meta.get("vision", {}):
        if vision_from or not vision_from_basalt:
            bad("the pack's tower was copied from another pack: give --vision-from-basalt PACK")
        else:
            vpart = PK.tower(vision_from_basalt, ck, g)
            copied(vpart, meta["vision"])
    elif vision_from_basalt:
        bad("the pack records no --vision-from-basalt pack")
    elif ("vision" in meta) != bool(vision_from):
        bad("the pack's tower is another release's: give --vision-from DIR" if vision_from is None
            else "the pack records no --vision-from release")
    elif vision_from:
        vck = M.Checkpoint(vision_from)
        rec = meta["vision"]
        if rec["config_sha256"] != hashlib.sha256((vck.dir / "config.json").read_bytes()).hexdigest():
            bad("--vision-from config.json: differs from the one the pack was built from")
        vh = {s["path"]: s for s in rec.get("sources", [])}
        for p in vck.shards:
            s = vh.pop(p.name, None)
            if s is None or s["size"] != p.stat().st_size or \
                    s["fingerprint_sha256_first_last_64mib_and_size"] != convert_job.fingerprint(p):
                bad(f"--vision-from {p.name}: differs from the source the pack records")
        for name in vh:
            bad(f"--vision-from {name}: a source of the pack the release lacks")
    plan = M.Plan(ck, g, dck, vck, dpart, vpart)
    if [it[0] for it in plan.items] != list(meta["tensors"]):
        bad("the tensor table's names or order differ from the release's plan")
    kv = M.model_kv(ck, g, meta["name"], plan.dg, vck, plan.parts)
    gpath, goff, _ = m.at("gguf")
    gmap = np.memmap(gpath, dtype=np.uint8, mode="r")
    with tempfile.TemporaryDirectory() as tmp:
        tokenizer.extract_metadata(kv, pathlib.Path(tmp))   # as the converter does: it adds the tokenizer's keys to kv
        if kv != meta["gguf_kv"]:
            bad("meta.gguf_kv differs from the one the release gives")
        for p in sorted(q for q in (pathlib.Path(tmp) / "tokenizer").iterdir() if q.is_file()):
            if m.read(f"tokenizer/{p.name}") != p.read_bytes():
                bad(f"tokenizer/{p.name}: differs from the release's")
    with plan.rounding(workers):
        for it in plan.items:
            name, type_name, ne = it[0], it[1], it[2]
            t = meta["tensors"].get(name)
            nbytes = M.Plan.type_bytes(type_name, ne)
            if t is None or t["type"] != type_name or t["shape"] != list(ne) or t["bytes"] != nbytes:
                bad(f"{name}: type, shape or size differs from the plan")
                continue
            if t["offset"] % TENSOR_ALIGN:
                bad(f"{name}: not aligned")
            got = plan.tensor_bytes(it)
            at = goff + t["offset"]
            for blob in (got.chunks if isinstance(got, Stream) else [got]):
                if not np.array_equal(np.frombuffer(blob, np.uint8), gmap[at:at + len(blob)]):
                    bad(f"{name}: bytes differ from the release's")
                    break
                at += len(blob)
            else:
                if at - goff - t["offset"] != nbytes:
                    bad(f"{name}: {at - goff - t['offset']} bytes repeated, the table has {nbytes}")
    print(f"  gguf: {len(plan.items)} tensors repeated from the release", flush=True)
    n_src = release_bits(meta, gmap, goff, ck, bad, dck, plan)
    print(f"  bits: {n_src} release tensors byte-identical in the pack", flush=True)
    print(f"{'OK' if not problems else 'FAILED: %d problems' % len(problems)} ({time.time() - t0:.0f} s)")
    return not problems


def untile(planes: np.ndarray, R: int, K: int) -> tuple[np.ndarray, np.ndarray]:
    """An NVFP4_PLANES matrix's bytes -> its code rows [R][K/2] and its block scales [R][K/16], the tiles undone."""
    codes = planes[:R * K // 2].reshape(R, K // 2)
    t = planes[R * K // 2:].reshape(R // 128, K // 64, 32, 4, 4)       # [row block][group block][r % 32][(r % 128) / 32][g % 4]
    return codes, np.ascontiguousarray(t.transpose(0, 3, 2, 1, 4)).reshape(R, K // 16)


def release_bits(meta: dict, gmap, goff: int, ck, bad, dck=None, plan=None) -> int:
    """Each release tensor a pack tensor holds, rebuilt from the pack's bytes alone and compared with the release's.
    `plan` (a BF16 checkpoint's) names the matrices its tensors were rounded from and its tower's release. What was copied
    from another pack has no release here: verify() compared it with that pack."""
    covered = set()
    vck = plan.vck if plan is not None and plan.g.mx8 else ck      # the tower's release: none for a pack without one

    def tensor(name):
        t = meta["tensors"][name]
        return gmap[goff + t["offset"]:goff + t["offset"] + t["bytes"]], t

    def same(src, got: np.ndarray, ck=ck):
        covered.add(src)
        want = np.frombuffer(ck.raw(src), np.uint8)
        if want.size != got.size or not np.array_equal(want, got.reshape(-1)):
            bad(f"{src}: the pack's bytes differ from the release's")

    for name, t in meta["tensors"].items():
        how = t.get("how")
        if name.startswith("dflash."):
            continue                                  # the drafter's, below
        if name.startswith("v."):
            continue                                  # the vision tower's, below
        if how in ("mxfp8_own", "nvfp4_own", "nvfp4_own_scale"):
            # rounded, so the release's bits are not in the pack: verify() repeated the rounding and compared it
            covered.update(s for it in plan.items if it[0] == name for s in it[5])
            continue
        if t["type"] == "NVFP4_PLANES":
            continue                                  # with its .scale below
        if how == "as_stored":
            src = {"output_norm.weight": M.TEXT + "norm.weight"}.get(name)
            if src is None:
                l, rest = name[4:].split(".", 1)
                L = f"{M.TEXT}layers.{l}."
                src = {"attn_norm.weight": L + "input_layernorm.weight",
                       "post_attention_norm.weight": L + "post_attention_layernorm.weight",
                       "ffn_norm.weight": L + "pre_feedforward_layernorm.weight",
                       "post_ffw_norm.weight": L + "post_feedforward_layernorm.weight",
                       "ffn_gate.input_scale": L + "mlp.gate_proj.input_scale",
                       "ffn_up.input_scale": L + "mlp.up_proj.input_scale",
                       "ffn_down.input_scale": L + "mlp.down_proj.input_scale"}.get(rest)
            if src is None:
                bad(f"{name}: no release tensor of that name")
                continue
            same(src, tensor(name)[0])
        elif how == "weight_scale_2":
            base = name[:-len(".scale")]
            b, wt = tensor(base + ".weight")
            K, R = wt["shape"]
            if base == "token_embd":
                srcs = [M.TEXT + "embed_tokens"]
            elif base == "output":
                srcs = ["lm_head"]
            else:
                l, rest = base[4:].split(".", 1)
                L = f"{M.TEXT}layers.{l}."
                srcs = {"attn_qgkv": [L + "self_attn." + n for n in M.QGKV], "attn_output": [L + "self_attn.o_proj"],
                        "ffn_gate": [L + "mlp.gate_proj"], "ffn_up": [L + "mlp.up_proj"],
                        "ffn_down": [L + "mlp.down_proj"]}[rest]
            s2 = tensor(name)[0]
            for src in srcs:
                same(src + ".weight_scale_2", s2)     # one tensor scale, every stacked matrix's
            codes, scales = untile(np.asarray(b), R, K)
            at = 0
            for src in srcs:
                r = ck.t[src + ".weight"][3][0]
                same(src + ".weight", codes[at:at + r])
                same(src + ".weight_scale", scales[at:at + r])
                at += r
            if codes[at:].any() or scales[at:].any():
                bad(f"{base}: padding rows that are not zero")
        else:
            bad(f"{name}: an unknown move {how!r}")
    text = {k for k in ck.t if k.startswith((M.TEXT, "lm_head"))}
    for k in sorted(text - covered)[:8]:
        bad(f"{k}: a release text tensor the pack lacks")
    if vck is not None:
        V.release_bits(meta, tensor, vck, lambda src, got: same(src, got, vck), bad, untile)
        vision = V.release_names(vck)
        for k in sorted(vision - covered)[:8]:
            bad(f"{k}: a release vision tensor the pack lacks")
    n = len(covered)
    if dck is not None:
        n += len(D.release_bits(meta, tensor, dck, bad, untile))
    elif any(k.startswith("dflash.") for k in meta["tensors"]) and "pack" not in meta.get("drafter", {}):
        bad("dflash.* tensors without a drafter release to compare them with")
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pack")
    ap.add_argument("--checkpoint", required=True, help="the release directory the pack was built from")
    ap.add_argument("--drafter", help="the drafter release directory the pack's dflash.* tensors were built from")
    ap.add_argument("--vision-from", help="an 8-bit pack's: the NVFP4 release directory its v.* tensors were built from")
    ap.add_argument("--drafter-from-basalt", metavar="PACK", help="the pack its dflash.* tensors were copied from")
    ap.add_argument("--vision-from-basalt", metavar="PACK", help="the pack its v.* tensors were copied from")
    ap.add_argument("--workers", type=int, default=16, help="processes that repeat a mixed pack's NVFP4 rounding")
    a = ap.parse_args()
    try:
        sys.exit(0 if verify(a.pack, a.checkpoint, a.drafter, a.vision_from, a.drafter_from_basalt, a.vision_from_basalt,
                             a.workers) else 1)
    except S.ConvertError as e:
        print("error:", e, file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
