#!/usr/bin/env python3
"""Fails when code that runs on an older peer card uses a .cu file that is not compiled for one.

A PEER_ADA or PEER_AMPERE build compiles the files cmake/core_libs.cmake lists for the peer's architecture too; a kernel of
any other file fails there with "no kernel image". From the objects of any build (the two options may be off), this follows
the symbols the peer's host code (*peer*.cpp and HOSTS) and the listed .cu files take from other .cu files. The peer code of
a model that refuses an older card (REFUSE) is left out.
Usage: check_peer_archs.py BUILD_DIR
"""
import pathlib
import re
import subprocess
import sys

HOSTS = ("src/models/qwen4exp/decode/verify/head_split.cpp",)
# Models whose gpu_modes (adapter.cpp) does not set peer_ada.
REFUSE = ("ernie55", "inkling2", "qwen35")
# .cu files that code reaches without launching them on an older card, and what keeps them off it.
NOT_THERE = {
    "src/kernels/cuda/adapter_experts.cu": "the start refuses factors for routed experts beside an older peer",
    "src/kernels/cuda/moe_tile.cu": "PeerExperts takes the tiles on Blackwell only (tile_layer)",
    "src/models/mistral5/kernels/peer_read.cu": "PromptPath::begin_peer_read checks sm_120 on both devices",
    "src/models/qwen4exp/kernels/dec_moe_peer_tile.cu": "dec_moe_peer_tile_ok asks the card",
    "src/prefill/moe_mxfp8.cu": "Prefill::set_peer keeps MXFP8 prompts on the main card",
    "src/prefill/moe_stq.cu": "StqPeerPrefill enables PAIR1 block-MMA on sm_120+ peers only",
    "src/prefill/q8_gemm.cu": "the main card's prompt products",
}

# Only this caller guards the vocabulary mirror. Keep checking other users of the same kernels.
GUARDED = {
    ("src/kernels/cuda/mx_vhead.cu", "src/models/mistral5/peer_calibrate.cpp"):
        "Stripe::prepare_vocab checks cuda_cc_is_ours before allocating or probing the helper suffix",
}


def nm(obj, *flags):
    out = subprocess.run(["nm", *flags, str(obj)], capture_output=True, text=True, check=True).stdout
    return {line.split()[-1] for line in out.splitlines() if line.strip()}


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    cmake = (pathlib.Path(__file__).parent.parent / "cmake/core_libs.cmake").read_text(encoding="utf-8")
    blocks = re.findall(r"^if\(BASALT_PEER_ARCH_FLAGS\)$(.*?)^endif\(\)$", cmake, re.M | re.S)
    listed = {f for b in blocks for f in re.findall(r"^\s*(src/\S+\.cu)\b", b, re.M)}
    objs = {m[1]: o for o in pathlib.Path(sys.argv[1]).rglob("*.o") if (m := re.search(r"\.dir/(src/.+)\.o$", o.as_posix()))}
    owner = {s: f for f, o in objs.items() if f.endswith(".cu") for s in nm(o, "-g", "--defined-only")}
    hosts = {f for f in objs if f in listed or f in HOSTS or re.search(r"peer[^/]*(?<!parity)(?<!test)\.cpp$", f)}
    hosts = {f for f in hosts if not f.startswith(tuple(f"src/models/{m}/" for m in REFUSE))}
    if not listed or not hosts:
        sys.exit("peer archs: no peer list in cmake/core_libs.cmake, or no object of the peer's code in the build")
    bad = {(owner[s], f) for f in hosts for s in nm(objs[f], "-u") if s in owner}
    bad = sorted((cu, f) for cu, f in bad
                 if cu not in listed and cu not in NOT_THERE and (cu, f) not in GUARDED)
    for cu, f in bad:
        print(f"peer archs: {f} uses {cu}, which is not in the peer list of cmake/core_libs.cmake.", file=sys.stderr)
    if bad:
        print("  Add the file there, or name what keeps its kernels off an older card in NOT_THERE.", file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
