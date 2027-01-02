#!/usr/bin/env python3
"""Layering of the models, what grep cannot see: CMake targets and the names and token ids shared code may not hold."""
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
# pretok_qwen35 is the shared Qwen-family pre-tokenizer, so qwen35 stays out of the name checks.
SHARED_NAME_MODELS = frozenset({"qwen35"})
# Deprecated architecture ids backed by another model's adapter (cmake/model_libs.cmake).
MODEL_ALIASES = {"qwen35moe": "qwen35"}
EXTRA_NAMES = ("Mistral 5", "Inkling", "Hy4-flash", "Flash-Next", "DeepSeek", "Qwen3.8", "ERNIE-5.5")
EXTRA_TOKENS = r"\b(248044|248045|248046|248056|248058|248059|248320)\b"
SERVE_TOKENS = r"\b24804[456]\b"
status = 0


def load_models(root=ROOT):
    """Read BASALT_BUILTIN_MODELS from cmake/models.cmake."""
    cmake = re.sub(r"#[^\n]*", "", (root / "cmake" / "models.cmake").read_text(encoding="utf-8"))
    m = re.search(r"^\s*set\(\s*BASALT_BUILTIN_MODELS\s+([^)]*)\)", cmake, re.M)
    if not m or not m.group(1).split():
        raise ValueError("could not parse BASALT_BUILTIN_MODELS from cmake/models.cmake")
    return tuple(m.group(1).split())


def _model_alt(models):
    return "|".join(re.escape(m) for m in sorted(models, key=len, reverse=True) if m not in SHARED_NAME_MODELS)


def build_names_re(models):
    parts = []
    alt = _model_alt(models)
    if alt:
        parts.append(alt)
    parts.extend(re.escape(name) for name in EXTRA_NAMES)
    parts.append(EXTRA_TOKENS)
    return re.compile("|".join(parts))


def build_serve_re(models):
    parts = []
    alt = _model_alt(models)
    if alt:
        parts.append(alt)
    parts.append(SERVE_TOKENS)
    return re.compile("|".join(parts))


MODELS = load_models(ROOT)
NAMES = build_names_re(MODELS)
SERVE_NAMES = build_serve_re(MODELS)


def fail(title, items):
    global status
    if items:
        status = 1
        print("model layering: " + title + ":", file=sys.stderr)
        for i in items:
            print("  " + i, file=sys.stderr)


def statements(text, verb):
    for m in re.finditer(r"\b" + verb + r"\(([^)]*)\)", re.sub(r"#[^\n]*", "", text)):
        words = m.group(1).split()
        if words:
            yield words[0], words[1:]


# (CMake files are read inside main() so importing this module stays side-effect free.)


def tree_files(*dirs):
    """The files under dirs, as paths relative to ROOT: git's list in a checkout (untracked files stay out), else
    what is on disk, as in a release archive. A tree unpacked inside another repository is no checkout of its own."""
    try:
        top = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=ROOT, capture_output=True, text=True,
                             check=True)
    except (OSError, subprocess.CalledProcessError):
        top = None
    if top is not None and pathlib.Path(top.stdout.strip()).resolve() == ROOT:
        return subprocess.check_output(["git", "ls-files", *dirs], cwd=ROOT, text=True).split()
    return sorted(p.relative_to(ROOT).as_posix() for d in dirs for p in (ROOT / d).rglob("*") if p.is_file())


def owner(target, models=MODELS):
    """The model a target belongs to; None when it is shared."""
    for m in sorted(models, key=len, reverse=True):
        if target.startswith(("model_" + m, m)):
            return MODEL_ALIASES.get(m, m)
    return None


def is_test(target, sources):
    return any("tests/" in s for s in sources) or target.endswith(("_test", "_parity", "_bench")) or "${" in target


def own_tool(sources):
    """Every source in one model's folder: the target is that model's."""
    return bool(sources) and all(s.startswith("src/models/") for s in sources if s.startswith("src/"))


def main():
    global status
    status = 0
    files = ([ROOT / "CMakeLists.txt"] + sorted(ROOT.glob("cmake/*.cmake"))
             + sorted(ROOT.glob("src/models/*/**/*.cmake")) + sorted(ROOT.glob("src/models/*/*.cmake")))
    text = "\n".join(f.read_text(encoding="utf-8") for f in dict.fromkeys(files))

    targets = {}
    for verb in ("add_library", "add_executable"):
        for name, sources in statements(text, verb):
            targets[name] = sources

    for name, sources in targets.items():
        if name == "models" or owner(name) or is_test(name, sources) or own_tool(sources):
            continue
        fail("shared target " + name + " builds a model's sources", [s for s in sources if s.startswith("src/models/")])

    for name, words in statements(text, "target_link_libraries"):
        who = owner(name)
        if name not in targets or is_test(name, targets[name]) or name == "models" or name.startswith("basalt"):
            continue
        bad = [w for w in words if owner(w) and owner(w) != who]
        fail("target " + name + " links another model's library", bad)

    tracked = tree_files("src", "include")
    hits = []
    for f in tracked:
        if f.startswith(("src/models/", "include/basalt/models/")) or not f.endswith((".cpp", ".hpp", ".cu", ".cuh", ".h", ".inc")):
            continue
        for n, line in enumerate((ROOT / f).read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if NAMES.search(line):
                hits.append(f"{f}:{n}: {line.strip()[:100]}")
    fail("shared code names a model or its token ids", hits)

    # A model's widths in shared code: what a name check cannot see. Each allowed file says why.
    WIDTHS = re.compile(r"\b(2560|10240|1382400|1,382,400)\b|\bFF = 640\b|\b48 ?[x*] ?512\b")
    WIDTH_OK = {
        "include/basalt/model/flag_defaults.hpp": "2560 MiB, a RAM floor",
        "src/program/cli/flag_help.inc": "2560 MiB, a RAM floor",
        "src/kernels/cuda/gu2.cuh": "a shared kernel's instance for this width; other widths take the other path",
        "include/basalt/kernels/q80p.cuh": "the Q8_0 head screen's instance for this row width; other widths are refused",
        "src/kernels/cuda/gdn_window.cu": "the block widths the GDN window kernel is instantiated for; others are refused",
        "src/kernels/cuda/gdn_window_launch.cuh": "the block widths the GDN window kernel is instantiated for; others are refused",
        "src/prefill/moe_fp4.cu": "the row widths the FP4 quantizer is instantiated for; others are refused",
        "src/prefill/moe_fp4_common.cuh": "the row widths the FP4 quantizer is instantiated for; others are refused",
        "src/prefill/moe_fp4_quant.cuh": "the row widths the FP4 quantizer is instantiated for; others are refused",
        "src/prefill/moe_mmq.cu": "the Q2_0 blob layout of that format's instance",
        "include/basalt/prefill/moe_mmq.hpp": "the Q2_0 blob layout of that format's instance",
        "include/basalt/kernels/cpu/expert.hpp": "the capacity of the Q8_1 activation block, not a model width",
        "src/kernels/cpu/kq_avx2.cpp": "a loop bound in a comment",
    }
    hits = []
    for f in tracked:
        if f.startswith(("src/models/", "include/basalt/models/", "include/basalt/ggml/", "src/kernels/cpu/ggml/")) or f in WIDTH_OK:
            continue
        if not f.endswith((".cpp", ".hpp", ".cu", ".cuh", ".h", ".inc")):
            continue
        for n, line in enumerate((ROOT / f).read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if WIDTHS.search(line):
                hits.append(f"{f}:{n}: {line.strip()[:100]}")
    fail("shared code holds a model's width", hits)

    py = tree_files("serve")
    hits = []
    for f in py:
        if not f.endswith(".py") or f.startswith(("serve/models/", "serve/tests/")):
            continue
        for n, line in enumerate((ROOT / f).read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if SERVE_NAMES.search(line):
                hits.append(f"{f}:{n}: {line.strip()[:100]}")
    fail("the server names a model outside serve/models", hits)
    return status


if __name__ == "__main__":
    if sys.argv[1:] == ["--print-models"]:
        print("|".join(MODELS))
        sys.exit(0)
    sys.exit(main())
