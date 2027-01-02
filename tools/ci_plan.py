#!/usr/bin/env python3
"""Decides which CI builds a pull request needs (standard library only).

    ci_plan.py plan --event EVENT [--repo OWNER/NAME --pr N --base SHA --head SHA]   (writes $GITHUB_OUTPUT)
    ci_plan.py explain PATH...                                                        (what each path would run)

Everything outside a pull request builds everything: 4 full builds (ubuntu-24.04, ubuntu-24.04-arm, windows-2022,
windows-11-arm) and each non-deprecated model alone on ubuntu-24.04. A pull request builds what its changed files
could break:

    Python server, UI, tools, docs only        no build
    one or a few models' own files             each model alone on ubuntu-24.04 and windows-2022
    shared native code (or unknown paths)      a full build on ubuntu-24.04 and windows-2022
    shared CPU kernels, platform, CMake        those two and the two Arm64 builds
    ci.yml, the toolchain action, this file,
    cmake/models.cmake, or the `full-ci` label everything, as outside a pull request

A draft pull request builds nothing; when a build was held back for that reason the plan says held=true, and ci-ok
fails until the pull request is marked ready and its new run has passed. Which source files belong to which model is read from the CMake files: a file that is
compiled only under `if(BASALT_MODEL_<X>)` belongs to model X (`if(A OR B)` to both), a file any other build compiles is
shared, and an uncompiled file takes the owner of the files around it. A path nothing explains is shared.

File names, labels and every other value from a pull request are data: they are never put in a command line, and the
only values written to $GITHUB_OUTPUT are fixed words, model ids from cmake/models.cmake and operating systems.
"""
import argparse
import json
import os
import posixpath
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

FULL_CI_LABEL = "full-ci"

# A full build costs about as much as this many one-model builds (the ccache-warm runs of both, measured on ci). Models
# that touch fewer pairs than this run singly; the rest run the full build, which is then the cheaper of the two.
FULL_BUILD_IN_MODEL_BUILDS = 5

# Every runner of the full build, and the two a one-model build or a shared change runs on.
FULL_RUNNERS = ("ubuntu-24.04", "ubuntu-24.04-arm", "windows-2022", "windows-11-arm")
X64_RUNNERS = ("ubuntu-24.04", "windows-2022")
CUDA_VERSIONS = {"windows-11-arm": "13.5.0"}   # CUDA's windows-arm64 packages begin at 13.4.1; the rest use ci.yml's own

# A change to one of these builds everything.
EVERYTHING = ("cmake/models.cmake", ".github/workflows/ci.yml", ".github/actions/toolchain/", "tools/ci_plan.py")

# Python and documentation that no build compiles or runs. A few CPU tests read files in docs/ and serve/ (for example
# docs/configuration/index.md); main's full run covers those. An exact CMake reference wins under assets/ and tools/
# (below), except for Python files, which stay here unless they are in TOOLS_RUN_BY_CPU_TESTS.
NO_BUILD = ("serve/", "docs/", "assets/", ".github/", "pytest.ini", "pyproject.toml", "uv.lock", "conftest.py",
            "LICENSE", "THIRD_PARTY_LICENSES", ".gitignore", ".gitattributes")
NO_BUILD_SUFFIXES = (".md",)
# tools/ holds scripts and, in tools/vision, code a build compiles: only its script and data files are exempt.
NO_BUILD_TOOL_SUFFIXES = (".py", ".sh", ".allow", ".json", ".txt", ".toml")

# Tools the CPU tests run: a change builds and tests like shared code.
# check_isa_isolation.py and check_spills.py are run by the build job itself, and
# spill_baseline.txt is the data check_spills.py gates on: a change to any of them
# must exercise the build job's gate steps, so all three are shared.
TOOLS_RUN_BY_CPU_TESTS = ("tools/tokenizer.py", "tools/check_benchmarks.py", "tools/iq_fixture.py",
                          "tools/check_isa_isolation.py", "tools/check_spills.py", "tools/spill_baseline.txt")
# Under these, a file CMake names exactly (a test's input image, a check script a test runs) takes its owner from CMake.
CMAKE_NAMED_PREFIXES = ("assets/", "tools/")

# Shared code that the Arm64 builds compile differently: the CPU kernels, the platform layer, CMake. The Arm64 builds
# join a shared change only when it touches one of these.
ARM_PREFIXES = ("src/kernels/cpu/", "include/basalt/kernels/cpu/", "src/platform/", "include/basalt/platform/",
                "include/basalt/ggml/", "src/vision/gemm_cpu", "cmake/", "CMakeLists.txt", "CMakePresets.json")
ARM_SUFFIXES = (".cmake",)

# Data folders named after a model: a file in one takes the model of the folder of that name under src/models.
MODEL_DATA_ROOTS = ("tests/data/", "data/bench/")

# Top-level folders whose paths CMake may name.
TOP_DIRS = {"src", "include", "tests", "tools", "data", "serve", "cmake", "docs", "assets"}

SHARED = None   # an owner meaning "every build compiles it"

INCLUDE = re.compile(r'^[ \t]*#[ \t]*include[ \t]*[<"]([^<>"\n]+)[>"]', re.M)
SOURCE_SUFFIXES = (".c", ".cc", ".cpp", ".cxx", ".cu")


# ---- reading CMake -------------------------------------------------------------------------------------------------

def model_list(root, name):
    text = (root / "cmake/models.cmake").read_text(encoding="utf-8")
    m = re.search(rf"^set\({name}\s*([^)]*)\)", text, re.M)
    if not m:
        sys.exit(f"no {name} in cmake/models.cmake")
    return m.group(1).split()


def builtin_models(root):
    return model_list(root, "BASALT_BUILTIN_MODELS")


def commands(text):
    """(name, arguments text) of each CMake command; comments are dropped and quoted and bracket arguments kept whole."""
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c == "#":
            m = re.match(r"#\[(=*)\[", text[i:])
            if m:
                end = text.find("]" + m.group(1) + "]", i)
                i = n if end < 0 else end + len(m.group(1)) + 2
            else:
                j = text.find("\n", i)
                i = n if j < 0 else j
            continue
        m = re.match(r"[A-Za-z_][A-Za-z0-9_]*[ \t]*\(", text[i:])
        if not m:
            i += 1
            continue
        name = text[i:i + m.end()].rstrip(" \t(")
        i += m.end()
        depth, start, args = 1, i, []
        while i < n and depth:
            c = text[i]
            if c == '"':
                i += 1
                while i < n and text[i] != '"':
                    i += 2 if text[i] == "\\" else 1
            elif c == "[" and re.match(r"\[=*\[", text[i:]):
                eq = re.match(r"\[(=*)\[", text[i:]).group(1)
                end = text.find("]" + eq + "]", i)
                i = n if end < 0 else end + len(eq) + 1
            elif c == "#":
                args.append(text[start:i])
                j = text.find("\n", i)
                i = n if j < 0 else j
                start = i
                continue
            elif c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
            i += 1
        args.append(text[start:i - 1] if depth == 0 else text[start:i])
        yield name.lower(), "".join(args)


def tokens(args):
    return [a or b for a, b in re.findall(r'"([^"]*)"|(\(|\)|[^\s()]+)', args)]


MODEL_REF = re.compile(r"\bBASALT_MODEL_([A-Z0-9]+)\b")


def condition(args, by_upper):
    """('plain', None) when the condition names no model, ('models', set) for models that all must be built for the
    branch to compile, ('shared', None) for anything else that mentions one (NOT, parentheses, an unknown model)."""
    toks = tokens(args)
    if not any(MODEL_REF.search(t) for t in toks):
        return "plain", None
    if "NOT" in toks or "(" in toks:
        return "shared", None
    terms, cur = [], []
    for t in toks:
        if t == "OR":
            terms.append(cur)
            cur = []
        else:
            cur.append(t)
    terms.append(cur)
    found = set()
    for term in terms:
        refs = [MODEL_REF.fullmatch(t) for t in term]
        refs = [r for r in refs if r]
        if len(refs) != 1 or refs[0].group(1) not in by_upper:
            return "shared", None
        found.add(by_upper[refs[0].group(1)])
    return "models", found


def owner_of(frames):
    """The owner a stack of if-frames gives its commands: a set of models, or SHARED."""
    models = None
    for kind, ms in frames:
        if kind == "shared":
            return SHARED
        if kind == "models":
            models = set(ms) if models is None else models & ms
    if models is None or not models:
        return SHARED
    return models


class Ownership:
    """Who compiles which path, read from the CMake files: refs[path] = (shared, models)."""

    def __init__(self, root, models):
        self.root = Path(root)
        self.models = list(models)
        self.by_upper = {m.upper(): m for m in models}
        self.refs = {}
        self.under = {}      # folder -> (shared, models) over every ref at or below it
        self.direct = {}     # folder -> (shared, models) over the refs in it, not in its subfolders
        self.seen = set()
        self._read("CMakeLists.txt", [])
        self.included = {}   # header -> (shared, models) over the compiled files that include it, directly or not
        self._follow_includes()
        for path, (shared, ms) in self.refs.items():
            parts = path.split("/")
            for k in range(1, len(parts) + 1):
                d = "/".join(parts[:k])
                s0, m0 = self.under.get(d, (False, set()))
                self.under[d] = (s0 or shared, m0 | ms)
            # a word without an extension is a folder (an include directory): it is its own member
            d = path if "." not in parts[-1] else "/".join(parts[:-1])
            s0, m0 = self.direct.get(d, (False, set()))
            self.direct[d] = (s0 or shared, m0 | ms)
        # the folders under src/models that CMake names, by their letters and digits (a data folder delta-x: deltax)
        self.model_folders = {re.sub(r"[^a-z0-9]", "", d.split("/")[2].lower()): d
                              for d in self.under if d.startswith("src/models/") and d.count("/") == 2}

    def _resolve(self, here, name):
        """The repository file a quoted or angled #include names, or None (system and generated headers)."""
        for base in (posixpath.dirname(here), "include", "src", "tests", ""):
            cand = posixpath.normpath(posixpath.join(base, name))
            if cand in self.files:
                return cand
            if (self.root / cand).is_file():
                self.files.add(cand)
                return cand
        return None

    def _follow_includes(self):
        """Gives each header the owners of the compiled files that reach it through #include."""
        self.files = set()
        reach = {}   # file -> the files it includes

        def includes(path):
            if path not in reach:
                reach[path] = []
                try:
                    text = (self.root / path).read_text(encoding="utf-8", errors="replace")
                except OSError:
                    return reach[path]
                for name in INCLUDE.findall(text):
                    target = self._resolve(path, name)
                    if target:
                        reach[path].append(target)
            return reach[path]
        for src, (shared, ms) in list(self.refs.items()):
            if not src.endswith(SOURCE_SUFFIXES):
                continue
            seen, todo = set(), [src]
            while todo:
                f = todo.pop()
                for h in includes(f):
                    if h in seen:
                        continue
                    seen.add(h)
                    todo.append(h)
                    s0, m0 = self.included.get(h, (False, set()))
                    self.included[h] = (s0 or shared, m0 | ms)

    def _add(self, path, owner):
        shared, ms = self.refs.get(path, (False, set()))
        if owner is SHARED:
            shared = True
        else:
            ms = ms | owner
        self.refs[path] = (shared, ms)

    def _path(self, tok, here):
        """The repository path a CMake word names, or None."""
        for var, base in (("${CMAKE_CURRENT_SOURCE_DIR}/", ""), ("${CMAKE_SOURCE_DIR}/", ""),
                          ("${PROJECT_SOURCE_DIR}/", ""), ("${CMAKE_CURRENT_LIST_DIR}/", posixpath.dirname(here))):
            if tok.startswith(var):
                tok = posixpath.join(base, tok[len(var):])
                break
        if "$" in tok or "*" in tok or "/" not in tok:
            return None
        tok = posixpath.normpath(tok)
        return tok if tok.split("/")[0] in TOP_DIRS else None

    def _read(self, rel, frames):
        key = (rel, json.dumps([[k, sorted(m) if m else None] for k, m in frames]))
        if key in self.seen:
            return
        self.seen.add(key)
        self._add(rel, owner_of(frames))
        try:
            text = (self.root / rel).read_text(encoding="utf-8")
        except FileNotFoundError:
            return
        frames = list(frames)
        base = len(frames)
        for name, args in commands(text):
            if name == "if":
                frames.append(condition(args, self.by_upper))
            elif name == "elseif":
                if len(frames) > base:
                    kind = frames[-1][0]
                    frames[-1] = ("shared", None) if kind != "plain" else condition(args, self.by_upper)
            elif name == "else":
                if len(frames) > base and frames[-1][0] != "plain":
                    frames[-1] = ("shared", None)
            elif name == "endif":
                if len(frames) > base:
                    frames.pop()
            elif name == "while":
                frames.append(("plain", None))
            elif name == "endwhile":
                if len(frames) > base:
                    frames.pop()
            else:
                owner = owner_of(frames)
                toks = tokens(args)
                for t in toks:
                    p = self._path(t, rel)
                    if p:
                        self._add(p, owner)
                if name == "include" and toks:
                    p = self._path(toks[0], rel)
                    if p and p.endswith(".cmake"):
                        self._read(p, frames)

    def _walk(self, path, floor=1):
        """The owner a path takes from the nearest folder around it that holds a ref: the files in the folder itself, else
        everything below it. False when no folder does."""
        parts = path.split("/")
        for k in range(len(parts) - 1, floor - 1, -1):
            d = "/".join(parts[:k])
            if d in self.direct:
                shared, ms = self.direct[d]
            elif d in self.under:
                shared, ms = self.under[d]
            else:
                continue
            return SHARED if shared or not ms else ms
        return False

    def owner(self, path):
        """SHARED, a set of models, or False when CMake says nothing about the path or the folders around it."""
        if path in self.refs:
            shared, ms = self.refs[path]
            return SHARED if shared or not ms else ms
        if path in self.included:
            shared, ms = self.included[path]
            return SHARED if shared or not ms else ms
        for root in MODEL_DATA_ROOTS:
            if path.startswith(root):
                found = self._walk(path, root.count("/") + 1)
                if found is not False:
                    return found
                name = re.sub(r"[^a-z0-9]", "", path[len(root):].split("/")[0].lower())
                ms = self.own_models(self.model_folders.get(name, "-"))
                return ms or SHARED
        if path.startswith("include/basalt/models/"):
            # a header of a model's public folder sits with the sources of the same folder under src/models
            return self._walk("src/models/" + path[len("include/basalt/models/"):])
        return self._walk(path)

    def own_models(self, folder):
        """The models of the files below a folder that only a model compiles, empty when none."""
        out = set()
        for path, (shared, ms) in self.refs.items():
            if path.startswith(folder + "/") and not shared:
                out |= ms
        return out


# ---- classifying a change ------------------------------------------------------------------------------------------

class Plan:
    def __init__(self):
        self.everything = False
        self.shared = False
        self.arm = False
        self.models = set()
        self.held = False    # a build was held back because the pull request is a draft
        self.reasons = []    # (path, why) of the paths that made it shared or everything

    def note(self, path, why):
        if len(self.reasons) < 20:
            self.reasons.append((path, why))


def classify(files, own):
    """The Plan for a list of changed paths (a rename or a deletion lists the old path and the new one)."""
    plan = Plan()
    for path in files:
        if path.startswith(EVERYTHING):
            plan.everything = True
            plan.note(path, "builds everything")
            continue
        if path in TOOLS_RUN_BY_CPU_TESTS:
            shared, why = True, "a CPU test runs it"
        elif path.startswith(CMAKE_NAMED_PREFIXES) and not path.endswith(".py") and path in own.refs:
            owner = own.owner(path)
            if owner is SHARED:
                shared, why = True, "a CMake test or target names it"
            else:
                plan.models |= owner
                continue
        elif path.startswith(NO_BUILD) or path.endswith(NO_BUILD_SUFFIXES) or \
                (path.startswith("tools/") and path.endswith(NO_BUILD_TOOL_SUFFIXES) and not path.endswith("CMakeLists.txt")):
            continue
        else:
            owner = own.owner(path)
            if owner is False:
                shared, why = True, "no CMake file or neighbour explains it"
            elif owner is SHARED:
                shared, why = True, "a shared library or program compiles it"
            else:
                plan.models |= owner
                continue
        plan.shared = True
        plan.note(path, why)
        if path.startswith(ARM_PREFIXES) or path.endswith(ARM_SUFFIXES):
            plan.arm = True
    return plan


def entry(os_name, model):
    """One build of the matrix: the whole engine ('all') or one model alone."""
    full = model == "all"
    return {"name": f"{os_name} {'full' if full else model}", "os": os_name, "models": model,
            "cuda_version": CUDA_VERSIONS.get(os_name, ""), "cache_key": os_name,
            # one-model builds restore the full build's compiler cache and save none of their own
            "save": "true" if full else "false"}


def matrix(plan, models, event_everything, draft, deprecated=()):
    """The builds to run, as a list of entries. A draft runs none: the plan's `held` says whether it would have run any."""
    wanted = _matrix(plan, models, event_everything, deprecated)
    if draft:
        plan.held = bool(wanted)
        return []
    return wanted


def _matrix(plan, models, event_everything, deprecated):
    # Full builds omit deprecated adapters. Keep their explicit jobs when a PR touches their sources,
    # even if a shared change or the number of models would normally collapse those jobs into "all".
    everything = event_everything or plan.everything
    if everything or plan.shared or len(plan.models) >= FULL_BUILD_IN_MODEL_BUILDS:
        runners = FULL_RUNNERS if everything or plan.arm else X64_RUNNERS
        jobs = [entry(r, "all") for r in runners]
        if everything:
            jobs += [entry("ubuntu-24.04", m) for m in models if m not in deprecated]
        return jobs + [entry(r, m) for m in models if m in deprecated and m in plan.models for r in X64_RUNNERS]
    return [entry(r, m) for m in models if m in plan.models for r in X64_RUNNERS]


# ---- the command line ----------------------------------------------------------------------------------------------

def changed_files(base, head, root=ROOT):
    """Paths changed between the merge base and the head: renames as a deletion and an addition (every old and new path)."""
    for sha in (base, head):
        if not re.fullmatch(r"[0-9a-f]{40}", sha):
            sys.exit(f"not a commit id: {sha!r}")
    out = subprocess.run(["git", "-C", str(root), "diff", "--no-renames", "--name-only", "-z", f"{base}...{head}"],
                         check=True, capture_output=True).stdout
    return [p.decode("utf-8", "surrogateescape") for p in out.split(b"\0") if p]


def gh_pull(repo, number):
    out = subprocess.run(["gh", "api", f"repos/{repo}/pulls/{number}"], check=True, capture_output=True, text=True,
                         encoding="utf-8", errors="replace").stdout
    pr = json.loads(out)
    return bool(pr["draft"]), {label["name"] for label in pr["labels"]}


def output(plan_matrix, held, summary):
    lines = {"matrix": json.dumps({"include": plan_matrix}, separators=(",", ":")),
             "builds": "true" if plan_matrix else "false", "held": "true" if held else "false"}
    path = os.environ.get("GITHUB_OUTPUT")
    for k, v in lines.items():
        if path:
            with open(path, "a", encoding="utf-8") as f:
                f.write(f"{k}={v}\n")
        print(f"{k}={v}")
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(summary + "\n")


def safe(text):
    """A path for a log line: JSON-quoted and indented, so it can never start a workflow command."""
    return "  " + json.dumps(text)


def cmd_plan(args):
    models = builtin_models(ROOT)
    plan, everything, draft, why = Plan(), False, False, ""
    if args.event != "pull_request":
        everything, why = True, f"{args.event}: everything"
    else:
        draft, labels = gh_pull(args.repo, args.pr)
        files = changed_files(args.base, args.head)
        plan = classify(files, Ownership(ROOT, models))
        if FULL_CI_LABEL in labels:
            everything = True
        print(f"{len(files)} changed file(s); draft={draft}; {FULL_CI_LABEL} label={FULL_CI_LABEL in labels}")
    build = matrix(plan, models, everything, draft, model_list(ROOT, "BASALT_DEPRECATED_MODELS"))
    if draft:
        tier = "draft: its builds run once it is marked ready" if plan.held else "draft: no build needed"
    elif everything:
        tier = why or "everything"
    elif plan.shared:
        tier = "shared code: full build" + (" and the Arm64 builds" if plan.arm else "")
    elif plan.models:
        tier = "models: " + ", ".join(sorted(plan.models)) if len(plan.models) < FULL_BUILD_IN_MODEL_BUILDS else \
            "many models: full build"
    else:
        tier = "no native code: no builds"
    for path, reason in plan.reasons:
        print(f"{reason}:")
        print(safe(path))
    print(f"{tier}; {len(build)} build job(s)")
    output(build, plan.held, f"### ci plan\n\n{tier}: {len(build)} build job(s)\n")
    return 0


def cmd_explain(args):
    models = builtin_models(ROOT)
    own = Ownership(ROOT, models)
    for path in args.paths:
        plan = classify([path], own)
        what = ("everything" if plan.everything else
                "shared" + (" +arm" if plan.arm else "") if plan.shared else
                "models " + ",".join(sorted(plan.models)) if plan.models else "no build")
        print(f"{what}\t{path}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--event", required=True)
    p.add_argument("--repo")
    p.add_argument("--pr")
    p.add_argument("--base")
    p.add_argument("--head")
    e = sub.add_parser("explain")
    e.add_argument("paths", nargs="+")
    args = ap.parse_args(argv)
    if args.cmd == "plan" and args.event == "pull_request":
        if not (args.repo and args.pr and args.base and args.head):
            ap.error("a pull_request plan needs --repo, --pr, --base and --head")
        if not (re.fullmatch(r"[0-9]+", args.pr) and re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", args.repo)):
            ap.error("--pr is a number and --repo is OWNER/NAME")
    return cmd_plan(args) if args.cmd == "plan" else cmd_explain(args)


if __name__ == "__main__":
    sys.exit(main())
