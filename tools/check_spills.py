#!/usr/bin/env python3
"""Fails when a kernel's stack frame grows past tools/spill_baseline.txt.

The build's CUDA objects are inspected with `cuobjdump
--dump-resource-usage`; each kernel's identity is its demangled name
(anonymous-namespace and translation-unit hashes normalized away, so an
unrelated edit to the same file does not rename it) and its value is the
largest STACK frame over every object and architecture in the build.
The baseline lists kernels with a nonzero frame. A kernel missing from
the baseline counts as 0, so a newly spilling kernel fails the gate
until the baseline is regenerated in the same change (`--update`); a
selective single-model build checks its subset against the full
baseline, and baseline entries the build does not contain are ignored.
`--update` preserves those uninspected entries: a selective or
single-architecture regeneration updates only the kernels it inspected
and cannot drop allowances it never saw. The baseline header records
the architectures its allowances span; `--update` may lower or drop an
inspected allowance only when the build covers every recorded
architecture, otherwise it preserves the shared maxima and only
raises allowances.
Objects from test targets (paths under a target's `tests/` tree) are
not inspected: the gate covers the shipped engine's kernels.

`STACK` is the kernel's stack-frame size in bytes: spill reloads, but
also deliberate local arrays. This is a ratchet on growth, not a claim
that every nonzero frame is a spill.

--resources FILE writes CSV maxima per architecture, object and kernel. REG is a register count,
STACK, static SHARED and LOCAL are bytes. --compare-resources FILE prints changes from a prior
CSV for the same build layout and demangler. The reports reuse the stack scan and do not change
its thresholds. Compare builds with the same compiler to isolate source changes.
Inspection failures (no cuobjdump, a failed subprocess, no kernels
found, a baseline written under a different name mode) exit nonzero:
the gate never passes by inspecting nothing.
"""
import argparse
import concurrent.futures
import csv
import os
import pathlib
import re
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_BASELINE = ROOT / "tools" / "spill_baseline.txt"

FUNCTION = re.compile(r"^\s*Function (.+):$")
USAGE = re.compile(r"REG:(\d+)\s+STACK:(\d+)")
EXTRA = re.compile(r"SHARED:(\d+)\s+LOCAL:(\d+)")
GLOBAL_NS = re.compile(r"_GLOBAL__N__[0-9a-f]+_")
TU_HASH = re.compile(r"_[0-9a-f]{8,}(?=[A-Za-z])")
ARCH = re.compile(r"^arch = (\S+)$", re.MULTILINE)


def find_cuobjdump():
    found = shutil.which("cuobjdump")
    if found:
        return found
    nvcc = shutil.which("nvcc")
    if nvcc:
        sibling = pathlib.Path(nvcc).resolve().parent / "cuobjdump"
        if sibling.exists():
            return str(sibling)
    for cand in sorted(pathlib.Path("/usr/local").glob("cuda*/bin/cuobjdump")):
        return str(cand)
    raise RuntimeError("cuobjdump not found (looked on PATH, beside nvcc, in /usr/local/cuda*/bin)")


def demangler():
    for name in ("c++filt", "llvm-cxxfilt"):
        found = shutil.which(name)
        if found:
            return found, "demangled"
    return None, "mangled"


def normalize_mangled(name):
    # Fallback identity when no demangler is available: drop the
    # anonymous-namespace hash and the per-file hash the mangling embeds.
    # Less readable than the demangled form and liable to churn when the
    # file's contents change; the baseline header records the mode so a
    # demangled baseline is never compared against mangled names.
    name = GLOBAL_NS.sub("", name)
    name = TU_HASH.sub("", name, count=1)
    return name


def normalize_demangled(name):
    # c++filt keeps the anonymous namespace's literal text, which is
    # stable; drop clone suffixes and collapse leftover whitespace.
    name = re.sub(r"\s*\[(?:clone|part|isra|constprop)[^\]]*\]\s*$", "", name)
    return " ".join(name.split())


def demangle_all(names, tool):
    if tool is None:
        return {n: normalize_mangled(n) for n in names}
    res = subprocess.run([tool], input="\n".join(names) + "\n",
                         capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"{tool} failed: {res.stderr.strip() or res.returncode}")
    out = res.stdout.splitlines()
    if len(out) != len(names):
        raise RuntimeError(f"{tool} returned {len(out)} names for {len(names)} inputs")
    return {n: normalize_demangled(d) for n, d in zip(names, out)}


def parse_resource_usage(text, rows=None):
    """Mangled kernel name -> largest STACK frame in one object's output."""
    found = {}
    current = arch = None
    for line in text.splitlines():
        if line.startswith("arch = "):
            arch = line.split("=", 1)[1].strip()
            current = None
            continue
        m = FUNCTION.match(line)
        if m:
            current = m.group(1)
            continue
        if current is not None:
            u = USAGE.search(line)
            if u:
                if rows is not None:
                    extra = EXTRA.search(line)
                    if not arch or not extra:
                        raise RuntimeError(f"incomplete resource usage for {current}: {line}")
                    rows.append((arch, current, tuple(map(int, u.groups() + extra.groups()))))
                stack = int(u.group(2))
                if stack > found.get(current, -1):
                    found[current] = stack
                current = None
    return found


def parse_architectures(text):
    """Architectures (`arch = sm_120` lines) in one object's output."""
    return set(ARCH.findall(text))


def scan_object(tool, obj, rows=None):
    res = subprocess.run([tool, "--dump-resource-usage", str(obj)],
                         capture_output=True, text=True, errors="replace", check=False)
    if res.returncode != 0:
        msg = res.stderr.strip() or f"exit status {res.returncode}"
        raise RuntimeError(f"{tool} failed on {obj}: {msg}")
    return parse_resource_usage(res.stdout, rows), parse_architectures(res.stdout)


def collect(build, tool, resources=None):
    # Prefer source-qualified CUDA objects. A plain .obj glob also finds host-only files that cuobjdump rejects.
    objs = sorted(obj for suffix in ("*.cu.o", "*.cu.obj") for obj in build.rglob(suffix))
    if not objs:
        objs = sorted(build.rglob("*.obj"))
    objs = [o for o in objs
            if not (o.relative_to(build).as_posix().startswith("CMakeFiles/")
                    and "/tests/" in o.relative_to(build).as_posix())]
    if not objs:
        raise RuntimeError(f"no CUDA object files (*.cu.o, *.cu.obj or *.obj) found under {build}")
    rows = [[] if resources is not None else None for _ in objs]
    with concurrent.futures.ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as pool:
        parts = list(pool.map(lambda o, r: scan_object(tool, o, r), objs, rows))
    if resources is not None:
        resources.extend((o.relative_to(build).as_posix(), r) for o, r in zip(objs, rows))
    merged = {}
    archs = set()
    for part, part_archs in parts:
        archs |= part_archs
        for name, stack in part.items():
            if stack > merged.get(name, -1):
                merged[name] = stack
    if not merged:
        raise RuntimeError(f"no kernels found under {build} (cuobjdump reported none)")
    return merged, archs


def _arch_key(arch):
    return [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", arch)], arch


def format_table(table, mode, archs=None):
    lines = [f"# spill baseline: {mode}"]
    if archs:
        lines.append("# spill architectures: " + ",".join(sorted(archs, key=_arch_key)))
    for name in sorted(table):
        if table[name] > 0:
            lines.append(f"{table[name]}\t{name}")
    return "\n".join(lines) + "\n"


def parse_baseline(text):
    mode = None
    archs = None
    table = {}
    for line in text.splitlines():
        if line.startswith("# spill baseline:"):
            mode = line.split(":", 1)[1].strip()
        elif line.startswith("# spill architectures:"):
            archs = {a.strip() for a in line.split(":", 1)[1].split(",") if a.strip()}
        elif line and not line.startswith("#"):
            stack, sep, name = line.partition("\t")
            if not sep:
                raise RuntimeError(f"malformed baseline line (expected '<bytes>\\t<kernel>'): {line!r}")
            table[name] = int(stack)
    if mode is None:
        raise RuntimeError("baseline has no '# spill baseline: <mode>' header")
    return mode, table, archs


def covers(baseline_archs, current_archs):
    """True when the current build inspected every architecture the
    baseline allowances span. A baseline without an architectures
    header proves nothing, so it never covers."""
    return bool(baseline_archs) and baseline_archs <= current_archs


def updated_table(current, old, complete=False):
    """The baseline after `--update`.

    Complete (the build covered every recorded architecture): inspected
    kernels take their current values (a kernel now at zero drops out)
    and uninspected entries are preserved. Partial (the default): the
    baseline is a per-kernel maximum over architectures, so a build
    that saw only some of them must not lower or drop an allowance
    another architecture may still need; inspected kernels keep
    max(old, current)."""
    if complete:
        merged = {name: stack for name, stack in old.items() if name not in current}
        merged.update({name: stack for name, stack in current.items() if stack > 0})
        return merged
    merged = dict(old)
    for name, stack in current.items():
        merged[name] = max(merged.get(name, 0), stack)
    return {name: stack for name, stack in merged.items() if stack > 0}


def offenders(current, baseline):
    bad = []
    for name in sorted(current):
        allowed = baseline.get(name, 0)
        if current[name] > allowed:
            bad.append((name, current[name], allowed))
    return bad


FIELDS = ("REG", "STACK", "SHARED", "LOCAL")
COLUMNS = ("architecture", "object", "kernel", *FIELDS)


def resource_table(parts, names):
    """Per-field maxima for repeated definitions of the same function within a single object and architecture."""
    table = {}
    for obj, rows in parts:
        for arch, mangled, values in rows:
            key = arch, obj, names[mangled]
            if key in table:
                values = tuple(map(max, table[key], values))
            table[key] = values
    return table


def write_resources(path, table):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(COLUMNS)
        for key in sorted(table):
            writer.writerow((*key, *table[key]))


def compare_resources(path, table):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader, None) != list(COLUMNS):
            raise ValueError(f"{path}: expected a --resources CSV header")
        old = {}
        for row in reader:
            key = tuple(row[:3])
            if len(row) != len(COLUMNS) or key in old:
                raise ValueError(f"{path}: invalid or duplicate resource row {reader.line_num}")
            old[key] = tuple(map(int, row[3:]))
    common = old.keys() & table.keys()
    changed = 0
    for key in sorted(common):
        diff = [f"{field} {a} -> {b}" for field, a, b in zip(FIELDS, old[key], table[key]) if a != b]
        if diff:
            changed += 1
            print(f"{key[0]} {key[1]} {key[2]}: {', '.join(diff)}")
    print(f"resources: {len(common)} matched, {changed} changed, "
          f"{len(table) - len(common)} added, {len(old) - len(common)} removed")


def main(argv=None):
    argv = sys.argv if argv is None else argv
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("build", type=pathlib.Path)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--update", action="store_true")
    action.add_argument("--list", action="store_true")
    parser.add_argument("--baseline", type=pathlib.Path, default=DEFAULT_BASELINE)
    parser.add_argument("--resources", type=pathlib.Path, metavar="CSV", help="write per-architecture resource maxima")
    parser.add_argument("--compare-resources", type=pathlib.Path, metavar="CSV", help="show changes from a prior report")
    try:
        args = parser.parse_args(argv[1:])
        if args.list and args.compare_resources:
            parser.error("--compare-resources would mix diagnostics into --list output")
        if args.resources and args.resources.resolve() in {p.resolve() for p in
                (args.baseline, DEFAULT_BASELINE, args.compare_resources) if p}:
            parser.error("resource output must be separate from the baseline and comparison input")
    except SystemExit as exc:
        return exc.code
    build, update, listing, baseline_path = args.build, args.update, args.list, args.baseline
    if not build.is_dir():
        print(f"build directory not found: {build}", file=sys.stderr)
        return 1
    try:
        tool = find_cuobjdump()
        dem_tool, mode = demangler()
        resources = [] if args.resources or args.compare_resources else None
        raw, current_archs = collect(build, tool, resources)
        names = demangle_all(sorted(raw), dem_tool)
        if dem_tool is not None and all(names[m] == m for m in names) and any(m.startswith("_Z") for m in names):
            # The demangler understood none of the names (e.g. MSVC
            # mangling through c++filt): fall back to mangled identity
            # rather than mislabeling it as demangled.
            mode = "mangled"
            names = {m: normalize_mangled(m) for m in names}
        current = {}
        for mangled, stack in raw.items():
            ident = names[mangled]
            if stack > current.get(ident, -1):
                current[ident] = stack
        if resources is not None:
            table = resource_table(resources, names)
            if args.compare_resources:
                compare_resources(args.compare_resources, table)
            if args.resources:
                write_resources(args.resources, table)
    except (RuntimeError, OSError, ValueError, csv.Error) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if listing:
        sys.stdout.write(format_table(current, mode, current_archs))
        return 0
    if update:
        old = {}
        old_archs = None
        existed = baseline_path.exists()
        if existed:
            try:
                bmode, old, old_archs = parse_baseline(baseline_path.read_text(encoding="utf-8"))
            except (OSError, RuntimeError, ValueError) as e:
                print(f"error: cannot read baseline {baseline_path}: {e}", file=sys.stderr)
                return 1
            if bmode != mode:
                print(f"error: baseline mode is {bmode!r} but this host demangles as {mode!r}; "
                      f"refusing to rewrite it from this host", file=sys.stderr)
                return 1
        complete = covers(old_archs, current_archs)
        merged = updated_table(current, old, complete)
        if not existed:
            archs_out = current_archs
        elif old_archs is None:
            archs_out = None
        else:
            archs_out = old_archs | current_archs
        baseline_path.write_text(format_table(merged, mode, archs_out), encoding="utf-8")
        nonzero = sum(1 for v in merged.values() if v > 0)
        preserved = sum(1 for name in old if name not in current)
        print(f"{baseline_path}: {nonzero} kernel(s) with a nonzero stack frame "
              f"of {len(current)} inspected, {preserved} uninspected entries preserved (mode: {mode})")
        if old and not complete:
            print("partial architecture coverage: existing allowances only raised, never lowered")
        return 0
    try:
        bmode, baseline, _archs = parse_baseline(baseline_path.read_text(encoding="utf-8"))
    except (OSError, RuntimeError, ValueError) as e:
        print(f"error: cannot read baseline {baseline_path}: {e}", file=sys.stderr)
        return 1
    if bmode != mode:
        print(f"error: baseline mode is {bmode!r} but this host demangles as {mode!r}; "
              f"regenerate the baseline with --update on a host with the matching tool", file=sys.stderr)
        return 1
    bad = offenders(current, baseline)
    for name, have, allowed in bad:
        print(f"stack grew: {have} B (baseline {allowed} B) {name}")
    if bad:
        print(f"{len(bad)} kernel(s) grew past {baseline_path.name}; "
              f"fix the kernel or regenerate the baseline with --update in the same change")
        return 1
    print(f"kernel stack frames within baseline ({len(current)} inspected, mode: {mode})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
