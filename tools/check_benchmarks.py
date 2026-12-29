#!/usr/bin/env python3
"""Validate the community run files (stdlib only). Exits 1 with per-file messages.

    check_benchmarks.py [--fix] [DIR]       DIR is docs/community by default

DIR holds preset.json and runs/<model slug>/<id>.json, one row per file. Every file must be in the house format, named
by its content and in the folder of its model's slug, and no two files may hold the same setup.
--fix rewrites the files that are valid JSON in the house format, then validates.
"""
import hashlib
import json
import math
import os
import re
import sys
from fractions import Fraction

REQUIRED = {"submitter", "date", "commit", "preset", "model", "gpus", "ram_gib", "os",
            "quant", "kv", "prefill_16k_tps", "prefill_64k_tps", "decode_tps"}
TESTS = ("conv", "struct", "prose")   # the decode fixtures of the preset
TEST_TPS = tuple(f"decode_{t}_tps" for t in TESTS)
TEST_ACCEPT = tuple(f"accept_{t}_pct" for t in TESTS)
TEST_DRAFT = tuple(f"draft_len_{t}" for t in TESTS)
SSD_EXPERT_KEYS = ("ssd_experts", "ssd_experts_gib")   # where the routed experts live; recorded, no part of a row's id or setup
OPTIONAL = {"notes", "cpu", "ram_gbps", "ple_io", "engine_args", "engine_version", *TEST_TPS, *TEST_ACCEPT, *TEST_DRAFT, *SSD_EXPERT_KEYS}
GPU_KEYS = {"name", "vram_gib", "power_w", "pcie", "h2d_gbps", "sm_mhz", "mem_mhz"}
MAX_ENGINE_ARGS = 300
PCIE = re.compile(r"[1-9](\.0)? x(1|2|4|8|16|32)")
PLACEHOLDER = "YOUR_NAME"
CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]")
SYSTEMS = ("Linux", "Windows", "WSL2")
MODELS = ("Qwen3.8-Flash-Next", "Qwen3.8-27B", "Qwen3.6-35B-A3B", "Qwen4-35B-A3B", "DeepSeek-V4.1-Flash", "Hy4-flash", "Inkling-2-Mini", "ERNIE-5.5-Flash",
          "Gemma-4-26B-A4B", "Gemma-4-31B", "Gemma-4-12B", "GLM-5.3-Flash", "Mistral-5-Nano",
          "Muse-Glimmer-1.5-30B", "Hy4.1-flash")   # the model names of src/models/registry_table.cpp (tools/test_model_registry.py compares)
KV_FORMATS = ("fp16", "int8", "nvfp4", "q4_0", "k8v4", "k8v5", "fp8+fp4", "fp8", "f32")  # the cache formats the engine reports (DeepSeek --kv fp8 is fp8+fp4)
PLE_MODES = ("direct", "ram")  # --ple-io modes reported by models with a PLE/Engram n-gram table


def _reject_constant(token):
    raise ValueError(f"non-finite JSON constant {token!r}")


def loads_strict(text):
    return json.loads(text, parse_constant=_reject_constant)


def is_num(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    try:
        return math.isfinite(v)
    except OverflowError:
        return False


def is_pos(v):
    return is_num(v) and v > 0


def is_ssd(row):
    """True when the row records routed experts only the file holds. A missing or zero field draws no spill note."""
    v = row.get("ssd_experts")
    return isinstance(v, int) and not isinstance(v, bool) and v > 0


def is_text(v):
    return isinstance(v, str) and v.strip() != ""


def check_gpu(g, k, err):
    if not isinstance(g, dict):
        err(f"gpus[{k}] must be an object")
        return
    for key in sorted(set(g) - GPU_KEYS):
        err(f"gpus[{k}]: unknown key '{key}'")
    if not is_text(g.get("name")):
        err(f"gpus[{k}].name must be a non-empty string")
    for key in ("vram_gib", "power_w"):
        if not is_pos(g.get(key)):
            err(f"gpus[{k}].{key} must be a number > 0")
    if "pcie" in g and not (isinstance(g["pcie"], str) and PCIE.fullmatch(g["pcie"])):
        err(f"gpus[{k}].pcie must look like '5.0 x16'")
    if "h2d_gbps" in g and not is_pos(g["h2d_gbps"]):
        err(f"gpus[{k}].h2d_gbps must be a number > 0")
    for key in ("sm_mhz", "mem_mhz"):
        if key in g and (isinstance(g[key], bool) or not isinstance(g[key], int) or g[key] <= 0):
            err(f"gpus[{k}].{key} must be an integer > 0")


def check_row(r, err):
    if not isinstance(r, dict):
        err("row must be an object")
        return
    for key in sorted(REQUIRED - set(r)):
        err(f"missing required key '{key}'")
    if "link" in r:
        err("'link' is no longer a field; remove it")
    for key in sorted(set(r) - REQUIRED - OPTIONAL - {"link"}):
        err(f"unknown key '{key}'")
    if "submitter" in r:
        if not is_text(r["submitter"]):
            err("submitter must be a non-empty string")
        elif r["submitter"].strip().upper() == PLACEHOLDER:
            err(f"submitter is still the placeholder {PLACEHOLDER}; use the name you want shown")
        elif len(r["submitter"]) > 40:
            err("submitter must be at most 40 characters")
        elif CONTROL.search(r["submitter"]):
            err("submitter must not contain control characters")
        elif re.search(r"\s", r["submitter"]):
            err("submitter must be one name with no spaces")
    if "date" in r:
        d = r["date"]
        ok = isinstance(d, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", d)
        if ok:
            try:
                import datetime
                datetime.date.fromisoformat(d)
            except ValueError:
                ok = False
        if not ok:
            err("date must be a real date as YYYY-MM-DD")
    if "commit" in r and not (isinstance(r["commit"], str) and re.fullmatch(r"[0-9a-fA-F]{7,40}", r["commit"])):
        err("commit must be 7-40 hex characters")
    if "preset" in r and not is_text(r["preset"]):
        err("preset must be a non-empty string")
    if "engine_version" in r and not (is_text(r["engine_version"]) and len(r["engine_version"]) <= 64 and not CONTROL.search(r["engine_version"])):
        err("engine_version must be a non-empty version string of at most 64 characters, without control characters")
    if "gpus" in r:
        g = r["gpus"]
        if not isinstance(g, list) or not g:
            err("gpus must be a non-empty list")
        else:
            for k, x in enumerate(g):
                check_gpu(x, k, err)
    for key in ("ram_gib", "prefill_16k_tps", "prefill_64k_tps", "decode_tps", *TEST_TPS, *TEST_DRAFT):
        if key in r and not is_pos(r[key]):
            err(f"{key} must be a number > 0")
    # Total tokens / total time is a time-weighted mean. Rounding can put it on either endpoint.
    if all(is_pos(r.get(k)) for k in ("decode_tps", *TEST_TPS)):
        rates = [r[k] for k in TEST_TPS]
        if not min(rates) <= r["decode_tps"] <= max(rates):
            err("decode_tps must be within the range of the three decode fixture rates")
    for key in TEST_ACCEPT:
        if key in r and not (is_num(r[key]) and 0 <= r[key] <= 100):
            err(f"{key} must be a number from 0 to 100")
    if "ssd_experts" in r and (isinstance(r["ssd_experts"], bool) or not isinstance(r["ssd_experts"], int) or r["ssd_experts"] < 0):
        err("ssd_experts must be an integer >= 0")
    if "ssd_experts_gib" in r and not is_pos(r["ssd_experts_gib"]):
        err("ssd_experts_gib must be a number > 0")
    # The regime is stated, never implied: the GiB figure carries the count it describes, and a run reading
    # experts from the file says how many and how much.
    if "ssd_experts_gib" in r and "ssd_experts" not in r:
        err("a row with ssd_experts_gib must report ssd_experts")
    if is_ssd(r) and not is_pos(r.get("ssd_experts_gib")):
        err("ssd_experts > 0 requires ssd_experts_gib to be a number > 0")
    if "engine_args" in r and not (is_text(r["engine_args"]) and len(r["engine_args"]) <= MAX_ENGINE_ARGS and not CONTROL.search(r["engine_args"])):
        err(f"engine_args must be a non-empty string of at most {MAX_ENGINE_ARGS} characters, without control characters")
    elif "engine_args" in r and isinstance(r.get("gpus"), list):
        check_gpu_args(r["engine_args"], len(r["gpus"]), err)
    if "ram_gbps" in r and not is_pos(r["ram_gbps"]):
        err("ram_gbps must be a number > 0")
    if "cpu" in r and not (is_text(r["cpu"]) and len(r["cpu"]) <= 80 and not CONTROL.search(r["cpu"])):
        err("cpu must be a non-empty string of at most 80 characters, without control characters")
    if "os" in r and r["os"] not in SYSTEMS:
        err("os must be one of " + ", ".join(SYSTEMS))
    if "quant" in r and not is_text(r["quant"]):
        err("quant must be a non-empty string")
    if "model" in r and r["model"] not in MODELS:
        err("model must be one of " + ", ".join(MODELS))
    if "kv" in r and r["kv"] not in KV_FORMATS:
        err("kv must be one of " + ", ".join(KV_FORMATS))
    if "ple_io" in r and r["ple_io"] not in PLE_MODES:
        err("ple_io must be one of " + ", ".join(PLE_MODES))
    if "notes" in r and not (isinstance(r["notes"], str) and len(r["notes"]) <= 200):
        err("notes must be a string of at most 200 characters")


ROW_ORDER = ("submitter", "date", "commit", "engine_version", "preset", "model", "gpus", "ram_gib", "cpu", "ram_gbps", "os",
             "quant", "kv", "ple_io", "prefill_16k_tps", "prefill_64k_tps", "decode_tps", *TEST_TPS, *TEST_ACCEPT, *TEST_DRAFT,
             *SSD_EXPERT_KEYS, "engine_args", "notes")
GPU_ORDER = ("name", "vram_gib", "power_w", "pcie", "h2d_gbps", "sm_mhz", "mem_mhz")
RUNS_DIR = "runs"
PRESET_FILE = "preset.json"
DEFAULT_DIR = "docs/community"
ID_LEN = 12
FIX_HINT = "python3 tools/check_benchmarks.py --fix"


def ordered(d, order):
    """Known keys in the fixed order, unknown keys after them in file order."""
    if not isinstance(d, dict):
        return d
    return {**{k: d[k] for k in order if k in d}, **{k: v for k, v in d.items() if k not in order}}


def canonical_row(row):
    """The one accepted form of a run file: fixed key order, 2-space indent, one trailing newline."""
    row = ordered(row, ROW_ORDER)
    if isinstance(row, dict) and isinstance(row.get("gpus"), list):
        row["gpus"] = [ordered(g, GPU_ORDER) for g in row["gpus"]]
    return json.dumps(row, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def canonical_preset(preset):
    return json.dumps({"preset": preset}, indent=2, ensure_ascii=False) + "\n"


def lower_ascii(s):
    """Case folding that C++ (community_row.cpp) reproduces exactly: ASCII letters only."""
    return "".join(chr(ord(c) + 32) if "A" <= c <= "Z" else c for c in s)


def model_slug(model):
    """The folder of a model's runs: its name in ASCII lower case."""
    return lower_ascii(model)


def engine_tokens(args):
    """Keep a comma-separated card or share list together, including when the commas have spaces around them."""
    tokens = []
    for part in args.split():
        # As in raw_gpu_layout in community_row.cpp, join only parts of a value, never a flag and its value.
        if tokens and len(tokens) % 2 == 0 and (tokens[-1].endswith(",") or part.startswith(",")):
            tokens[-1] += part
        else:
            tokens.append(part)
    return tokens


def share_ratio(csv):
    """Return the exact integer ratio in card order, or None for an invalid list of positive decimal weights."""
    if len(csv) > MAX_ENGINE_ARGS or "," not in csv:
        return None
    values = csv.split(",")
    # Bound exponents before expanding them, using the same positive finite range as the engine.
    if not all(re.fullmatch(r"\+?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", s)
               and 0 < float(s) < math.inf for s in values):
        return None
    parts = [Fraction(s) for s in values]
    unit = math.lcm(*(v.denominator for v in parts))
    weights = [v.numerator * (unit // v.denominator) for v in parts]
    if min(weights) / sum(weights) == 0:
        return None
    divisor = math.gcd(*weights)
    return ",".join(str(w // divisor) for w in weights)


GPU_FLAGS = {"--gpu": re.compile(r"[0-9]{1,4}(,[0-9]{1,4})*").fullmatch,
             "--gpu-mode": re.compile("peer|split|tensor").fullmatch, "--gpu-share": share_ratio}


def check_gpu_args(args, count, err):
    """Older runs can omit GPU flags. Each flag present must describe the recorded list of cards."""
    tokens = engine_tokens(args)
    flags = {}
    for i in range(0, len(tokens), 2):
        key = tokens[i]
        if key not in GPU_FLAGS:
            continue
        if key in flags:
            return err(f"engine_args repeats {key}")
        if i + 1 == len(tokens) or not GPU_FLAGS[key](tokens[i + 1]):
            return err(f"engine_args has a missing or invalid value for {key}")
        flags[key] = tokens[i + 1]
    if "--gpu" in flags:
        cards = flags["--gpu"].split(",")
        if len(cards) != count or len(set(map(int, cards))) != count:
            err("--gpu needs one distinct card number per entry in gpus")
    if count < 2 and ("--gpu-mode" in flags or "--gpu-share" in flags):
        err("--gpu-mode and --gpu-share need at least two cards in gpus")
    if "--gpu-share" in flags and flags["--gpu-share"].count(",") + 1 != count:
        err("--gpu-share needs one positive number per card in gpus")


def raw_gpu_layout(row):
    """The preset's mode and shares as recorded, without spaces around commas. Missing flags stay empty."""
    args = row.get("engine_args")
    tokens = engine_tokens(args) if isinstance(args, str) else []
    flags = dict(zip(tokens[::2], tokens[1::2]))
    return flags.get("--gpu-mode", ""), flags.get("--gpu-share", "")


def gpu_layout(row):
    mode, shares = raw_gpu_layout(row)
    return mode, share_ratio(shares) or shares


def row_id(row, *, layout=None):
    """The first ID_LEN hex digits of the sha256 of the setup, including the GPU layout when specified.
    The text hashed is a compact JSON array, numbers as "%.0f" and strings quoted as json_quote in community_row.cpp
    does, so the bench computes the same id."""
    def q(v):
        return json.dumps(v if isinstance(v, str) else "", ensure_ascii=False)

    def n(v):
        return "%.0f" % v if is_num(v) else ""
    gpus = row.get("gpus")
    gpus = [g for g in gpus if isinstance(g, dict)] if isinstance(gpus, list) else []
    sub = row.get("submitter")
    parts = [q(lower_ascii(sub) if isinstance(sub, str) else ""), q(row.get("model")), q(row.get("quant")), q(row.get("cpu")),
             n(row.get("ram_gib")), q(row.get("os")),
             "[" + ",".join(f"[{q(g.get('name'))},{n(g.get('vram_gib'))},{n(g.get('power_w'))}]" for g in gpus) + "]"]
    if layout is None:
        layout = gpu_layout(row)
    if any(layout):
        parts.extend(q(value) for value in layout)
    text = "[" + ",".join(parts) + "]"
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()[:ID_LEN]


def run_path(row, *, layout=None):
    """<model slug>/<id>.json for a new file, relative to the runs folder."""
    return f"{model_slug(row['model'])}/{row_id(row, layout=layout)}.json"


def matches_run_path(row, path, *, allow_legacy=True):
    """Existing runs can have an id made without a layout or with the original, unreduced weights."""
    if path == run_path(row):
        return True
    return allow_legacy and (path == run_path(row, layout=("", "")) or path == run_path(row, layout=raw_gpu_layout(row)))


def same_setup(a, b):
    """True when two rows are one setup: submitter (ASCII case-insensitive), model, quant, every GPU (name, vram_gib,
    power_w, in order), cpu, ram_gib, os and GPU layout all match. Missing hardware fields match. An unspecified
    layout matches only another unspecified layout. The preset fixes kv, so it is not compared."""
    def eq(x, y):
        if x is None or y is None:
            return True
        if isinstance(x, str) and isinstance(y, str):
            return x == y
        return is_num(x) and is_num(y) and x == y
    sa, sb = a.get("submitter"), b.get("submitter")
    if isinstance(sa, str) and isinstance(sb, str):
        sa, sb = lower_ascii(sa), lower_ascii(sb)
    if not all(eq(x, y) for x, y in ((sa, sb), *((a.get(k), b.get(k)) for k in ("model", "quant", "cpu", "ram_gib", "os")))):
        return False
    if gpu_layout(a) != gpu_layout(b):
        return False
    ga, gb = a.get("gpus"), b.get("gpus")
    if isinstance(ga, list) and isinstance(gb, list):
        if len(ga) != len(gb):
            return False
        for x, y in zip(ga, gb):
            if not (isinstance(x, dict) and isinstance(y, dict)) or not all(eq(x.get(k), y.get(k)) for k in ("name", "vram_gib", "power_w")):
                return False
    return True


def read_text(path):
    with open(path, encoding="utf-8", newline="") as f:
        return f.read()


def write_text(path, text):
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)


def list_runs(root):
    """(relative path, absolute path) of every entry under root/runs, sorted; problems for what is not a run file."""
    found, problems = [], []
    base = os.path.join(root, RUNS_DIR)
    if not os.path.isdir(base):
        return found, [f"{RUNS_DIR}: the runs folder is missing"]
    for slug in sorted(os.listdir(base)):
        d = os.path.join(base, slug)
        rel = f"{RUNS_DIR}/{slug}"
        if not os.path.isdir(d):
            problems.append(f"{rel}: only model folders belong directly in {RUNS_DIR}/")
            continue
        for name in sorted(os.listdir(d)):
            full = os.path.join(d, name)
            if os.path.isfile(full) and re.fullmatch(r"[0-9a-f]{%d}\.json" % ID_LEN, name):
                found.append((f"{rel}/{name}", full))
            else:
                problems.append(f"{rel}/{name}: not a run file (<{ID_LEN} hex digits>.json)")
    return found, problems


def check_file(rel, text, err):
    """Validate one run file's text; returns the row when it parsed to an object."""
    try:
        row = loads_strict(text)
    except ValueError as e:
        err(f"not valid JSON: {e}")
        return None
    if not isinstance(row, dict):
        err("the file must hold one row object")
        return None
    problems = []
    check_row(row, problems.append)
    for p in problems:
        err(p)
    if not problems:
        if not matches_run_path(row, rel.split("/", 1)[1]):
            err(f"the file belongs at {RUNS_DIR}/{run_path(row)} (the model's folder and the id of its setup)")
    if text != canonical_row(row):
        err(f"not in the house format; run: {FIX_HINT}")
    return row


def check_dir(root, fix=False):
    """Validate root. Returns (problems, rows) where rows is [(relative path, row)] of the files that parsed."""
    problems, rows = [], []
    found, stray = list_runs(root)
    problems += stray
    rewritten = 0
    for rel, full in found:
        text = read_text(full)
        if fix:
            try:
                parsed = loads_strict(text)
            except ValueError:
                parsed = None
            if isinstance(parsed, dict) and text != canonical_row(parsed):
                text = canonical_row(parsed)
                write_text(full, text)
                rewritten += 1
        row = check_file(rel, text, lambda m, rel=rel: problems.append(f"{rel}: {m}"))
        if row is not None:
            rows.append((rel, row))
    pp = os.path.join(root, PRESET_FILE)
    try:
        text = read_text(pp)
        data = loads_strict(text)
        if not isinstance(data, dict) or set(data) != {"preset"} or not is_text(data["preset"]):
            problems.append(f"{PRESET_FILE}: must be an object with one key, 'preset', a non-empty string")
        elif text != canonical_preset(data["preset"]):
            if fix:
                write_text(pp, canonical_preset(data["preset"]))
                rewritten += 1
            else:
                problems.append(f"{PRESET_FILE}: not in the house format; run: {FIX_HINT}")
    except (OSError, ValueError) as e:
        problems.append(f"{PRESET_FILE}: {e}")
    # Only rows of one submitter and model can match.
    buckets = {}
    for rel, row in rows:
        if isinstance(row.get("submitter"), str):
            buckets.setdefault((row.get("model"), lower_ascii(row["submitter"])), []).append((rel, row))
    for group in buckets.values():
        for i, (rel, row) in enumerate(group):
            first = next((o for o, orow in group[:i] if same_setup(orow, row)), None)
            if first is not None:
                problems.append(f"{rel}: same submitter, model, quant and hardware as {first}: update that run (the same file) instead")
    if fix and rewritten:
        print(f"{rewritten} file(s) rewritten in the house format")
    return problems, rows


def main(argv):
    args = argv[1:]
    fix = "--fix" in args
    args = [a for a in args if a != "--fix"]
    root = args[0] if args else DEFAULT_DIR
    problems, rows = check_dir(root, fix)
    for p in problems:
        print(f"{root}/{p}")
    if problems:
        return 1
    print(f"{root}: ok, {len(rows)} runs")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
