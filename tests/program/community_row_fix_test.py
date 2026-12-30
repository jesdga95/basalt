#!/usr/bin/env python3
"""community_row_test against tools/check_benchmarks.py: the file the bench writes is the house format byte for byte, at the path
and with the id the checker computes, and the checker's rules hold.

    community_row_fix_test.py COMMUNITY_ROW_TEST_EXE REPO_ROOT

The rows built here must match plain_row()/odd_row() in community_row_test.cpp.
"""
import copy
import json
import os
import subprocess
import sys
import tempfile
from itertools import combinations

exe, root = sys.argv[1], sys.argv[2]
sys.path.insert(0, os.path.join(root, "tools"))
import check_benchmarks as cb  # noqa: E402

checker = os.path.join(root, "tools", "check_benchmarks.py")
failed = 0


def report(name, ok, *details):
    global failed
    print(f"community_row_fix {name}: " + ("ok" if ok else "FAILED"))
    if not ok:
        failed = 1
        for d in details:
            print(d)


def row(odd=False):
    r = {"submitter": "tester", "date": "2026-10-24", "commit": "abc1234", "preset": "community-1", "model": "Qwen3.8-Flash-Next",
         "gpus": [{"name": "RTX 5090", "vram_gib": 32, "power_w": 400, "pcie": "5.0 x16", "h2d_gbps": 55.3, "sm_mhz": 2910, "mem_mhz": 14001},
                  {"name": "RTX 5060 Ti", "vram_gib": 16, "power_w": 180, "pcie": "5.0 x8", "h2d_gbps": 27.9, "sm_mhz": 2572, "mem_mhz": 14001}],
         "ram_gib": 64, "cpu": "Test CPU 9, 16 cores", "ram_gbps": 78.2, "os": "Linux", "quant": "NVFP4", "kv": "int8",
         "prefill_16k_tps": 1234.5, "prefill_64k_tps": 2345.6, "decode_tps": 345.7,
         "decode_conv_tps": 400.1, "decode_struct_tps": 500.3, "decode_prose_tps": 300.2,
         "accept_conv_pct": 62.5, "accept_struct_pct": 80.0, "draft_len_conv": 3.2, "draft_len_struct": 4.1,
         "engine_args": "--gpu 0,1 --max-context 8192 --kv int8"}
    if odd:
        r["submitter"] = "Ünï\"q\"\\☃日本"
        r["gpus"] = [{"name": "Card \"X\"\tTi", "vram_gib": 24, "power_w": 300}]
        for key in [k for k in r if k.startswith(("decode_", "accept_", "draft_len_")) and k != "decode_tps"] + ["cpu", "ram_gbps", "engine_args"]:
            del r[key]
        r["notes"] = "line\nbreak € \x01\x7f"
    return r


def read(p):
    with open(p, "rb") as f:
        return f.read()


def put(community, r, name=None):
    """Writes the row as the run file `name` (default: where it belongs) of the community folder; returns the path."""
    path = os.path.join(community, cb.RUNS_DIR, name or cb.run_path(r))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cb.write_text(path, cb.canonical_row(r))
    return path


def fresh(d, *rows):
    community = tempfile.mkdtemp(dir=d)
    cb.write_text(os.path.join(community, cb.PRESET_FILE), cb.canonical_preset("basalt-bench --community"))
    for r in rows:
        put(community, r)
    return community


def check(community, *flags):
    r = subprocess.run([sys.executable, checker, *flags, community], capture_output=True, text=True)
    return r.returncode, r.stdout


with tempfile.TemporaryDirectory() as d:
    # the bench's file is the checker's house format, at the checker's path
    for case in ("plain", "odd", "ssd"):
        r = row(case == "odd")
        if case == "ssd":
            r.update(ssd_experts=5, ssd_experts_gib=12.5)
        community = fresh(d)
        ran = subprocess.run([exe, "--apply", community, case], capture_output=True, text=True)
        want = os.path.join(community, cb.RUNS_DIR, cb.run_path(r))
        if os.path.isfile(want):
            r["engine_version"] = json.loads(read(want))["engine_version"]
        ok = ran.returncode == 0 and os.path.normpath(ran.stdout.strip()) == os.path.normpath(want) and os.path.isfile(want) and read(want) == cb.canonical_row(r).encode("utf-8")
        report(f"{case} file is the house format at the checker's path", ok, ran.stdout, ran.stderr)
        report(f"{case} file passes the checker", check(community)[0] == 0, check(community)[1])
        again = subprocess.run([exe, "--apply", community, case], capture_output=True, text=True)
        n = sum(len(fs) for _, _, fs in os.walk(os.path.join(community, cb.RUNS_DIR)))
        report(f"{case} run again overwrites its file", again.returncode == 0 and n == 1 and check(community)[0] == 0)

    # placement is engine output under the preset's locked parameters, not an input constraint: an SSD run and a
    # resident run of one setup are one setup — each replaces the row in either order, whatever the counts
    plain_r, ssd_r = row(), dict(row(), ssd_experts=5, ssd_experts_gib=12.5)
    other = dict(ssd_r, ssd_experts=80, ssd_experts_gib=96.0)
    report("placement does not split the setup: one id and one pairing whatever the counts",
           cb.row_id(plain_r) == cb.row_id(ssd_r) == cb.row_id(other) and cb.same_setup(plain_r, ssd_r) and cb.same_setup(ssd_r, other))
    c = fresh(d)
    p_plain = os.path.normpath(subprocess.check_output([exe, "--apply", c, "plain"], text=True).strip())
    again = subprocess.run([exe, "--apply", c, "ssd"], capture_output=True, text=True)
    n = sum(len(fs) for _, _, fs in os.walk(os.path.join(c, cb.RUNS_DIR)))
    report("an SSD run replaces the setup's resident row",
           again.returncode == 0 and os.path.normpath(again.stdout.strip()) == p_plain and n == 1 and check(c)[0] == 0,
           again.stdout, again.stderr)
    c = fresh(d)
    q_ssd = os.path.normpath(subprocess.check_output([exe, "--apply", c, "ssd"], text=True).strip())
    back = subprocess.run([exe, "--apply", c, "plain"], capture_output=True, text=True)
    n = sum(len(fs) for _, _, fs in os.walk(os.path.join(c, cb.RUNS_DIR)))
    report("the resident run replaces the SSD row too",
           back.returncode == 0 and os.path.normpath(back.stdout.strip()) == q_ssd and n == 1 and check(c)[0] == 0,
           back.stdout, back.stderr)
    c = fresh(d)
    p_a = put(c, ssd_r)
    p_b = os.path.join(c, cb.RUNS_DIR, "qwen3.8-flash-next", "0123456789ab.json")   # not its id: --dup reads content only
    cb.write_text(p_b, cb.canonical_row(other))
    ids = subprocess.check_output([exe, "--ids", p_a, p_b], text=True).split()
    dup = subprocess.check_output([exe, "--dup", p_a, p_b], text=True)
    report("rows of one setup pair as duplicates whatever their spill counts",
           len(set(ids)) == 1 and ids[0] == cb.row_id(ssd_r) == cb.row_id(other) == cb.row_id(plain_r) and dup.split() == ["1", "0"]
           and cb.same_setup(ssd_r, other), ids, dup)

    # Write each layout to the same directory. Comparing just the final rows would miss an overwrite.
    def layout(flags):
        return dict(row(), engine_args=f"--gpu 0,1 --gpu-mode {flags} --max-context 8192 --kv int8")

    def apply_layout(c, r):
        return os.path.normpath(subprocess.check_output([exe, "--apply", c, "plain", r["engine_args"]], text=True).strip())

    c = fresh(d)
    layouts = [layout(flags) for flags in ("peer", "split", "tensor", "split --gpu-share 1,1", "split --gpu-share 1,2")]
    paths = [apply_layout(c, r) for r in layouts]
    ids = subprocess.check_output([exe, "--ids", *paths], text=True).split()
    dup = subprocess.check_output([exe, "--dup", *paths], text=True)
    report("GPU modes and shares keep separate files", len(set(paths)) == len(layouts) and not dup and
           ids == [cb.row_id(r) for r in layouts] and check(c)[0] == 0, paths, dup)
    spaced = [layout("split --gpu-share 1, 1"), layout("split --gpu-share 1 , 2")]
    report("spaces around share separators preserve both ids", [apply_layout(c, r) for r in spaced] == paths[-2:] and
           [cb.row_id(r) for r in spaced] == ids[-2:] and check(c)[0] == 0)

    # A ratio identifies the run, but the row still records the arguments of the latest measurement.
    ratios = [layout("split --gpu-share " + s) for s in
              ("3,1", "3.0,1.0", "6,2", "0.75, 0.25", "00.30,0.1", ".75,.25", "3.,1.",
               "300000000000000000000,100000000000000000000", "+3,1", "3e0,1e0", "+.3E+1,10e-1", "3e-300,1e-300")]
    ratio_paths = [apply_layout(c, r) for r in ratios]
    report("equivalent shares update one file", len(set(ratio_paths)) == 1 and
           all(cb.row_id(r) == "d73552012755" and cb.same_setup(r, ratios[0]) for r in ratios) and
           os.path.basename(ratio_paths[0]) == "d73552012755.json" and
           json.loads(read(ratio_paths[0]))["engine_args"] == ratios[-1]["engine_args"] and check(c)[0] == 0, ratio_paths)
    distinct = [layout("split --gpu-share " + s) for s in ("1,3", "3.000000000000001,1")]
    distinct_paths = [apply_layout(c, r) for r in distinct]
    report("share order and small differences matter", len({ratio_paths[0], *distinct_paths}) == 3 and check(c)[0] == 0)
    malformed = dict(row(), engine_args="--gpu 0,1 --gpu-mode split --gpu-share ,2")
    bad_id = subprocess.check_output([exe, "--ids", put(fresh(d), malformed)], text=True).strip()
    report("a malformed share does not match an omitted share", bad_id == cb.row_id(malformed) != cb.row_id(layouts[1]))

    three = row()
    three["gpus"].append(three["gpus"][-1].copy())
    group = [dict(three, engine_args="--gpu 0,1,2 --gpu-mode split --gpu-share " + s)
             for s in ("2,3,5", "0.2,0.3,0.5", "4,6,10", "2,3,6")]
    files = [put(fresh(d), r) for r in group]
    ids = subprocess.check_output([exe, "--ids", *files], text=True).split()
    dup = subprocess.check_output([exe, "--dup", *files], text=True).splitlines()
    report("all cards participate in the ratio", ids == [cb.row_id(r) for r in group] and
           ids[0] == ids[1] == ids[2] != ids[3] and dup == ["1 0", "2 0"], ids, dup)

    # A file named by hardware alone can already have a mode and shares. Only that layout may update it.
    c = fresh(d)
    legacy = "qwen3.8-flash-next/253ee53ee08e.json"
    old = put(c, dict(layouts[-1], notes="unequal split", decode_tps=1.0), legacy)
    before = read(old)
    missing = subprocess.run([exe, "--apply", c, "plain"], capture_output=True, text=True)
    report("an unspecified layout cannot overwrite a named layout at its old id",
           missing.returncode != 0 and "different setup" in missing.stdout and read(old) == before)
    other = apply_layout(c, layouts[-2])
    report("another share leaves the original file and notes alone", read(old) == before and "notes" not in json.loads(read(other)))
    repeat = dict(row(), engine_args="--gpu 2,3 --gpu-share 0.25,0.50  --gpu-mode split --max-context 16384 --kv fp16")
    same = apply_layout(c, repeat)
    updated = json.loads(read(old))
    report("the same layout updates the original id and keeps its notes", same == os.path.normpath(old) and
           updated.get("notes") == "unequal split" and updated["decode_tps"] == repeat["decode_tps"] and
           updated["engine_args"] == repeat["engine_args"] and
           cb.row_id(repeat) == cb.row_id(layouts[-1]) and cb.same_setup(repeat, layouts[-1]) and check(c, "--fix")[0] == 0)
    put(c, layouts[-1])
    code, out = check(c)
    report("a second file for the same layout is refused", code == 1 and "update that run" in out, out)

    # An id made with the literal weights still identifies exactly that ratio. No other file may claim it.
    c = fresh(d)
    old = put(c, dict(ratios[2], notes="old split", decode_tps=301.0), "qwen3.8-flash-next/ca5ad92819bc.json")
    before = read(old)
    report("a file named by unreduced shares still passes", check(c, "--fix")[0] == 0 and read(old) == before)
    other = apply_layout(c, distinct[0])
    report("a reversed ratio leaves the old split alone", read(old) == before and "notes" not in json.loads(read(other)))
    repeat = dict(row(), engine_args="--gpu 2,3 --gpu-share 0.75, 0.25 --gpu-mode split --max-context 16384 --kv fp16")
    same = apply_layout(c, repeat)
    updated = json.loads(read(old))
    report("equivalent shares update the earlier split and preserve its id", same == os.path.normpath(old) and
           updated.get("notes") == "old split" and updated["decode_tps"] == repeat["decode_tps"] and
           updated["engine_args"] == repeat["engine_args"].replace("0.75, 0.25", "6,2") and check(c)[0] == 0)

    # A direct hit must not hide another valid filename for the same setup.
    aliases = [(ratios[0], cb.run_path(ratios[0])), (ratios[0], legacy),
               (ratios[2], "qwen3.8-flash-next/ca5ad92819bc.json"), (ratios[3], "qwen3.8-flash-next/27f5cffaeb85.json")]
    for pair in [*combinations(aliases, 2), ((layouts[0], legacy), (layouts[0], cb.run_path(layouts[0])))]:
        c = fresh(d)
        for r, name in pair:
            put(c, dict(r, notes=name, decode_tps=1.0), name)
        before = {p: read(p) for _, p in cb.list_runs(c)[0]}
        conflict = subprocess.run([exe, "--apply", c, "plain", pair[0][0]["engine_args"]], capture_output=True, text=True)
        report("ambiguous setup leaves both files intact", conflict.returncode != 0 and "multiple files" in conflict.stdout and
               len(before) == 2 and {p: read(p) for _, p in cb.list_runs(c)[0]} == before, list(before), conflict.stdout)

    c = fresh(d)
    stray = put(c, dict(ratios[2], notes="unrelated"), "qwen3.8-flash-next/0123456789ab.json")
    before = read(stray)
    current = apply_layout(c, ratios[0])
    report("a mismatched name cannot supply notes", read(stray) == before and "notes" not in json.loads(read(current)))

    old_row = row()
    del old_row["engine_args"]
    c = fresh(d, old_row)
    old = os.path.join(c, cb.RUNS_DIR, legacy)
    before = read(old)
    apply_layout(c, layouts[0])
    report("an explicit mode leaves a run without engine_args intact", cb.run_path(row()) == cb.run_path(old_row) == legacy and
           read(old) == before and check(c)[0] == 0)

    # the id agrees with the checker's on every real run file and on the odd rows; the setup rule agrees too
    real_files = [full for _, full in cb.list_runs(os.path.join(root, "docs", "community"))[0]]
    odd = os.path.join(d, "odd.json")
    cb.write_text(odd, cb.canonical_row(row(True)))
    files = real_files + [odd]
    ran = subprocess.run([exe, "--ids", "-"], input="\n".join(files) + "\n", capture_output=True, text=True, encoding="utf-8")
    want = [cb.row_id(json.loads(cb.read_text(f))) for f in files]
    report(f"ids of {len(files)} files match row_id", ran.returncode == 0 and ran.stdout.split() == want, ran.stdout[:200], ran.stderr)
    ran = subprocess.run([exe, "--dup", "-"], input="\n".join(real_files) + "\n", capture_output=True, text=True, encoding="utf-8")
    report("the real runs hold no duplicate setup", ran.returncode == 0 and ran.stdout.strip() == "" and check(os.path.join(root, "docs", "community"))[0] == 0, ran.stdout)

    # the setup rule: (name, change, same setup?); C++ and Python agree on each, and the checker refuses the pairs that
    # have two ids (a row that lacks a field matches the row that has it)
    def edit(**kw):
        return lambda r: r.update(kw)

    def gpu(k, **kw):
        return lambda r: r["gpus"][k].update(kw)

    def drop(*keys):
        return lambda r: [r.pop(key) for key in keys]
    variants = [
        ("identical", edit(), True), ("submitter case", edit(submitter="TESTer"), True), ("kv", edit(kv="fp16"), True),
        ("numbers and notes", edit(decode_tps=1.5, prefill_16k_tps=2.5, date="2026-11-01", commit="def5678", notes="n"), True),
        ("link figures", gpu(0, pcie="4.0 x8", h2d_gbps=1.5, sm_mhz=2400, mem_mhz=12000), True), ("ram_gbps", edit(ram_gbps=1.5), True),
        ("cpu missing", drop("cpu", "ram_gbps"), True),
        ("resident regime fields", edit(ssd_experts=0), True),
        ("spill placement", edit(ssd_experts=5, ssd_experts_gib=12.5), True),
        ("submitter", edit(submitter="other"), False), ("model", edit(model="DeepSeek-V4.1-Flash"), False), ("quant", edit(quant="IQ4_XS"), False),
        ("gpu power", gpu(0, power_w=401), False), ("gpu vram", gpu(1, vram_gib=17), False), ("gpu name", gpu(1, name="RTX 5070"), False),
        ("gpu order", lambda r: r["gpus"].reverse(), False),
        ("one gpu fewer", edit(gpus=row()["gpus"][:1], engine_args="--gpu 0 --max-context 8192 --kv int8"), False),
        ("cpu", edit(cpu="Other CPU"), False), ("ram_gib", edit(ram_gib=65), False), ("os", edit(os="WSL2"), False),
    ]
    for name, change, same in variants:
        other = row()
        change(other)
        a, b = os.path.join(d, "a.json"), os.path.join(d, "b.json")
        cb.write_text(a, cb.canonical_row(row()))
        cb.write_text(b, cb.canonical_row(other))
        ran = subprocess.run([exe, "--dup", a, b], capture_output=True, text=True)
        cpp_same = ran.stdout.split() == ["1", "0"]
        ids = subprocess.run([exe, "--ids", a, b], capture_output=True, text=True).stdout.split()
        ok = cpp_same == same == cb.same_setup(row(), other) and ids == [cb.row_id(row()), cb.row_id(other)]
        if ok and same and ids[0] != ids[1]:   # one setup under two ids: the checker names the clash
            code, out = check(fresh(d, row(), other))
            ok = code == 1 and "same submitter, model, quant and hardware as" in out
        elif ok and not same:
            ok = check(fresh(d, row(), other))[0] == 0
        report(f"setup rule: {name}", ok, ran.stdout, ids)

    # a file the checker refuses
    good = row()
    c = fresh(d, good)
    cb.write_text(os.path.join(c, cb.RUNS_DIR, "qwen3.8-flash-next", "0123456789ab.json"), cb.canonical_row(good))   # another id, same content
    code, out = check(c)
    report("a name that is not the content's id", code == 1 and "belongs at runs/qwen3.8-flash-next/" + cb.row_id(good) in out, out)
    c = fresh(d)
    put(c, good, "wrong-folder/" + cb.row_id(good) + ".json")
    code, out = check(c)
    report("a folder that is not the model's slug", code == 1 and "belongs at" in out, out)
    c = fresh(d, good)
    cb.write_text(os.path.join(c, cb.RUNS_DIR, "notes.txt"), "x")
    os.makedirs(os.path.join(c, cb.RUNS_DIR, "qwen3.8-flash-next", "sub"))
    code, out = check(c)
    report("a stray file or folder", code == 1 and "notes.txt" in out and "sub" in out, out)
    c = fresh(d, good)
    p = os.path.join(c, cb.RUNS_DIR, cb.run_path(good))
    cb.write_text(p, json.dumps(good))   # compact JSON: valid but not the house format
    code, out = check(c)
    code_fix, _ = check(c, "--fix")
    report("a file not in the house format is refused and --fix rewrites it", code == 1 and "house format" in out and code_fix == 0 and
           read(p) == cb.canonical_row(good).encode("utf-8") and check(c)[0] == 0, out)
    c = fresh(d, good)
    p = os.path.join(c, cb.RUNS_DIR, cb.run_path(good))
    cb.write_text(p, cb.canonical_row(good).replace("\n", "\r\n"))
    code, out = check(c)
    code_fix, _ = check(c, "--fix")
    report("a CRLF file is refused and --fix turns it into LF", code == 1 and code_fix == 0 and b"\r" not in read(p))
    c = fresh(d, good)
    os.remove(os.path.join(c, cb.PRESET_FILE))
    report("a missing preset.json", check(c)[0] == 1)
    cb.write_text(os.path.join(c, cb.PRESET_FILE), '{"preset": ""}\n')
    report("an empty preset", check(c)[0] == 1)
    c = fresh(d, good)
    cb.write_text(os.path.join(c, cb.RUNS_DIR, "qwen3.8-flash-next", "x.json"), "{")
    cb.write_text(os.path.join(c, cb.RUNS_DIR, "qwen3.8-flash-next", "00000000000a.json"), "{")
    report("a file that is not JSON", "not valid JSON" in check(c)[1])
    c = fresh(d, good)
    p = os.path.join(c, cb.RUNS_DIR, cb.run_path(good))
    cb.write_text(p, "[1]\n")
    report("a file that is not a row", "one row object" in check(c)[1])

    # the model and the KV format are required and checked against the names the engine uses; every model the engine names is accepted
    for key, bad in (("model", "Qwen"), ("kv", "int4"), ("model", None), ("kv", None)):
        r = row()
        if bad is None:
            del r[key]
        else:
            r[key] = bad
        c = fresh(d)
        put(c, r, "qwen3.8-flash-next/" + cb.row_id(r) + ".json")
        code, out = check(c)
        report(f"bad {key}={bad}", code == 1 and key in out, out)
    for model, kv in (("Qwen3.8-Flash-Next", "int8"), ("Qwen3.8-27B", "int8"), ("DeepSeek-V4.1-Flash", "fp8+fp4"),
                      ("Hy4-flash", "fp16"), ("Hy4-flash", "fp8"), ("Inkling-2-Mini", "fp16"), ("Inkling-2-Mini", "fp8"),
                      ("GLM-5.3-Flash", "f32")):
        r = row()
        r["model"], r["kv"] = model, kv
        report(f"good {model}/{kv}", check(fresh(d, r))[0] == 0)

    # the per-test fields are optional and type-checked
    for key, value, valid in (("decode_conv_tps", 400.1, True), ("decode_prose_tps", 0, False), ("decode_struct_tps", "400", False),
                              ("accept_conv_pct", 0, True), ("accept_prose_pct", 100.0, True), ("accept_struct_pct", 100.5, False),
                              ("accept_conv_pct", -1, False), ("draft_len_conv", 3.2, True), ("draft_len_prose", 0, False),
                              ("draft_len_struct", True, False), ("engine_args", "--kv int8", True), ("engine_args", "", False),
                              ("engine_args", 5, False), ("engine_args", "x" * 301, False), ("engine_args", "a\nb", False),
                              ("ple_io", "direct", True), ("ple_io", "ram", True), ("ple_io", "ssd", False),
                              ("ple_io", "", False), ("ple_io", 1, False),
                              ("decode_other_tps", 1.5, False)):
        r = row()
        r[key] = value
        code, out = check(fresh(d, r))
        report(f"field {key}={value!r:.20}", (code == 0) if valid else (code == 1 and key in out), out)

    # the expert-regime fields are optional, type-checked, and conditionally required: a spill run must say so
    resident = dict(row(), ssd_experts=0)
    report("a resident row that names its experts count passes", check(fresh(d, resident))[0] == 0)
    spill = dict(row(), ssd_experts=5, ssd_experts_gib=12.5)
    report("a spill row with its GiB passes", check(fresh(d, spill))[0] == 0)
    # a sub-GiB spill keeps three decimals in the writer's output; the checker accepts it as the positive figure
    # the > 0 rule demands (one decimal would round 16 MiB to 0.0 and refuse a real spill)
    small = dict(row(), ssd_experts=1, ssd_experts_gib=round(16.0 / 1024.0, 3))
    report("a sub-GiB spill row passes", check(fresh(d, small))[0] == 0)
    keys = list(json.loads(cb.canonical_row({k: spill[k] for k in reversed(list(spill))})))
    seq = keys[keys.index("draft_len_struct") + 1:keys.index("engine_args")]
    report("canonical order places the ssd-expert fields after the test fields", seq == list(cb.SSD_EXPERT_KEYS), seq)
    for key, value, valid in (("ssd_experts", 5, True), ("ssd_experts", 0, True), ("ssd_experts", -1, False),
                              ("ssd_experts", True, False), ("ssd_experts", "5", False), ("ssd_experts", 2.5, False),
                              ("ssd_experts_gib", 12.5, True), ("ssd_experts_gib", 0, False), ("ssd_experts_gib", -3.0, False),
                              ("ssd_experts_gib", "12.5", False)):
        r = dict(spill)
        r[key] = value
        code, out = check(fresh(d, r))
        report(f"regime field {key}={value!r:.20}", (code == 0) if valid else (code == 1 and key in out), out)
    for name, r, want in (("a size without an experts count", dict(row(), ssd_experts_gib=12.5), "must report ssd_experts"),
                          ("a spill row silent about its GiB", dict(row(), ssd_experts=5), "requires ssd_experts_gib"),
                          ("a spill row with a zero GiB", dict(spill, ssd_experts_gib=0), "ssd_experts_gib")):
        code, out = check(fresh(d, r))
        report(f"{name} is refused", code == 1 and want in out, out)
    c = fresh(d)
    p = put(c, spill)
    cb.write_text(p, json.dumps({k: spill[k] for k in reversed(list(spill))}))   # valid JSON, scrambled key order
    code, out = check(c)
    code_fix, _ = check(c, "--fix")
    report("a scrambled regime row is refused and --fix restores the house order",
           code == 1 and "house format" in out and code_fix == 0 and check(c)[0] == 0 and
           read(p) == cb.canonical_row(spill).encode("utf-8"), out)
sys.exit(failed)
