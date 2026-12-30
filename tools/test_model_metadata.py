"""docs/models/models.json, which other sites read: well formed, and each value that the engine source or the docs hold is
derived from there and compared. What the source holds: the registry table (the names, `type`), each model's adapter
(`gpu_modes` for `maxGpus`, `kv_formats` for `recommend.kv`), data/flags.toml (which architectures take --kv) and the
single-card refusal of a model that has one. What the docs hold (README.md's model table, docs/models/index.md):
`maxContext`, `input`, `pack` and one name of `packs`. No source holds `expertsInRam` beyond "a dense model has no experts",
nor `recommend.context` beyond "at most `maxContext`"; those two are choices."""
import json
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = json.loads((ROOT / "docs/models/models.json").read_text(encoding="utf-8"))["models"]
KEYS = {"id", "name", "type", "maxContext", "input", "maxGpus", "expertsInRam", "pack", "guide"}


def read(path):
    return (ROOT / path).read_text(encoding="utf-8")


def registry():
    """name -> (architecture id, experts a layer), from the registry table."""
    table = read("src/models/registry_table.cpp").split("// registry:begin", 1)[1].split("// registry:end", 1)[0]
    rows = re.findall(r'^\s*\{"([^"]+)", "([^"]+)", "[^"]+", \d+, \d+, (\d+),', table, re.M)
    return {name: (arch, int(experts)) for name, arch, experts in rows}


def engine_names():
    return set(registry())


def adapters():
    """architecture id -> (path, text) of its adapter.cpp (an adapter names its ids in `arch()`)."""
    found = {}
    for path in sorted((ROOT / "src/models").glob("*/adapter.cpp")):
        text = path.read_text(encoding="utf-8")
        line = re.search(r"const char\* arch\(\) const override \{([^}]*)\}", text)
        assert line, path
        names = re.findall(r'"([^"]+)"', line.group(1))
        if not names:  # `return kArch;`
            names = [re.search(r'\bkArch\s*=\s*"([^"]+)"', "".join(f.read_text(encoding="utf-8") for f in sorted(path.parent.iterdir()) if f.suffix in (".hpp", ".cpp"))).group(1)]
        for arch in names:
            found[arch] = (path, text)
    return found


def constant(name, near):
    """The integer a `constexpr int NAME = N;` gives, searched in the model's own folder first (models name their own
    `kMaxSecondCards`), then over src and include."""
    for root in (near, ROOT / "src", ROOT / "include"):
        for path in root.rglob("*"):
            if path.suffix not in (".hpp", ".cpp", ".cuh", ".cu", ".h"):
                continue
            hit = re.search(r"\bconstexpr int " + re.escape(name) + r"\s*=\s*(\d+)\s*;", path.read_text(encoding="utf-8", errors="ignore"))
            if hit:
                return int(hit.group(1))
    raise AssertionError("no constant " + name)


def evaluate(expr, near):
    """An expression of integers and constants joined by +, as the adapters write a card count."""
    total = 0
    for term in expr.split("+"):
        term = term.strip()
        total += int(term) if term.isdigit() else constant(term.split("::")[-1], near)
    return total


def source_max_gpus(arch):
    """The most cards any gpu-mode takes: the adapter's gpu_modes() (peer, split, tensor), one for a model with no mode, and
    one for a model whose loader refuses a second card."""
    path, text = adapters()[arch]
    modes = re.search(r"gpu_modes\(\) const override \{ return \{([^}]*)\};", text)
    assert modes, path
    counts = [evaluate(part, path.parent) for part in modes.group(1).split(",")[:3]]
    for source in path.parent.glob("*.cpp"):
        if '"' + arch + ": one card" in source.read_text(encoding="utf-8"):
            return 1
    return max([1] + counts)


def source_kv(arch):
    """The --kv values the adapter takes, in the order it lists them (the default first); none for a model with no --kv."""
    path, text = adapters()[arch]
    formats = re.search(r"kv_formats\(\) const override \{ return ([^;]*);", text)
    if formats is None:
        return []
    body = formats.group(1)
    if "kv_formats()" in body:
        body = read(str((path.parent / "flags.cpp").relative_to(ROOT))).split("KvFormats formats =", 1)[1].split(";", 1)[0]
    return re.findall(r'\{"([^"]+)"', body)


def flags():
    return tomllib.loads(read("data/flags.toml"))


def readme_rows():
    """guide file -> (context cell, pack cell) of README.md's model table."""
    rows = {}
    for line in read("README.md").splitlines():
        hit = re.match(r"\| \[[^\]]+\]\(docs/models/([^)#]+)\) \| ([^|]*) \| [^|]*\| [^|]*\| ([^|]*)\|", line)
        if hit:
            rows[hit.group(1)] = (hit.group(2).strip(), hit.group(3))
    return rows


def index_columns():
    """guide file -> {row name -> cell} of the table in docs/models/index.md."""
    rows = {}
    for line in read("docs/models/index.md").splitlines():
        if line.startswith("| ") and not line.startswith("| ---"):
            cells = [c.strip() for c in line.strip().strip("|").split(" | ")]
            rows[cells[0]] = cells[1:]
    columns = {}
    for i, cell in enumerate(rows["Guide"]):
        guide = re.search(r"\]\(([^)]+)\)", cell).group(1)
        columns[guide] = {name: cells[i] for name, cells in rows.items() if name}
    return columns


def test_one_entry_per_engine_model():
    ids = [m["id"] for m in MODELS]
    assert len(ids) == len(set(ids))
    assert set(ids) == engine_names()


def test_entries():
    for m in MODELS:
        assert set(m) - {"recommend", "successor", "packs", "packSources"} == KEYS, m["id"]
        assert m["type"] in ("moe", "dense"), m["id"]
        assert m["input"][0] == "text" and set(m["input"]) <= {"text", "image", "video", "audio"}, m["id"]
        assert m["maxContext"] > 0 and m["maxGpus"] >= 1 and isinstance(m["expertsInRam"], bool), m["id"]
        assert m["pack"] is None or m["pack"].startswith("https://huggingface.co/"), m["id"]
        assert (ROOT / "docs/models" / m["guide"]).is_file(), m["id"]


def test_type_and_experts_follow_the_registry():
    table = registry()
    for m in MODELS:
        assert m["type"] == ("moe" if table[m["id"]][1] > 0 else "dense"), m["id"]
        if m["type"] == "dense":
            assert not m["expertsInRam"], m["id"]


def test_max_gpus_is_the_adapters():
    table = registry()
    for m in MODELS:
        assert m["maxGpus"] == source_max_gpus(table[m["id"]][0]), m["id"]


def test_kv_flag_is_declared_for_the_architectures_that_take_it():
    declared = set(flags()["engine"]["kv"]["flag"]["models"])
    for arch in {a for a, _ in registry().values()}:
        assert (arch in declared) == bool(source_kv(arch)), arch


def test_context_and_pack_follow_the_docs():
    readme = readme_rows()
    for m in MODELS:
        context, pack = readme[m["guide"]]
        size = re.match(r"(\d+)([KM])\b", context)
        if size:  # README states the length as 262K or 1M; a model whose pack states its own length has no number
            per = 1000 if size.group(2) == "K" else 1024 * 1024  # 262K is 262,144
            assert round(m["maxContext"] / per) == int(size.group(1)), m["id"]
        else:
            assert "own" in context, (m["id"], context)
        linked = re.findall(r"https://huggingface\.co/[^)\s]+", pack)
        if m["pack"] is None:
            assert not linked, m["id"]
        else:
            assert m["pack"] in linked, m["id"]
        numbers = re.findall(r"\bto (\d{1,3}(?:,\d{3})+)", index_columns()[m["guide"]]["Context"])
        if numbers:
            assert m["maxContext"] == int(numbers[-1].replace(",", "")), m["id"]


def test_packs():
    """`packs`: the file names of single-file packs published at `pack` or in `packSources` (smallest first, plus earlier releases still
    recognized), one model each. Each list names a pack the guide's column of docs/models/index.md names."""
    seen = set()
    columns = index_columns()
    for m in MODELS:
        if m["pack"] is None:
            assert "packs" not in m, m["id"]
            continue
        names = m["packs"]
        assert names and len(set(names)) == len(names), m["id"]
        for name in names:
            assert re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*\.basalt", name), (m["id"], name)
            assert name not in seen, (m["id"], name)
            seen.add(name)
        stems = set(re.findall(r"`([^`]+)`", columns[m["guide"]]["Packs"]))
        assert stems & {n.removesuffix(".basalt") for n in names}, m["id"]


def test_pack_sources():
    for model in MODELS:
        sources = model.get("packSources", {})
        assert set(sources) <= set(model.get("packs", [])), model["id"]
        guide = read("docs/models/" + model["guide"])
        for file, repo in sources.items():
            assert re.fullmatch(r"[\w-]+/[\w.-]+", repo, re.ASCII), repo
            assert f"https://huggingface.co/{repo}" in guide and f"`{file}`" in guide, file
        if model["id"] == "Muse-Glimmer-1.5-30B":
            published = set(re.findall(r"`(Muse-Glimmer-1[.]5-30B-STQ-[^`]+[.]basalt)`", guide))
            assert published and set(sources) == published
            assert set(sources.values()) == {"florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt"}


def test_input_follows_the_docs():
    table = registry()
    for m in MODELS:
        column = index_columns()[m["guide"]]
        assert column["Architecture id"] == f"`{table[m['id']][0]}`", m["id"]
        images, video = column["Images"], column["Video"]
        size = m["id"].rsplit("-", 1)[-1]  # a column of several sizes names those that read text only
        text_only = images.startswith(("no", "not ported")) or f"the {size} pack reads text only" in images
        assert ("image" in m["input"]) == (not text_only), m["id"]
        assert ("video" in m["input"]) == (not text_only and not video.startswith("no")), m["id"]


def test_recommend():
    table = registry()
    for m in MODELS:
        if m["pack"] is None:
            assert "recommend" not in m, m["id"]
            continue
        rec = m["recommend"]
        assert set(rec) == {"kv", "context"}, m["id"]
        supported = source_kv(table[m["id"]][0])
        assert rec["kv"] and len(set(rec["kv"])) == len(rec["kv"]), m["id"]
        assert set(rec["kv"]) <= set(supported), (m["id"], rec["kv"], supported)
        assert isinstance(rec["context"], int) and 0 < rec["context"] <= m["maxContext"], m["id"]


def test_successor():
    by_id = {m["id"]: m for m in MODELS}
    for m in MODELS:
        seen = [m["id"]]
        while "successor" in by_id[seen[-1]]:
            nxt = by_id[seen[-1]]["successor"]
            assert nxt in by_id, (m["id"], nxt)
            assert nxt not in seen, (m["id"], "cycle", seen + [nxt])
            assert by_id[nxt]["type"] == by_id[seen[-1]]["type"], (seen[-1], nxt)
            assert by_id[nxt]["pack"] is not None, (seen[-1], nxt)
            seen.append(nxt)
