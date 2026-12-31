#!/usr/bin/env python3
"""Write every file made from data/flags.toml, or with --check say which ones differ from it.

    python3 tools/flags/gen.py            # after editing data/flags.toml: writes the files, then commit them with it
    python3 tools/flags/gen.py --check    # exit 1 naming each file that differs (the lint job runs it)
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from serve.flag_table import PATH, SECTIONS, load  # noqa: E402
from tools.flags import cpp_out, docs_out, schema_out  # noqa: E402
from tools.flags.table import built_in_models, problems  # noqa: E402


def table_sections(path: Path = PATH) -> dict[str, bytes]:
    """The bytes before the first header, then each header up to but excluding the next."""
    data = path.read_bytes()
    headers = list(re.finditer(rb"^[ \t]*\[([^]\r\n]+)\]", data, re.M))
    if [m[1].strip() for m in headers] != [name.encode() for name in SECTIONS]:
        raise ValueError("data/flags.toml: expected sections in order: " + " ".join(f"[{name}]" for name in SECTIONS))
    bounds = [0, *(m.start() for m in headers), len(data)]
    return {name: data[start:end] for name, start, end in zip(("preamble", *SECTIONS), bounds, bounds[1:])}


def outputs(table: dict, root: Path) -> dict[str, str]:
    """{path under the repository: its text} for every file written from the table."""
    sections = table_sections()
    models = built_in_models(root)
    bad = problems(table, models)
    if bad:
        raise ValueError("\n".join(f"data/flags.toml: {line}" for line in bad))
    return {
        "include/basalt/model/flag_table.inc": cpp_out.flag_rows(table, models, sections),
        "include/basalt/model/flag_defaults.hpp": cpp_out.flag_defaults(table),
        "src/program/cli/flag_help.inc": cpp_out.engine_help(table),
        "src/program/bench_help.inc": cpp_out.bench_help(table),
        **schema_out.outputs(table),
        **docs_out.outputs(table, root),
    }


def stale(table: dict, root: Path) -> list[str]:
    """The files whose text on disk is not what the table gives, one line each."""
    out = []
    for path, text in outputs(table, root).items():
        file = root / path
        have = file.read_text(encoding="utf-8") if file.is_file() else None
        if have != text:
            out.append(f"{path}: {'missing' if have is None else 'differs from data/flags.toml'}; run python3 tools/flags/gen.py")
    return out


def main(argv: list[str]) -> int:
    table = load()
    if "--check" in argv:
        lines = stale(table, ROOT)
        print("\n".join(lines), file=sys.stderr, end="\n" if lines else "")
        return 1 if lines else 0
    for path, text in outputs(table, ROOT).items():
        file = ROOT / path
        if not file.is_file() or file.read_text(encoding="utf-8") != text:
            file.write_text(text, encoding="utf-8", newline="\n")
            print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except ValueError as e:
        sys.exit(str(e))
