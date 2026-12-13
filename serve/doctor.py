"""The Python half of `basalt doctor` (and of the checks `basalt serve` runs first): the interpreter, the packages uv.lock
pins, the model files the settings name and the port the server would listen on.

    python -m serve.doctor --tag TAG [--quiet] [--json --machine JSON [--models-dir DIR]] [server args...]

The server arguments are the ones `basalt serve` passes on (--engine-bin, --config, --model, --host, --port, ...), read
the way the server reads them. Each problem is one line `TAG: error: <what>: <fix>` on stderr; without --quiet each
check that passes says so on one line `TAG: <what>`. Exit code PROBLEMS (3) when there is a problem, 0 otherwise: any other
code means this module did not run to the end (a Python without the server's files, say), which `basalt doctor` reports as
such.

With --json nothing is written to stderr; one JSON object goes to stdout (docs/configuration/doctor-json.md): the report
`basalt doctor --json` made of the machine (--machine, its own JSON) with this module's checks and the disk free for the
model folder added. The exit code is the same.

The interpreter and package checks use the standard library alone and are written for any Python 3, so an old or bare
interpreter is told what to do instead of failing on an import.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MIN_PYTHON = (3, 12)
UV_URL = "https://docs.astral.sh/uv/getting-started/installation/"
DISK_WARN_BYTES = 10 << 30                  # less free space than this where the models live is a warning
PROBLEMS = 3                                # the exit code that says the problems were named; src/program/cli/doctor_run.cpp


def sync_fix(root: Path = ROOT) -> str:
    return f"run `uv sync` in {root} (uv: {UV_URL})"


def locked_versions(lock_text: str) -> dict[str, str]:
    """The project's own dependencies (not the test group's) and the version uv.lock pins for each, by package name."""
    import tomllib
    lock = tomllib.loads(lock_text)
    packages = lock.get("package", [])
    versions = {p["name"]: p.get("version", "") for p in packages}
    project = next((p for p in packages if p.get("source", {}).get("virtual") == "."), None)
    if project is None:
        raise ValueError("uv.lock has no entry for the project itself")
    return {d["name"]: versions.get(d["name"], "") for d in project.get("dependencies", [])}


def package_problem(wanted: dict[str, str], installed) -> str | None:
    """One line for every locked package that is missing or at another version, or None. `installed(name)` is the
    version installed, None when the package is not."""
    missing, other = [], []
    for name, version in sorted(wanted.items()):
        have = installed(name)
        if have is None:
            missing.append(name)
        elif version and have != version:
            other.append(f"{name} {have} (uv.lock: {version})")
    if not missing and not other:
        return None
    parts = []
    if missing:
        parts.append("lacks " + ", ".join(missing))
    if other:
        parts.append("has " + ", ".join(other))
    return f"the Python environment of {sys.executable} {' and '.join(parts)}: {sync_fix()}"


def installed_version(name: str) -> str | None:
    from importlib import metadata
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def environment_problems() -> list[str]:
    if sys.version_info[:2] < MIN_PYTHON:
        found = ".".join(str(v) for v in sys.version_info[:3])
        need = ".".join(str(v) for v in MIN_PYTHON)
        return [f"{sys.executable} is Python {found}; the server needs Python {need} or newer: {sync_fix()}, which "
                "installs one when the machine has none"]
    try:
        wanted = locked_versions((ROOT / "uv.lock").read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return [f"{ROOT / 'uv.lock'} cannot be read ({e}): download Basalt again"]
    line = package_problem(wanted, installed_version)
    return [line] if line else []


def port_problem(host: str, port: int) -> str | None:
    """None when the server could listen on (host, port), else the line that says it cannot."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    try:
        ThreadingHTTPServer((host, port), BaseHTTPRequestHandler).server_close()
    except OSError as e:
        return f"port {port} on {host} is not free ({e.strerror or e}): stop what holds it, or give another with --port N"
    return None


Check = tuple[str, bool, str]               # (id, ok, text)


def settings_checks(argv: list[str]) -> list[Check]:
    """The model files the settings name and the port, read the way the server reads them, one check per line."""
    from serve.config import build_parser, model_settings
    from serve.server import model_file_problems
    ap = build_parser()
    config = ap.parse_known_args(argv)[0].config
    if config and not os.path.isfile(config):
        return [("config", False, f"config file not found: {config} (--config): give the path of your basalt_config.json")]
    try:
        settings = model_settings(ap, argv)
    except ValueError as e:
        return [("config", False, f"--config: {e}")]
    checks: list[Check] = [("model", False, f"{line}: give the path of an existing .basalt model file")
                           for line in model_file_problems(settings)]
    if not checks:
        checks = [("model", True, f"model: {m.model}") for m, *_rest in settings if m.model]
    a = settings[0][0]
    line = port_problem(a.host, a.port)
    checks.append(("port", line is None, line or f"port {a.port} on {a.host} is free"))
    return checks


def settings_problems(argv: list[str]) -> tuple[list[str], list[str]]:
    """(problems, passes) for the model files the settings name and the port, read the way the server reads them."""
    checks = settings_checks(argv)
    return [t for _, ok, t in checks if not ok], [t for _, ok, t in checks if ok]


def model_dirs(argv: list[str]) -> list[Path]:
    """The folders the settings' model files are in; empty when they name none or cannot be read."""
    from serve.config import build_parser, model_settings
    try:
        ap = build_parser()
        return [Path(m.model).resolve().parent for m, *_rest in model_settings(ap, argv) if m.model]
    except (ValueError, SystemExit, OSError):
        return []


def disk_report(folder: Path) -> tuple[dict, Check]:
    """The disk `folder` is on (its nearest folder that exists, when it is not made yet), and the check on its free space."""
    where = folder.resolve()
    while not where.exists() and where != where.parent:
        where = where.parent
    try:
        usage = shutil.disk_usage(where)
    except OSError as e:
        return {"path": str(folder), "free_bytes": None, "total_bytes": None}, \
            ("disk", False, f"the free space where {folder} is cannot be read ({e.strerror or e}): check the path")
    free_gib = usage.free / (1 << 30)
    text = f"disk: {free_gib:.1f} GiB free for {folder}"
    if usage.free < DISK_WARN_BYTES:
        text += ": a model pack is tens of GiB, so free space or choose another folder"
    return {"path": str(folder), "free_bytes": usage.free, "total_bytes": usage.total}, ("disk", True, text)


def json_report(machine: dict, argv: list[str], models_dir: str | None) -> dict:
    """The report: `machine` (what the binary found) plus this module's checks. Statuses are ok, warn and fail."""
    checks = [dict(c) for c in machine.get("checks", [])]

    def add(id_: str, ok: bool, text: str, warn: bool = False) -> None:
        checks.append({"id": id_, "status": "fail" if not ok else "warn" if warn else "ok", "message": text})

    problems = environment_problems()
    py = {"version": ".".join(str(v) for v in sys.version_info[:3]), "executable": sys.executable}
    for line in problems:
        add("python", False, line)
    disk = None
    if not problems:
        add("python", True, f"Python {py['version']} ({py['executable']}) with the packages uv.lock pins")
        try:
            for id_, ok, text in settings_checks(argv):
                add(id_, ok, text)
        except SystemExit:                          # argparse has printed what is wrong with the arguments
            add("arguments", False, "the server arguments are not valid: `bin/basalt serve --help` lists them")
        folders = [Path(models_dir)] if models_dir else model_dirs(argv)
        if folders:
            disk, (id_, ok, text) = disk_report(folders[0])
            add(id_, ok, text, warn=ok and disk["free_bytes"] < DISK_WARN_BYTES)
    return {"schema": 1, "ok": all(c["status"] != "fail" for c in checks), "python": py,
            "driver": machine.get("driver"), "gpus": machine.get("gpus"), "cuda": machine.get("cuda"),
            "ram": machine.get("ram"), "disk": disk, "checks": checks}


def main(argv: list[str]) -> int:
    tag, quiet, as_json, machine, models_dir = "basalt doctor", False, False, None, None
    rest = []
    i = 0
    while i < len(argv):
        if argv[i] in ("--tag", "--machine", "--models-dir") and i + 1 < len(argv):
            if argv[i] == "--tag":
                tag = argv[i + 1]
            elif argv[i] == "--machine":
                machine = argv[i + 1]
            else:
                models_dir = argv[i + 1]
            i += 2
            continue
        if argv[i] == "--quiet":
            quiet = True
        elif argv[i] == "--json":
            as_json = True
        else:
            rest.append(argv[i])
        i += 1
    if as_json:
        report = json_report(json.loads(machine or "{}"), rest, models_dir)
        print(json.dumps(report, indent=2))
        return 0 if report["ok"] else PROBLEMS
    problems = environment_problems()
    passes = []
    if not problems:
        passes.append(f"Python {sys.version.split()[0]} ({sys.executable}) with the packages uv.lock pins")
        try:
            more, ok = settings_problems(rest)
        except SystemExit:                          # argparse has printed what is wrong with the arguments
            more, ok = ["the server arguments are not valid (the line above says why): `bin/basalt serve --help` lists them"], []
        problems += more
        passes += ok
    if not quiet:
        for line in passes:
            print(f"{tag}: {line}", file=sys.stderr)
    for line in problems:
        print(f"{tag}: error: {line}", file=sys.stderr)
    return PROBLEMS if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
