"""The Python half of `basalt doctor` (and of the checks `basalt serve` runs first): the interpreter, the packages uv.lock
pins, the model files the settings name and the ports the server would listen on.

    python -m serve.doctor --tag TAG [--quiet] [server args...]

The server arguments are the ones `basalt serve` passes on (--engine-bin, --config, --model, --host, --port, ...), read
the way the server reads them. Each problem is one line `TAG: error: <what>: <fix>` on stderr; without --quiet each
check that passes says so on one line `TAG: <what>`. Exit code PROBLEMS (3) when there is a problem, 0 otherwise: any other
code means this module did not run to the end (a Python without the server's files, say), which `basalt doctor` reports as
such.

The interpreter and package checks use the standard library alone and are written for any Python 3, so an old or bare
interpreter is told what to do instead of failing on an import.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MIN_PYTHON = (3, 12)
UV_URL = "https://docs.astral.sh/uv/getting-started/installation/"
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


def settings_problems(argv: list[str]) -> tuple[list[str], list[str]]:
    """(problems, passes) for the model files the settings name and the ports, read the way the server reads them."""
    from serve.config import build_parser, model_settings
    from serve.server import check_listener, check_web_listener, model_file_problems
    ap = build_parser()
    config = ap.parse_known_args(argv)[0].config
    if config and not os.path.isfile(config):
        return [f"config file not found: {config} (--config): give the path of your basalt_config.json"], []
    try:
        settings = model_settings(ap, argv)
    except ValueError as e:
        return [f"--config: {e}"], []
    problems = [f"{line}: give the path of an existing .basalt model file" for line in model_file_problems(settings)]
    passes = [f"model: {m.model}" for m, *_rest in settings if m.model and not problems]
    a = settings[0][0]
    try:
        check_listener(a.host, a.port, "--port")
    except ValueError as e:
        problems.append(str(e))
    except OSError as e:
        problems.append(f"port {a.port} on {a.host} is not free ({e.strerror or e}): stop what holds it, "
                        "or give another with --port N")
    else:
        passes.append(f"port {a.port} on {a.host} is free")
    try:
        web_host = check_web_listener(a)
    except ValueError as e:
        problems.append(str(e))
    else:
        if a.web_port is not None:
            passes.append(f"port {a.web_port} on {web_host} is free")
    return problems, passes


def main(argv: list[str]) -> int:
    tag, quiet = "basalt doctor", False
    rest = []
    i = 0
    while i < len(argv):
        if argv[i] == "--tag" and i + 1 < len(argv):
            tag = argv[i + 1]
            i += 2
            continue
        if argv[i] == "--quiet":
            quiet = True
        else:
            rest.append(argv[i])
        i += 1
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
