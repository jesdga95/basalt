#!/usr/bin/env python3
"""The build identification cmake/git_stamp.cmake writes: release tag, dev commit, tracked dirty state, no Git.

usage: build_info_test.py CMAKE GIT_STAMP_SCRIPT
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

VERSION = "1.2.3"
FAILURES = 0


def check(ok: bool, what: str, got: object = "") -> None:
    global FAILURES
    print(f"build_info {what:<58} -> {'ok' if ok else 'FAILED'}")
    if not ok:
        print(f"  got: {got!r}")
        FAILURES += 1


def git(repo: Path, *args: str, check_rc: bool = True) -> str:
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, encoding="utf-8")
    if check_rc and r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {r.stderr.strip()}")
    return r.stdout.strip()


def init_repo(repo: Path) -> None:
    repo.mkdir()
    git(repo, "init", "-q")
    git(repo, "config", "user.name", "Test")
    git(repo, "config", "user.email", "test@example.invalid")
    git(repo, "config", "commit.gpgsign", "false")
    git(repo, "config", "core.autocrlf", "false")


def run_script(cmake: str, script: Path, src: Path, out: Path, env: dict | None = None) -> tuple[str, str, str, int]:
    version_header = out / "generated" / "basalt_version.h"
    git_header = out / "stamp" / "basalt_git.h"
    r = subprocess.run([cmake, f"-DSRC={src}", f"-DVERSION={VERSION}", f"-DOUT={version_header}",
                        f"-DGIT_OUT={git_header}", "-P", str(script)],
                       capture_output=True, text=True, encoding="utf-8", env=env)
    if r.returncode != 0:
        raise RuntimeError(f"cmake script failed ({r.returncode}): {r.stdout}\n{r.stderr}")
    text = version_header.read_text(encoding="utf-8")
    git_text = git_header.read_text(encoding="utf-8")
    def macro(content: str, name: str) -> str:
        m = re.search(rf"^#define {name} (.+)$", content, re.M)
        if m is None:
            raise RuntimeError(f"missing {name} in:\n{content}")
        return m.group(1).strip()
    version = macro(text, "BASALT_VERSION").strip('"')
    ident = macro(text, "BASALT_BUILD_ID").strip('"')
    commit = macro(git_text, "BASALT_BENCH_GIT").strip('"')
    dirty = int(macro(git_text, "BASALT_BENCH_DIRTY"))
    return version, ident, commit, dirty


def main() -> int:
    cmake, script = sys.argv[1], Path(sys.argv[2]).resolve()
    git_bin = shutil.which("git")
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # No repository metadata at all.
        nogit = root / "nogit"
        nogit.mkdir()
        got = run_script(cmake, script, nogit, root / "out-nogit")
        check(got == (VERSION, f"Basalt v{VERSION}", "unknown", 0),
              "without Git metadata: version only", got)
        # A repository directory, but no git executable on PATH.
        missing_git = root / "missing-git"
        (missing_git / ".git").mkdir(parents=True)
        env = dict(os.environ)
        env["PATH"] = ""
        got = run_script(cmake, script, missing_git, root / "out-missing-git", env)
        check(got == (VERSION, f"Basalt v{VERSION}", "unknown", 0),
              "without Git installed: version only", got)
        if git_bin is None:
            print("SKIP git repository transitions: git is not installed")
            return 1 if FAILURES else 0

        repo = root / "repo"
        init_repo(repo)
        tracked = repo / "tracked.txt"
        tracked.write_text("one\n", encoding="utf-8")
        git(repo, "add", "tracked.txt")
        git(repo, "commit", "-q", "-m", "initial")
        short = git(repo, "rev-parse", "--short", "HEAD")
        bench = git(repo, "rev-parse", "--short=10", "HEAD")
        out = root / "out-repo"

        got = run_script(cmake, script, repo, out)
        check(got == (VERSION, f"Basalt v{VERSION}-dev ({short})", bench, 0),
              "clean development commit", got)

        git(repo, "tag", "-a", f"v{VERSION}", "-m", "release")
        got = run_script(cmake, script, repo, out)
        check(got == (VERSION, f"Basalt v{VERSION} ({short})", bench, 0),
              "clean commit at the release tag", got)

        (repo / "untracked.txt").write_text("ignored\n", encoding="utf-8")
        got = run_script(cmake, script, repo, out)
        check(got == (VERSION, f"Basalt v{VERSION} ({short})", bench, 0),
              "untracked files do not mark the build dirty", got)

        tracked.write_text("two\n", encoding="utf-8")
        got = run_script(cmake, script, repo, out)
        check(got == (VERSION, f"Basalt v{VERSION}-dev ({short}-dirty)", bench, 1),
              "unstaged tracked modification", got)

        git(repo, "add", "tracked.txt")
        got = run_script(cmake, script, repo, out)
        check(got == (VERSION, f"Basalt v{VERSION}-dev ({short}-dirty)", bench, 1),
              "staged tracked modification", got)

        git(repo, "reset", "-q", "HEAD", "--", "tracked.txt")
        git(repo, "checkout", "--", "tracked.txt")
        got = run_script(cmake, script, repo, out)
        check(got == (VERSION, f"Basalt v{VERSION} ({short})", bench, 0),
              "reverted modification returns to the release build", got)

        tracked.write_text("three\n", encoding="utf-8")
        git(repo, "add", "tracked.txt")
        git(repo, "commit", "-q", "-m", "development")
        next_short = git(repo, "rev-parse", "--short", "HEAD")
        next_bench = git(repo, "rev-parse", "--short=10", "HEAD")
        got = run_script(cmake, script, repo, out)
        check(got == (VERSION, f"Basalt v{VERSION}-dev ({next_short})", next_bench, 0),
              "a new commit off the release tag is development", got)

    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
