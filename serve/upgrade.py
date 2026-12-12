"""In-place upgrades from the GitHub releases: the version this engine calls itself, the newest release for this
machine, and the archive that replaces this install's files.

GitHub's latest-release API gives the tag and its four archives (basalt-<tag>-<platform>.tar.gz or .zip). The console's
"..." menu shows the update once the tag is newer than what "basalt --version" says; the page then downloads this
platform's archive into .upgrade/, unpacks it beside and swaps this tree's entries for the release's, moving each old
entry into .upgrade/backup-<old>-<stamp>/ first, so a swap that fails part way puts them back. The server restarts
itself afterwards with the same interpreter and the same arguments. A tree with a .git directory is a source tree and
is never swapped: git owns those files, so the page says to update with git instead.

One upgrade runs at a time. The record the page polls keeps the check's answer (current, latest, whether one is
available and why it may not be), the download's progress and the state: idle, checking, downloading, installing,
restarting or failed.
"""
from __future__ import annotations

import json
import os
import platform as machine_platform
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

from serve import ROOT
from serve.util.console import tagged

REPO = "jesdga95/basalt"
DEFAULT_API = "https://api.github.com"
CHECK_EVERY_S = 6 * 3600.0           # the page asks again this long after an answer (GitHub allows 60 unauthenticated calls an hour)
RETRY_AFTER_S = 300.0                # a failed check is retried this soon, not once per page load
CHUNK = 1 << 20                      # bytes per read: a progress update about every 40 ms at 25 MB/s
SPEED_WINDOW_S = 4.0                 # the speed shown is the last few seconds, not the whole download
UPDATE_DIR = ".upgrade"              # inside the install tree: the download, the unpacked release and the backups
KEEP_BACKUPS = 2                     # how many previous installs stay beside the tree for a manual rollback
BUSY = ("downloading", "installing", "restarting")
ASSET_SUFFIXES = (".tar.gz", ".zip")
# a release archive is only fetched from GitHub: the API decides the URL, so its host is checked too
DOWNLOAD_HOSTS = ("github.com", "objects.githubusercontent.com", "release-assets.githubusercontent.com",
                  "codeload.github.com")
_CONTENT_RANGE = re.compile(r"bytes\s+(\d+)-(\d+)/(\d+|\*)", re.I)
_VERSION = re.compile(r"v?(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.]+))?")


def platform_tag() -> str | None:
    """linux-x64, linux-arm64, windows-x64 or windows-arm64: the release asset's platform, or None for another host."""
    if sys.platform.startswith("linux"):
        os_name = "linux"
    elif sys.platform in ("win32", "cygwin"):
        os_name = "windows"
    else:
        return None
    arch = (machine_platform.machine() or "").lower()
    if arch in ("x86_64", "amd64", "x64"):
        return f"{os_name}-x64"
    if arch in ("aarch64", "arm64"):
        return f"{os_name}-arm64"
    return None


def version_key(text) -> tuple[int, int, int, int, str] | None:
    """(major, minor, patch, final, prerelease) of a version or tag, so v0.8.0-rc1 sorts before v0.8.0; None if unread."""
    match = _VERSION.fullmatch(str(text or "").strip())
    if match is None:
        return None
    prerelease = match.group(4) or ""
    return int(match.group(1)), int(match.group(2)), int(match.group(3)), 0 if prerelease else 1, prerelease


def _api_base() -> str:
    """The GitHub API origin; a test points BASALT_GITHUB_API at a local server."""
    return (os.environ.get("BASALT_GITHUB_API") or DEFAULT_API).rstrip("/")


def _api_headers() -> dict:
    headers = {"User-Agent": "basalt-serve", "Accept": "application/vnd.github+json"}
    token = os.environ.get("BASALT_GITHUB_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _download_headers() -> dict:
    headers = {"User-Agent": "basalt-serve"}
    token = os.environ.get("BASALT_GITHUB_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def latest_release(timeout: float = 30.0) -> dict:
    """The newest published (non-prerelease) release's tag, its archives and where its notes are."""
    url = f"{_api_base()}/repos/{REPO}/releases/latest"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=_api_headers()), timeout=timeout) as response:
            data = json.load(response)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise UpgradeError(f"GitHub has no release of {REPO}", 404) from None
        raise UpgradeError(f"GitHub answered the release list with HTTP {e.code}", 502) from None
    except Exception as e:  # noqa: BLE001 - a network failure is the answer, whatever its type
        raise UpgradeError(f"could not reach GitHub: {e}", 502) from None
    if not isinstance(data, dict):
        raise UpgradeError("GitHub sent no release", 502)
    tag = str(data.get("tag_name") or "")
    if version_key(tag) is None:
        raise UpgradeError(f"the newest release's tag {tag!r} is not a version", 502)
    assets = data.get("assets") if isinstance(data.get("assets"), list) else []
    return {"tag": tag, "published": data.get("published_at"), "notes": data.get("html_url"), "assets": assets}


def asset_for(release: dict, tag: str, which: str) -> dict | None:
    """The release's archive for "which" (e.g. linux-x64): its name, size, URL and kind; None if the release has none."""
    want = f"basalt-{tag}-{which}"
    for asset in release.get("assets") or []:
        name = str(asset.get("name") or "")
        for suffix in ASSET_SUFFIXES:
            if name == want + suffix:
                return {"name": name, "size": asset.get("size"), "url": asset.get("browser_download_url"),
                        "kind": suffix.lstrip(".")}
    return None


def _download_url_ok(url) -> bool:
    """Whether the archive URL is one GitHub serves: https to a GitHub host (a test's own origin may be anywhere)."""
    if os.environ.get("BASALT_GITHUB_API"):
        return urllib.parse.urlsplit(str(url or "")).scheme in ("http", "https")
    parts = urllib.parse.urlsplit(str(url or ""))
    if parts.scheme != "https":
        return False
    host = (parts.hostname or "").lower()
    return any(host == h or host.endswith("." + h) for h in DOWNLOAD_HOSTS)


def _content_range(value) -> tuple[int | None, int | None]:
    """(first byte, total) of a Range answer's Content-Range header; (None, None) when it cannot be read."""
    match = _CONTENT_RANGE.match(value or "")
    if match is None:
        return None, None
    total = None if match.group(3) == "*" else int(match.group(3))
    return int(match.group(1)), total


def engine_version(engine_bin) -> str | None:
    """What "engine_bin --version" calls itself (v0.7.3), or None when the engine cannot be asked."""
    if not engine_bin:
        return None
    try:
        done = subprocess.run([str(engine_bin), "--version"], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode != 0:
        return None
    for line in (done.stdout or "").splitlines():
        match = _VERSION.search(line)
        if match is not None:
            return match.group(0)
    return None


class UpgradeError(Exception):
    """An upgrade that cannot start, or could not finish: status is the HTTP code the route answers with."""

    def __init__(self, message: str, status: int = 500):
        super().__init__(message)
        self.status = status


class _Cancelled(Exception):
    """The page cancelled the download: its bytes are dropped."""


def _member_path(dest: Path, name: str) -> Path:
    """dest joined with an archive member's path, refused when the member would climb out of dest."""
    rel = Path(str(name).replace("\\", "/"))
    if rel.is_absolute() or ".." in rel.parts:
        raise UpgradeError(f"the archive holds an unsafe path: {name}", 502)
    return dest / rel


def _extract(archive: Path, dest: Path) -> None:
    """Unpack the release archive into dest: its own entries only, links refused, the files' modes kept."""
    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                target = _member_path(dest, info.filename)
                if info.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(info) as src, open(target, "wb") as out:
                    shutil.copyfileobj(src, out, CHUNK)
                mode = (info.external_attr >> 16) & 0o777
                if mode:
                    os.chmod(target, mode)
        return
    with tarfile.open(archive, "r:gz") as t:
        for info in t.getmembers():
            target = _member_path(dest, info.name)
            if info.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif info.isreg():
                target.parent.mkdir(parents=True, exist_ok=True)
                src = t.extractfile(info)
                if src is None:
                    raise UpgradeError(f"the archive entry {info.name} cannot be read", 502)
                with src, open(target, "wb") as out:
                    shutil.copyfileobj(src, out, CHUNK)
                os.chmod(target, info.mode & 0o777)
            # a link in a release archive is never expected: refusing it keeps the swap inside dest


def exec_self() -> None:
    """Replace this process with the same server command: after a swap, the new files are what runs next."""
    argv = list(getattr(sys, "orig_argv", None) or sys.argv)
    if not argv:
        return
    print(tagged("update", "restarting into the new release"), flush=True)
    try:
        os.execv(argv[0], argv)
    except OSError as e:
        print(f"[server] error: could not restart after the update: {e}; start the server again",
              file=sys.stderr, flush=True)


class Manager:
    """The one upgrade this server may run: the release check, the download and the swap of its own files."""

    def __init__(self, root, engine_bin=None, on_quiesce=None, on_restart=None):
        """root: the install tree to replace; engine_bin: the engine whose --version is this tree's version;
        on_quiesce: called before the files are replaced (a Windows engine holds its own executable open);
        on_restart: called once the new files are in place, to end the server into exec_self()."""
        self.root = Path(root)
        self.engine_bin = Path(engine_bin) if engine_bin else None
        self.on_quiesce = on_quiesce
        self.on_restart = on_restart
        self.lock = threading.Lock()
        self.current: str | None = None
        self.info: dict = {"latest": None, "available": False, "published": None, "notes": None,
                           "platform": platform_tag(), "asset": None, "reason": None}
        self.state = "idle"
        self.total = 0
        self.done = 0
        self.speed = 0
        self.error: str | None = None
        self._cancel = False
        self._restart = False
        self._checked_at: float | None = None
        self._retry_at = 0.0
        self._thread: threading.Thread | None = None

    # ---- what the page reads ----
    def snapshot(self) -> dict:
        """The check's answer, the download's progress and the state; the archive's URL stays here."""
        with self.lock:
            asset = self.info.get("asset") or None
            return {"current": self.current, "latest": self.info.get("latest"),
                    "available": bool(self.info.get("available")), "published": self.info.get("published"),
                    "notes": self.info.get("notes"), "platform": self.info.get("platform"),
                    "reason": self.info.get("reason"),
                    "asset": {"name": asset["name"], "size": asset.get("size")} if asset else None,
                    "state": self.state, "total": self.total, "done": self.done, "speed": self.speed,
                    "error": self.error, "source_tree": self.source_tree(), "busy": self.state in BUSY}

    def source_tree(self) -> bool:
        """Whether this tree is a git checkout: swapping files git tracks would leave it looking modified."""
        return (self.root / ".git").exists()

    def restart_requested(self) -> bool:
        """Whether the new files are in place: the server's loop ends, then exec_self() runs the new ones."""
        return self._restart

    # ---- the check ----
    def maybe_check(self, force: bool = False) -> None:
        """Start a release check in the background unless one runs or the last answer is still fresh; a test calls this with
        force and joins check_now()."""
        with self.lock:
            if self._thread is not None and self._thread.is_alive():
                return
            now = time.monotonic()
            if not force:
                if self._retry_at and now < self._retry_at:
                    return
                if self._checked_at is not None and now - self._checked_at < CHECK_EVERY_S:
                    return
            self.state = "checking"
            self.error = None
            thread = threading.Thread(target=self._check, name="upgrade-check", daemon=True)
            thread.start()
            self._thread = thread

    def check_now(self, timeout: float = 30.0) -> dict:
        """Run a check and wait for it: a test's way to have the answer without polling."""
        self.maybe_check(force=True)
        with self.lock:
            thread = self._thread
        if thread is not None:
            thread.join(timeout)
        return self.snapshot()

    def _check(self) -> None:
        current = self.current or engine_version(self.engine_bin)
        try:
            release = latest_release()
            tag = release["tag"]
            which = self.info.get("platform")
            asset = asset_for(release, tag, which) if which else None
            reason = None
            if self.source_tree():
                reason = "this server runs from a source tree: update it with git"
            elif which is None:
                reason = "Basalt publishes no release for this platform"
            elif asset is None:
                reason = f"release {tag} has no archive for {which}"
            known, newest = version_key(current), version_key(tag)
            available = bool(known and newest and newest > known)
            with self.lock:
                self.current = current
                self.info.update(latest=tag, available=available, published=release.get("published"),
                                 notes=release.get("notes"), asset=asset, reason=reason)
                self._checked_at = time.monotonic()
                self._retry_at = 0.0
                self.state = "idle"
            if available and reason is None:
                print(tagged("update", f"{current} -> {tag} is available (the console's menu)"), flush=True)
        except UpgradeError as e:
            with self.lock:
                self._retry_at = time.monotonic() + RETRY_AFTER_S
                self._checked_at = time.monotonic()
                self.state = "failed"
                self.error = str(e)
            print(tagged("update", f"the release check failed: {e}"), flush=True)

    # ---- the download and the swap ----
    def start(self) -> dict:
        """Begin downloading the release's archive; raises UpgradeError with the route's status when it cannot."""
        with self.lock:
            if self.state in BUSY:
                raise UpgradeError("an upgrade is already running", 409)
            if self.source_tree():
                raise UpgradeError("this server runs from a source tree: update it with git", 409)
            tag = self.info.get("latest")
            asset = self.info.get("asset")
            if not tag or not asset:
                raise UpgradeError("no release has been checked yet", 409)
            if not self.info.get("available"):
                raise UpgradeError(f"{self.current or 'this build'} is the newest release", 409)
            if self.info.get("reason"):
                raise UpgradeError(str(self.info["reason"]), 409)
            if not _download_url_ok(asset.get("url")):
                raise UpgradeError("the release's archive URL is not on GitHub", 502)
            self.state = "downloading"
            self.done = 0
            self.speed = 0
            self.error = None
            self._cancel = False
            self.total = int(asset.get("size") or 0)
        thread = threading.Thread(target=self._run, args=(dict(asset), tag), name="upgrade-download", daemon=True)
        thread.start()
        return self.snapshot()

    def cancel(self) -> bool:
        """Stop a running download and drop its bytes; a swap already under way is not interrupted."""
        with self.lock:
            if self.state != "downloading":
                return False
            self._cancel = True
            return True

    def _set(self, **fields) -> None:
        with self.lock:
            for key, value in fields.items():
                if key in ("state", "done", "speed", "total", "error"):
                    setattr(self, key, value)

    def _run(self, asset: dict, tag: str) -> None:
        try:
            archive = self._download(asset)
            self._set(state="installing", speed=0)
            print(tagged("update", f"installing {tag}"), flush=True)
            self._install(archive, tag)
            print(tagged("update", f"{tag} is in place; restarting"), flush=True)
            self._restart = True
            self._set(state="restarting", speed=0)
            if self.on_restart is not None:
                self.on_restart()
        except _Cancelled:
            self._set(state="idle", done=0, speed=0, error=None)
        except UpgradeError as e:
            self._set(state="failed", speed=0, error=str(e))
            print(tagged("update", f"the upgrade failed: {e}"), flush=True)
        except Exception as e:  # noqa: BLE001 - a swap that fails is the page's to show, never the server's end
            self._set(state="failed", speed=0, error=str(e))
            print(tagged("update", f"the upgrade failed: {type(e).__name__}: {e}"), flush=True)

    def _work(self) -> Path:
        work = self.root / UPDATE_DIR
        work.mkdir(parents=True, exist_ok=True)
        return work

    def _download(self, asset: dict) -> Path:
        work = self._work()
        target = work / Path(str(asset["name"])).name
        part = target.with_name(target.name + ".part")
        total = int(asset.get("size") or 0)
        offset = part.stat().st_size if part.is_file() else 0
        if total and offset > total:
            part.unlink(missing_ok=True)
            offset = 0
        if total and offset == total and not target.is_file():
            os.replace(part, target)        # the whole archive was already here
            return target
        response = None
        for _ in (0, 1):  # the second pass drops the Range when the origin answered a different one
            request = urllib.request.Request(str(asset["url"]), headers=_download_headers())
            if offset:
                request.add_header("Range", f"bytes={offset}-")
            try:
                response = urllib.request.urlopen(request, timeout=60)
            except urllib.error.HTTPError as e:
                if e.code == 416 and offset:
                    os.replace(part, target)
                    return target
                raise UpgradeError(f"the download failed: HTTP {e.code}", 502) from None
            except Exception as e:  # noqa: BLE001
                raise UpgradeError(f"could not reach the release's archive: {e}", 502) from None
            if offset and getattr(response, "status", 200) == 206:
                first, range_total = _content_range(response.headers.get("Content-Range"))
                if first != offset:
                    response.close()
                    part.unlink(missing_ok=True)
                    offset = 0
                    continue
                if range_total:
                    total = range_total
                mode = "ab"
            else:
                offset = 0
                mode = "wb"
                total = int(response.headers.get("Content-Length") or 0) or total
            break
        else:
            raise UpgradeError("the archive's origin answered a different range", 502)
        done = offset
        recent = [(time.monotonic(), done)]
        self._set(total=total, done=done)
        try:
            with response, open(part, mode) as out:
                while True:
                    with self.lock:
                        if self._cancel:
                            raise _Cancelled()
                    chunk = response.read(CHUNK)
                    if not chunk:
                        break
                    out.write(chunk)
                    done += len(chunk)
                    now = time.monotonic()
                    recent.append((now, done))
                    while len(recent) > 2 and now - recent[1][0] > SPEED_WINDOW_S:
                        recent.pop(0)
                    span = now - recent[0][0]
                    speed = int((done - recent[0][1]) / span) if span > 0.2 else 0
                    self._set(done=done, total=total or None, speed=speed)
        except _Cancelled:
            part.unlink(missing_ok=True)
            raise
        except Exception as e:  # noqa: BLE001 - the part stays, so a retry continues where this one stopped
            raise UpgradeError(f"the download stopped at {done} of {total or '?'} bytes: {e}", 502) from None
        if total and done != total:
            raise UpgradeError(f"the download ended at {done} of {total} bytes", 502)
        os.replace(part, target)
        self._set(done=done, total=done or total, speed=0)
        return target

    def _install(self, archive: Path, tag: str) -> None:
        """Unpack the archive, check it, then swap this tree's entries for the release's, old ones kept as a backup."""
        work = self._work()
        staging = work / f"staging-{tag}"
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir(parents=True)
        try:
            _extract(archive, staging)
            tops = [p for p in staging.iterdir() if p.is_dir()]
            if len(tops) != 1:
                raise UpgradeError("the archive does not hold one top directory", 502)
            top = tops[0]
            engine = top / "bin" / ("basalt.exe" if os.name == "nt" else "basalt")
            if not engine.is_file():
                raise UpgradeError(f"the archive has no {engine.relative_to(top)}", 502)
            for tool in (top / "bin").iterdir():        # a zip carries no POSIX mode: the release's tools must still run
                tool.chmod(tool.stat().st_mode | 0o755)
            if not (top / "serve" / "server.py").is_file():
                raise UpgradeError("the archive has no serve/server.py", 502)
            said = engine_version(engine)
            if said is None or version_key(said) != version_key(tag):
                raise UpgradeError(f"the new engine says {said or 'nothing'}, not {tag}", 502)
            if os.name == "nt" and self.on_quiesce is not None:
                self.on_quiesce()        # a Windows engine holds its own executable open: it ends before the swap
            backup = work / f"backup-{self.current or 'previous'}-{time.strftime('%Y%m%d-%H%M%S')}"
            self._swap(top, backup)
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        shutil.rmtree(staging, ignore_errors=True)
        try:
            archive.unlink()             # the unpacked tree is what was needed; the archive is a second 85 MiB
        except OSError:
            pass
        self._prune_backups(work)

    def _swap(self, top: Path, backup: Path) -> None:
        """Move each of the release's top entries into this tree, its predecessor into backup; put everything back when
        one move fails, so a half-swapped tree is never left running."""
        moved: list[tuple[str, bool]] = []
        try:
            for src in sorted(p for p in top.iterdir() if not p.name.startswith(".")):
                name = src.name
                dest = self.root / name
                had_old = dest.exists() or dest.is_symlink()
                if had_old:
                    backup.mkdir(parents=True, exist_ok=True)
                    os.replace(dest, backup / name)
                try:
                    os.replace(src, dest)
                except OSError:
                    if had_old:
                        os.replace(backup / name, dest)
                    raise
                moved.append((name, had_old))
        except OSError as e:
            for name, had_old in reversed(moved):
                try:
                    current = self.root / name
                    if current.exists() or current.is_symlink():
                        os.replace(current, top / name)
                    if had_old and (backup / name).exists():
                        os.replace(backup / name, current)
                except OSError:
                    pass
            raise UpgradeError(f"the files could not be replaced: {e}", 500) from None

    def _prune_backups(self, work: Path) -> None:
        """Keep the newest KEEP_BACKUPS previous installs; an older one is removed."""
        backups = sorted((p for p in work.iterdir() if p.is_dir() and p.name.startswith("backup-")),
                         key=lambda p: p.name)
        for old in (backups[:-KEEP_BACKUPS] if len(backups) > KEEP_BACKUPS else []):
            shutil.rmtree(old, ignore_errors=True)


def manager_for(shared, root=None, engine_bin=None, on_quiesce=None, on_restart=None) -> Manager:
    """The server's one manager, created on first use (a test's Shared may not have one)."""
    manager = getattr(shared, "upgrade", None)
    if manager is None:
        manager = Manager(root or ROOT, engine_bin=engine_bin, on_quiesce=on_quiesce, on_restart=on_restart)
        shared.upgrade = manager
    return manager
