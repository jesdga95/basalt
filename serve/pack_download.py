"""The models page's downloads: a model's pack fetched from Hugging Face, with the progress the page shows.

The pack's file name is not written down anywhere: the Hugging Face API lists the repository's .basalt files and the
model's own name picks the one that belongs to it (serve.model_catalog.belongs). The bytes stream into FILE.part
beside the other packs and the finished file is renamed into place, so a half download never looks like a pack. A
download can be paused: its bytes stay in FILE.part and a later resume, or a later start of the same model after the
server restarted, asks the origin for the rest with a Range request. One download runs at a time; a model's record
keeps its last state for the page: resolving, downloading, paused, done, failed or cancelled.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from serve.model_catalog import belongs

CHUNK = 1 << 20                       # bytes per read: a progress update about every 40 ms at 25 MB/s
SPEED_WINDOW_S = 4.0                  # the speed shown is the last few seconds, not the whole download
RUNNING = ("resolving", "downloading")  # one download at a time: these states hold the disk
HF_DEFAULT = "https://huggingface.co"
_CONTENT_RANGE = re.compile(r"bytes\s+(\d+)-(\d+)/(\d+|\*)", re.I)


def _base() -> str:
    """The Hugging Face origin; a test points BASALT_HF_BASE at a local server."""
    return (os.environ.get("BASALT_HF_BASE") or HF_DEFAULT).rstrip("/")


class DownloadError(Exception):
    """A download that cannot start, or could not finish: status is the HTTP code the route answers with."""

    def __init__(self, message: str, status: int = 502):
        super().__init__(message)
        self.status = status


class _Cancelled(Exception):
    """The page cancelled the download: its bytes are dropped."""


class _Paused(Exception):
    """The page paused the download: its bytes stay in FILE.part for a resume."""


def _headers() -> dict:
    headers = {"User-Agent": "basalt-serve"}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


class _SafeRedirects(urllib.request.HTTPRedirectHandler):
    """Follows redirects without carrying the Authorization header to another host: HF's resolve/main answers with a
    redirect to its storage, and the token is for huggingface.co alone — urllib would otherwise send it there too."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urllib.parse.urlsplit(newurl).netloc != urllib.parse.urlsplit(req.full_url).netloc:
            new.remove_header("Authorization")
        return new


_OPENER = urllib.request.build_opener(_SafeRedirects)


def repo_path(pack_url) -> str | None:
    """owner/name of a Hugging Face repository URL, or None for anything else (the docs' pack field)."""
    try:
        parts = urllib.parse.urlsplit(str(pack_url or ""))
    except ValueError:
        return None
    if parts.netloc not in ("huggingface.co", "www.huggingface.co"):
        return None
    segments = [s for s in parts.path.split("/") if s]
    return "/".join(segments[:2]) if len(segments) >= 2 else None


def _common_prefix(model_id: str, name: str) -> int:
    """How far the squashed names agree: the closest name is the pack of a repository that lists several."""
    from serve.model_catalog import _squash
    a, b = _squash(model_id), _squash(Path(str(name)).stem)
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def _files(url: str, timeout: float):
    with _OPENER.open(urllib.request.Request(url, headers=_headers()), timeout=timeout) as r:
        data = json.load(r)
    if isinstance(data, dict):
        data = data.get("tree") or data.get("siblings") or []
    return data if isinstance(data, list) else []


def pick_pack(repo: str, model_id: str, timeout: float = 30.0) -> tuple[str, int | None]:
    """(file name, size) of repo's pack for model_id: the .basalt file the model's name picks from the API listing."""
    url = f"{_base()}/api/models/{repo}/tree/main"
    try:
        listing = _files(url, timeout)
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            raise DownloadError(f"Hugging Face refuses {repo} (HTTP {e.code}); set HF_TOKEN for a gated repository", 502) from None
        if e.code == 404:
            raise DownloadError(f"Hugging Face has no repository {repo}", 404) from None
        raise DownloadError(f"Hugging Face listed {repo} with HTTP {e.code}", 502) from None
    except Exception as e:  # noqa: BLE001 - a network failure is the answer, whatever its type
        raise DownloadError(f"could not reach Hugging Face: {e}", 502) from None
    files = [f for f in listing if isinstance(f, dict) and str(f.get("type", "file")) == "file"
             and str(f.get("path", "")).endswith(".basalt")]
    if not files:
        raise DownloadError(f"{repo} has no .basalt file", 404)
    mine = [f for f in files if belongs(model_id, str(f["path"]))]
    if not mine:
        names = ", ".join(Path(str(f["path"])).name for f in files)
        raise DownloadError(f"{repo} has no pack for {model_id}: {names}", 404)
    mine.sort(key=lambda f: (-_common_prefix(model_id, str(f["path"])), -(f.get("size") or 0)))
    best = mine[0]
    return Path(str(best["path"])).name, best.get("size")


def _size_text(n: int | None) -> str:
    if not isinstance(n, int) or n <= 0:
        return "?"
    return f"{n / 2**30:.1f} GiB" if n >= 2**30 else f"{n / 2**20:.0f} MiB"


def _content_range(value: str | None) -> tuple[int | None, int | None]:
    """(first byte, total) of a Range answer's Content-Range header; (None, None) when it cannot be read."""
    match = _CONTENT_RANGE.match(value or "")
    if match is None:
        return None, None
    total = None if match.group(3) == "*" else int(match.group(3))
    return int(match.group(1)), total


class Manager:
    """The downloads the models page started: one at a time, each with the state the page polls."""

    def __init__(self):
        self.lock = threading.Lock()
        self.records: dict[str, dict] = {}

    def snapshot(self) -> dict:
        """model id -> its last state, what the page needs and nothing of the thread's own bookkeeping."""
        fields = ("state", "file", "done", "total", "speed", "error")
        with self.lock:
            return {model: {k: rec.get(k) for k in fields} for model, rec in self.records.items()}

    def busy(self) -> list[str]:
        """The models whose download is resolving, downloading or paused: a folder change would detach them."""
        with self.lock:
            return [model for model, rec in self.records.items() if rec.get("state") in (*RUNNING, "paused")]

    def cancel(self, model_id: str) -> bool:
        """Stop a running download or drop a paused one, and remove its .part: the bytes are given up."""
        with self.lock:
            rec = self.records.get(model_id)
            if rec is None:
                return False
            if rec.get("state") == "paused":
                rec.update(state="cancelled", speed=0)
                self._unlink_part(rec)
                return True
            if rec.get("state") not in RUNNING:
                return False
            rec["cancel"] = True
            return True

    def pause(self, model_id: str) -> bool:
        """Ask a running download to stop after its next chunk and keep FILE.part for a resume."""
        with self.lock:
            rec = self.records.get(model_id)
            if rec is None or rec.get("state") not in RUNNING:
                return False
            rec["paused"] = True
            return True

    def resume(self, model_id: str) -> bool:
        """Continue a paused download from its FILE.part; raises DownloadError when another one is running."""
        with self.lock:
            rec = self.records.get(model_id)
            if rec is None or rec.get("state") != "paused":
                return False
            if any(other.get("state") in RUNNING for other in self.records.values()):
                raise DownloadError("another pack download is running", 409)
            rec.update(state="downloading", paused=False, cancel=False, speed=0, error=None)
            args = (model_id, rec["repo"], rec["file"], Path(rec["dir"]) / rec["file"], rec.get("total"))
        threading.Thread(target=self._run, args=args, name=f"pack-download-{model_id}", daemon=True).start()
        return True

    def start(self, model_id: str, repo: str, target_dir) -> dict:
        """Find the pack and begin streaming it; raises DownloadError with the route's status when it cannot."""
        with self.lock:
            if any(rec.get("state") in RUNNING for rec in self.records.values()):
                raise DownloadError("another pack download is running", 409)
            self.records[model_id] = {"state": "resolving", "file": None, "done": 0, "total": None,
                                      "speed": 0, "error": None, "repo": repo, "dir": str(target_dir),
                                      "paused": False, "cancel": False}
        try:
            name, size = pick_pack(repo, model_id)
        except DownloadError as e:
            self._update(model_id, state="failed", error=str(e))
            raise
        target = Path(target_dir) / name
        if target.is_file():
            self._update(model_id, state="done", file=name, done=target.stat().st_size,
                         total=target.stat().st_size, speed=0)
            raise DownloadError(f"{name} is already here", 409)
        part = target.with_name(target.name + ".part")
        offset = part.stat().st_size if part.is_file() else 0
        if isinstance(size, int) and size > 0 and offset > size:
            part.unlink(missing_ok=True)  # a part longer than the pack cannot be continued
            offset = 0
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            free = shutil.disk_usage(str(target.parent)).free
        except OSError as e:
            self._update(model_id, state="failed", error=str(e))
            raise DownloadError(f"cannot write to {target.parent}: {e}", 507) from None
        need = (size - offset) if isinstance(size, int) and size > 0 else 0
        if need > 0 and free < need + (need >> 6):
            why = f"{name} needs {_size_text(need)}, {_size_text(free)} free"
            self._update(model_id, state="failed", error=why)
            raise DownloadError(f"not enough disk space: {why}", 507)
        self._update(model_id, state="downloading", file=name, total=size, done=offset)
        if self._is_paused(model_id):
            self._update(model_id, state="paused", speed=0)
            return {"model": model_id, "file": name, "size": size, "state": "paused"}
        threading.Thread(target=self._run, args=(model_id, repo, name, target, size),
                         name=f"pack-download-{model_id}", daemon=True).start()
        return {"model": model_id, "file": name, "size": size}

    def _update(self, model_id: str, **fields) -> None:
        with self.lock:
            rec = self.records.get(model_id)
            if rec is not None:
                rec.update(fields)

    def _is_paused(self, model_id: str) -> bool:
        with self.lock:
            rec = self.records.get(model_id)
            return bool(rec is not None and rec.get("paused"))

    def _unlink_part(self, rec: dict) -> None:
        if rec.get("file") and rec.get("dir"):
            Path(rec["dir"], str(rec["file"]) + ".part").unlink(missing_ok=True)

    def _check_stop(self, model_id: str) -> None:
        with self.lock:
            rec = self.records.get(model_id)
            if rec is None or rec.get("cancel"):
                raise _Cancelled()
            if rec.get("paused"):
                raise _Paused()

    def _run(self, model_id: str, repo: str, name: str, target: Path, size) -> None:
        part = target.with_name(target.name + ".part")
        url = f"{_base()}/{repo}/resolve/main/{urllib.parse.quote(name)}?download=true"
        total = size or 0
        done = 0
        try:
            self._check_stop(model_id)
            offset = part.stat().st_size if part.is_file() else 0
            if isinstance(size, int) and size > 0:
                if offset > size:
                    part.unlink(missing_ok=True)
                    offset = 0
                elif offset == size:
                    os.replace(part, target)  # the whole pack is already here, only its name is missing
                    self._update(model_id, state="done", done=offset, total=size, speed=0)
                    return
            response = None
            for _ in (0, 1):  # the second pass drops the Range when the origin answered a different one
                request = urllib.request.Request(url, headers=_headers())
                if offset:
                    request.add_header("Range", f"bytes={offset}-")
                try:
                    response = _OPENER.open(request, timeout=60)
                except urllib.error.HTTPError as e:
                    if e.code == 416 and offset:
                        # a 416 only proves the offset is past the end, not that the part is whole: a stale part can
                        # be longer than the pack. Promote it only when the pack's known size is exactly the offset;
                        # otherwise drop it and start over.
                        if isinstance(size, int) and size == offset:
                            os.replace(part, target)
                            self._update(model_id, state="done", done=offset, total=offset, speed=0)
                            return
                        part.unlink(missing_ok=True)
                        offset = 0
                        continue
                    raise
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
                raise DownloadError("the origin answered a different range")
            done = offset
            recent = [(time.monotonic(), done)]
            with response, open(part, mode) as f:
                while True:
                    self._check_stop(model_id)
                    chunk = response.read(CHUNK)
                    if not chunk:
                        break
                    f.write(chunk)
                    done += len(chunk)
                    now = time.monotonic()
                    recent.append((now, done))
                    while len(recent) > 2 and now - recent[1][0] > SPEED_WINDOW_S:
                        recent.pop(0)
                    span = now - recent[0][0]
                    speed = int((done - recent[0][1]) / span) if span > 0.2 else 0
                    self._update(model_id, done=done, total=total or None, speed=speed)
            if total and done != total:
                raise DownloadError(f"the download ended at {done} of {total} bytes")
            os.replace(part, target)
            self._update(model_id, state="done", done=done, total=done or total, speed=0)
        except _Paused:
            self._update(model_id, state="paused", speed=0)
        except _Cancelled:
            part.unlink(missing_ok=True)
            self._update(model_id, state="cancelled", speed=0)
        except Exception as e:  # noqa: BLE001 - any failure is the page's to show; the part stays for a resume
            self._update(model_id, state="failed", speed=0, error=str(e))


def manager_for(shared) -> Manager:
    """The server's one manager, created on first use (a test's Shared may not have one)."""
    manager = getattr(shared, "pack_downloads", None)
    if manager is None:
        manager = Manager()
        shared.pack_downloads = manager
    return manager
