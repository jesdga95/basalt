"""The models page's downloads: a model's pack fetched from Hugging Face, with the progress the page shows.

The pack's file name is not written down anywhere: the Hugging Face API lists the repository's .basalt files and the
model's own name picks the one that belongs to it (serve.model_catalog.belongs) — one file, or the parts NAME-01.basalt,
NAME-02.basalt, ... of a pack in parts. The bytes stream into FILE.part beside the other packs, and every part is
renamed into place together when all of them are whole — the first part last, so a crash mid-promotion never leaves a
first part whose rest is missing — and a half download never looks like a pack. A
download can be paused: its bytes stay in FILE.part beside FILE.part.json, a small record of the source validator
(ETag or Last-Modified) that produced them. A resume asks the origin for the rest with a Range request guarded by
If-Range; when the validator no longer matches, or a part has none, its bytes are dropped and the pack is read from
the start. One download runs at a time; a model's record keeps its last state for the page: resolving, downloading,
paused, done, failed or cancelled.
"""
from __future__ import annotations

import contextlib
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
_UNSATISFIED_RANGE = re.compile(r"bytes\s+\*/(\d+)", re.I)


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


def _origin(url: str) -> tuple[str, str, int | None]:
    """The origin of a URL: its scheme, host and effective port. Credentials may travel only within one origin."""
    parts = urllib.parse.urlsplit(url)
    scheme = parts.scheme.lower()
    try:
        port = parts.port
    except ValueError:
        port = None
    if port is None:
        port = 443 if scheme == "https" else 80 if scheme == "http" else None
    return scheme, (parts.hostname or "").lower(), port


class _SafeRedirects(urllib.request.HTTPRedirectHandler):
    """Follows redirects without carrying the Authorization header to another origin: HF's resolve/main answers with
    a redirect to its storage, and the token is for huggingface.co alone — urllib would otherwise send it wherever the
    redirect points, even back over plain HTTP to the same host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and _origin(newurl) != _origin(req.full_url):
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


_PART_NAME = re.compile(r"^(?P<base>.+)-(?P<index>\d\d)\.basalt$")


def _listing_packs(files: list[dict]) -> list[list[tuple[str, int | None]]]:
    """A repository listing's .basalt files by pack and in part order: one file for a pack in one file, or
    NAME-01.basalt, NAME-02.basalt, ... for a pack in parts. The engine names a pack by its first part (its header
    holds how many parts follow), so a part whose 01 is not there, and one past a gap, is no pack yet."""
    numbered: dict[str, dict[int, tuple[str, int | None]]] = {}
    packs: list[list[tuple[str, int | None]]] = []
    for f in files:
        name, size = Path(str(f.get("path", ""))).name, f.get("size")
        match = _PART_NAME.match(name)
        if match is None:
            packs.append([(name, size)])
        else:
            numbered.setdefault(match.group("base"), {})[int(match.group("index"))] = (name, size)
    for parts in numbered.values():
        run: list[tuple[str, int | None]] = []
        while len(run) + 1 in parts:
            run.append(parts[len(run) + 1])
        if run:
            packs.append(run)
    return packs


def _parts_total(parts: list[tuple[str, int | None]]) -> int | None:
    """The pack's whole size when the listing gave every part's, else None."""
    sizes = [size for _, size in parts]
    return sum(sizes) if sizes and all(isinstance(s, int) and s > 0 for s in sizes) else None


def pick_pack(repo: str, model_id: str, timeout: float = 30.0) -> list[tuple[str, int | None]]:
    """The files of repo's pack for model_id in part order, each with the size the listing gives it: one file, or the
    pack in parts (NAME-01.basalt, NAME-02.basalt, ...). The model's name picks the pack among those listed."""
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
    mine = [pack for pack in _listing_packs(files) if belongs(model_id, pack[0][0])]
    if not mine:
        names = ", ".join(Path(str(f["path"])).name for f in files)
        raise DownloadError(f"{repo} has no pack for {model_id}: {names}", 404)
    from serve.model_catalog import documented_packs
    for name in documented_packs(model_id):      # the docs' own order picks among a model's published quantizations,
        for pack in mine:                        # smallest first, so the default is never a bigger variant's accident
            if pack[0][0] == name:
                return pack
    mine.sort(key=lambda pack: (-_common_prefix(model_id, pack[0][0]), -sum(size or 0 for _, size in pack)))
    return mine[0]                               # the closest, largest name: for packs the docs do not list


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


def _unsatisfied_total(value: str | None) -> int | None:
    """Total representation length from a 416 Content-Range ("bytes */N"), or None when it cannot be read."""
    match = _UNSATISFIED_RANGE.match(value or "")
    return int(match.group(1)) if match is not None else None


def _meta_path(part: Path) -> Path:
    """The sidecar recording which source validator produced a .part file."""
    return part.with_name(part.name + ".json")


def _source_url(repo: str, name: str) -> str:
    return f"{_base()}/{repo}/resolve/main/{urllib.parse.quote(name)}?download=true"


def _response_validator(headers) -> str | None:
    """The validator an If-Range may carry: a strong ETag, else Last-Modified."""
    etag = (headers.get("ETag") or "").strip()
    if etag and not etag.startswith("W/"):
        return etag
    modified = (headers.get("Last-Modified") or "").strip()
    return modified or None


def _read_meta(part: Path) -> dict:
    try:
        data = json.loads(_meta_path(part).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _save_meta(part: Path, source: str, validator: str) -> None:
    """Atomically tie the partial file to the representation its bytes came from."""
    meta = _meta_path(part)
    tmp = meta.with_name(meta.name + ".tmp")
    tmp.write_text(json.dumps({"source": source, "validator": validator}) + "\n", encoding="utf-8")
    os.replace(tmp, meta)


def _drop_meta(part: Path) -> None:
    meta = _meta_path(part)
    for path in (meta, meta.with_name(meta.name + ".tmp")):
        path.unlink(missing_ok=True)


def _drop_part(part: Path) -> None:
    """Forget partial bytes and their validator together."""
    part.unlink(missing_ok=True)
    _drop_meta(part)


def _discard(part: Path) -> None:
    """Drop a part's bytes without letting a cleanup failure hide the download's outcome."""
    try:
        _drop_part(part)
    except OSError:
        pass


def _part_state(part: Path, source: str) -> tuple[int, str | None]:
    """(bytes, validator) of a part that belongs to source and may be continued; (0, None) otherwise."""
    try:
        offset = part.stat().st_size if part.is_file() else 0
    except OSError:
        return 0, None
    meta = _read_meta(part)
    validator = meta.get("validator")
    if offset > 0 and meta.get("source") == source and isinstance(validator, str) and validator:
        return offset, validator
    return 0, None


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
                rec.update(state="cancelled", speed=0, validator=None)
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
            args = (model_id, rec["repo"], rec["parts"], Path(rec["dir"]))
        threading.Thread(target=self._run, args=args, name=f"pack-download-{model_id}", daemon=True).start()
        return True

    def start(self, model_id: str, repo: str, target_dir, folder_lock=None) -> dict:
        """Find the pack and begin streaming it; raises DownloadError with the route's status when it cannot. `target_dir`
        may be a callable, read while `folder_lock` is held together with the record's reservation, so the folder
        cannot change between being read and being used without the lock being held across the pack lookup."""
        with (folder_lock if folder_lock is not None else contextlib.nullcontext()), self.lock:
            if any(rec.get("state") in RUNNING for rec in self.records.values()):
                raise DownloadError("another pack download is running", 409)
            if callable(target_dir):
                target_dir = target_dir()
            prior = self.records.get(model_id) or {}       # a failed download's parts, for a cancel before the lookup answers
            known = prior.get("parts") if prior.get("dir") == str(target_dir) else None
            self.records[model_id] = {"state": "resolving", "file": None, "done": 0, "total": None,
                                      "speed": 0, "error": None, "repo": repo, "dir": str(target_dir),
                                      "paused": False, "cancel": False, "validator": None, "parts": known or []}
        try:
            parts = pick_pack(repo, model_id)
        except DownloadError as e:
            if self._cancel_started(model_id, Path(target_dir), []):
                return {"model": model_id, "file": None, "size": None, "state": "cancelled"}
            self._update(model_id, state="failed", error=str(e))
            raise
        folder = Path(target_dir)
        name = parts[0][0]
        target = folder / name
        total = _parts_total(parts)
        if self._cancel_started(model_id, folder, parts):
            return {"model": model_id, "file": name, "size": total, "state": "cancelled"}
        if all((folder / part).is_file() for part, _ in parts):
            for part, _ in parts:
                _discard((folder / part).with_name(part + ".part"))  # the sidecars an interrupted promotion left
            here = total or target.stat().st_size
            self._update(model_id, state="done", file=name, done=here, total=here, speed=0, parts=parts)
            raise DownloadError(f"{name} is already here", 409)
        done = 0
        for part, size in parts:
            if (folder / part).is_file():
                done += size or (folder / part).stat().st_size     # a part promoted before a stop
                continue
            partial = (folder / part).with_name(part + ".part")
            offset, validator = _part_state(partial, _source_url(repo, part))
            if validator is None or (isinstance(size, int) and size > 0 and offset > size):
                _discard(partial)  # without the validator that produced them, partial bytes cannot be continued
                offset = 0
            done += offset
        try:
            folder.mkdir(parents=True, exist_ok=True)
            free = shutil.disk_usage(str(folder)).free
        except OSError as e:
            self._update(model_id, state="failed", error=str(e))
            raise DownloadError(f"cannot write to {folder}: {e}", 507) from None
        need = max(0, (total or 0) - done)
        if need > 0 and free < need + (need >> 6):
            why = f"{name} needs {_size_text(need)}, {_size_text(free)} free"
            self._update(model_id, state="failed", error=why)
            raise DownloadError(f"not enough disk space: {why}", 507)
        self._update(model_id, state="downloading", file=name, total=total, done=done, parts=parts)
        if self._cancel_started(model_id, folder, parts):
            return {"model": model_id, "file": name, "size": total, "state": "cancelled"}
        if self._is_paused(model_id):
            self._update(model_id, state="paused", speed=0)
            return {"model": model_id, "file": name, "size": total, "state": "paused"}
        threading.Thread(target=self._run, args=(model_id, repo, parts, folder),
                         name=f"pack-download-{model_id}", daemon=True).start()
        return {"model": model_id, "file": name, "size": total}

    def _update(self, model_id: str, **fields) -> None:
        with self.lock:
            rec = self.records.get(model_id)
            if rec is not None:
                rec.update(fields)

    def _is_paused(self, model_id: str) -> bool:
        with self.lock:
            rec = self.records.get(model_id)
            return bool(rec is not None and rec.get("paused"))

    def _cancel_started(self, model_id: str, folder: Path, parts: list) -> bool:
        """True when the download was cancelled while the pack was still being looked up: the record becomes
        cancelled and its parts go, even when a pause landed in the same window."""
        with self.lock:
            rec = self.records.get(model_id)
            if rec is None or not rec.get("cancel"):
                return False
            parts = parts or rec.get("parts") or []
            rec.update(state="cancelled", speed=0, validator=None, parts=parts)
            for part, _ in parts:
                _discard((folder / part).with_name(part + ".part"))
        return True

    def _unlink_part(self, rec: dict) -> None:
        """Drop the partial bytes of a pack — every part's — and their source sidecars."""
        if not rec.get("dir"):
            return
        for part, _ in rec.get("parts") or []:
            _discard(Path(rec["dir"], part + ".part"))

    def _check_stop(self, model_id: str) -> None:
        with self.lock:
            rec = self.records.get(model_id)
            if rec is None or rec.get("cancel"):
                raise _Cancelled()
            if rec.get("paused"):
                raise _Paused()

    def _run(self, model_id: str, repo: str, parts: list[tuple[str, int | None]], folder: Path) -> None:
        """Stream every part of the pack into its .part, then promote them all: a pack in parts is whole or it is
        not there, so the page never lists a part as a pack."""
        total = _parts_total(parts)
        done = 0
        promote: list[str] = []
        try:
            for name, size in parts:
                target = folder / name
                if target.is_file():
                    # a part already in place (promoted before a stop): nothing to fetch, and a .part or sidecar an
                    # interrupted promotion left beside it belongs to nobody
                    _discard(target.with_name(target.name + ".part"))
                    done += size or target.stat().st_size
                    continue
                done += self._fetch_part(model_id, repo, name, target, size, done, total, len(parts) == 1)
                promote.append(name)
            # the stop check, the promotion and the done state hold the lock: a cancel or pause that arrives
            # during the promotion is either seen here (honoured) or rejected once the pack is done, never dropped
            with self.lock:
                rec = self.records.get(model_id)
                if rec is None or rec.get("cancel"):
                    raise _Cancelled()
                if rec.get("paused"):
                    raise _Paused()
                ordered = [name for name in promote if name != parts[0][0]]
                if parts[0][0] in promote:
                    ordered.append(parts[0][0])       # the first part lands last, so a crash mid-promotion never leaves
                for name in ordered:                  # the catalog a first part whose rest is still a .part
                    part = (folder / name).with_name(name + ".part")
                    if not part.exists():
                        continue                      # renamed before an interrupted run stopped here
                    os.replace(part, folder / name)
                    _drop_meta(part)
                rec.update(state="done", done=done, total=total or done, speed=0, validator=None)
        except _Paused:
            self._update(model_id, state="paused", speed=0)
        except _Cancelled:
            for name, _ in parts:
                _discard((folder / name).with_name(name + ".part"))
            self._update(model_id, state="cancelled", speed=0, validator=None)
        except Exception as e:  # noqa: BLE001 - any failure is the page's to show; the parts stay for a resume
            self._update(model_id, state="failed", speed=0, error=str(e))

    def _fetch_part(self, model_id: str, repo: str, name: str, target: Path, size, base: int,
                    total: int | None, sole: bool) -> int:
        """Stream one part into its .part, continuing the bytes a partial file with the same source validator holds;
        returns the part's bytes when they are whole, the progress counting the parts before it as `base`."""
        part = target.with_name(target.name + ".part")
        url = _source_url(repo, name)
        part_total = size or 0
        response_total = 0                    # the origin's announced length: Content-Length or Content-Range total
        self._check_stop(model_id)
        offset, validator = _part_state(part, url)
        if validator is None:
            _discard(part)  # a part with no recorded source validator is not safe to continue
            offset = 0
        elif isinstance(size, int) and size > 0 and offset > size:
            _discard(part)
            offset = 0
            validator = None
        self._update(model_id, done=base + offset, validator=validator)
        response = None
        for _ in (0, 1):  # a rejected range drops the part and asks for the whole part on the second pass
            request = urllib.request.Request(url, headers=_headers())
            if offset:
                request.add_header("Range", f"bytes={offset}-")
                request.add_header("If-Range", validator)
            try:
                response = _OPENER.open(request, timeout=60)
            except urllib.error.HTTPError as e:
                if e.code != 416 or not offset:
                    raise
                same = _response_validator(e.headers) == validator
                complete = _unsatisfied_total(e.headers.get("Content-Range"))
                e.close()
                expected = size if isinstance(size, int) and size > 0 else complete
                if same and expected == offset and (complete is None or expected == complete):
                    # the validator is unchanged, the range starts at the part's end and the listing agrees: it is whole
                    return offset
                _discard(part)
                offset = 0
                validator = None
                part_total = size or 0
                response_total = 0
                self._update(model_id, done=base, validator=None)
                continue
            status = getattr(response, "status", 200)
            if offset and status == 206:
                first, range_total = _content_range(response.headers.get("Content-Range"))
                if first != offset or _response_validator(response.headers) != validator:
                    # the origin answered another range or another representation: start the part over
                    response.close()
                    _discard(part)
                    offset = 0
                    validator = None
                    part_total = size or 0
                    response_total = 0
                    self._update(model_id, done=base, validator=None)
                    continue
                if not range_total and not part_total:
                    # neither the listing nor the range names the total: this range could stop before the end of
                    # the file and still look whole, so drop it and ask for the whole part on the next pass
                    response.close()
                    _discard(part)
                    offset = 0
                    validator = None
                    response_total = 0
                    self._update(model_id, done=base, validator=None)
                    continue
                if range_total:
                    response_total = range_total
                elif response.headers.get("Content-Length"):
                    # the listing names the total, so a 206's Content-Length is its remaining bytes
                    response_total = offset + int(response.headers.get("Content-Length") or 0)
                if response_total and isinstance(size, int) and response_total != part_total:
                    response.close()
                    raise DownloadError(f"the origin announced {response_total} bytes but the listing says {part_total}")
                mode = "ab"
                _save_meta(part, url, validator)
            elif status == 200:
                if offset:
                    # If-Range did not match (or the origin ignored Range): these are not the part bytes' body
                    self._update(model_id, done=base, validator=None)
                offset = 0
                _discard(part)
                response_total = int(response.headers.get("Content-Length") or 0)
                if response_total and isinstance(size, int) and response_total != part_total:
                    response.close()
                    raise DownloadError(f"the origin announced {response_total} bytes but the listing says {part_total}")
                validator = _response_validator(response.headers)
                if validator:
                    _save_meta(part, url, validator)
                self._update(model_id, validator=validator)
                mode = "wb"
            else:
                response.close()
                raise DownloadError(f"the origin answered HTTP {status}")
            break
        else:
            raise DownloadError("the origin answered a different range")
        if total is None and sole and (part_total or response_total):
            total = part_total or response_total  # the listing gave no size: the origin's length is the total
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
                self._update(model_id, done=base + done, total=total, speed=speed)
        if part_total and done != part_total:
            raise DownloadError(f"the download ended at {done} of {part_total} bytes")
        if response_total and done != response_total:
            raise DownloadError(f"the download ended at {done} of {response_total} bytes")
        if not done:
            raise DownloadError("the download ended with no bytes")
        return done


_MANAGER_LOCK = threading.Lock()      # guards first use for Shared objects without a lock of their own


def lock_for(shared):
    """The lock a folder change and a download's start hold together: whichever takes it first finishes its decision
    (the folder saved, or the download reserved in the folder it read) before the other reads the state."""
    return getattr(shared, "pack_downloads_lock", _MANAGER_LOCK)


def manager_for(shared) -> Manager:
    """The server's one manager, created once even when the page's first requests arrive together."""
    with lock_for(shared):
        manager = getattr(shared, "pack_downloads", None)
        if manager is None:
            manager = Manager()
            shared.pack_downloads = manager
        return manager
