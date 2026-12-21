"""The Manage page's catalog and downloads: the packs Hugging Face offers for this engine, the ones this machine
already has, and the one download at a time the page starts, watches and cancels.

The catalog merges three sources: the model repos on Hugging Face (an author listing and each repo's file tree, read
through the public API and cached for a few minutes), the engine's own docs/models/models.json (the official names,
context ceilings and pack links a release ships beside serve/) and the models folder plus the running config (what is
downloaded and what is registered already). A pack too large for one file comes in parts named NAME-01.basalt,
NAME-02.basalt, ...; the catalog lists the pack once, under part 1.

A download writes each file to a hidden .part beside the others, resuming through a Range request and checking the
sha256 the tree metadata carries while the bytes stream in, so a finished part is verified with no second read.
Nothing here trusts a name from the page: repos and files are matched against the catalog's own rows before a byte
moves."""
from __future__ import annotations

import hashlib
import json
import os
import psutil
import re
import subprocess
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

from serve import ROOT
from serve import manage_config
from serve.config import config_dir, engine_flags_of
from serve.manage_config import pack_capabilities
from serve.manage_config import FILE_RE, PACK_RE

HF = "https://huggingface.co"
API = HF + "/api"
MODELS_JSON = ROOT / "docs" / "models" / "models.json"     # a release ships it beside serve/, as docs_api reads docs/
OFFICIAL_OWNER = "jesdga"
CATALOG_TTL_S = 300                                        # how long a catalog answer is served without re-reading HF
HTTP_TIMEOUT_S = 30
CHUNK = 1 << 20                                            # the download read size
SPEED_WINDOW_S = 2.0                                       # how often the job's bytes-per-second is re-measured
PART_RE = re.compile(r"^(?P<base>.+)-(?P<n>[0-9]{2})\.basalt$")
# the weight format as pack names carry it (NVFP4, MXFP8, UD-IQ2_XS, STQ-3.000bpw, ...), most specific first
QUANT_RES = (
    (re.compile(r"\bUD[-_]?IQ[0-9]_[A-Z0-9]+\b", re.I), lambda m: m.group(0).upper()),
    (re.compile(r"\bSTQ[-_]([0-9]+\.[0-9]+)bpw\b", re.I), lambda m: f"STQ {m.group(1)} bpw"),
    (re.compile(r"\bEXL3[-_]([0-9]+\.[0-9]+)bpw\b", re.I), lambda m: f"EXL3 {m.group(1)} bpw"),
    (re.compile(r"\bNVFP4\b", re.I), lambda m: "NVFP4"),
    (re.compile(r"\bMXFP8\b", re.I), lambda m: "MXFP8"),
    (re.compile(r"\bMXFP4\b", re.I), lambda m: "MXFP4"),
    (re.compile(r"\bIQ[0-9]{1,2}_[A-Z0-9]+\b", re.I), lambda m: m.group(0).upper()),
    (re.compile(r"\bQ[0-9]_[A-Z0-9_]+\b", re.I), lambda m: m.group(0).upper()),
    (re.compile(r"\b(?:FP8|F8)\b"), lambda m: "FP8"),
    (re.compile(r"\bINT8\b", re.I), lambda m: "INT8"),
    (re.compile(r"\b(?:BF16|FP16)\b", re.I), lambda m: m.group(0).upper()),
)


def quant_of(name: str) -> str:
    """The pack's weight format as its file name spells it (Mistral-5-Nano-Preview-MXFP4.basalt -> MXFP4), or ""
    when the name says none. Names only: the authoritative figure would need the pack's own header, and the catalog
    lists packs that are not on this machine yet."""
    for pattern, label in QUANT_RES:
        m = pattern.search(name)
        if m:
            return label(m)
    return ""


def pack_stem(name: str) -> str:
    """A pack file's model stem: the part 1's base for a part (Big-01.basalt -> Big), else the name without .basalt.
    The engine's parts of one pack share it."""
    m = PART_RE.match(name)
    return m.group("base") if m else name.removesuffix(".basalt")


def _hf_json(path: str):
    """One public HF API GET, its JSON answer. The caller decides what a catalog is worth without it."""
    with urllib.request.urlopen(API + path, timeout=HTTP_TIMEOUT_S) as r:   # noqa: S310 - the API prefix is fixed
        return json.loads(r.read().decode("utf-8", "replace"))


def official_models() -> list[dict]:
    """docs/models/models.json as a list, [] when this install ships none (a source tree without the docs folder)."""
    try:
        data = json.loads(MODELS_JSON.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    rows = data.get("models") if isinstance(data, dict) else None
    return [m for m in rows if isinstance(m, dict)] if isinstance(rows, list) else []


def _owner_of(pack_url) -> str | None:
    """The repo owner a models.json pack link names (https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt -> jesdga)."""
    if not isinstance(pack_url, str) or "huggingface.co/" not in pack_url:
        return None
    owner = pack_url.split("huggingface.co/", 1)[1].split("/")[0].strip()
    return owner or None


def _repo_of(pack_url) -> str | None:
    """The owner/repo pair a models.json pack link names, or None."""
    if not isinstance(pack_url, str) or "huggingface.co/" not in pack_url:
        return None
    repo = pack_url.split("huggingface.co/", 1)[1].strip().rstrip("/").split("?")[0]
    return repo if PACK_RE.match(repo) else None


def model_label(file_name: str) -> str:
    """A pack's model name as its file spells it, with the quant tag dropped (Qwen4-35B-A3B-NVFP4 ->
    Qwen4-35B-A3B), for rows whose maker ships no official name."""
    stem = file_name.removesuffix(".basalt")
    for pattern, _label in QUANT_RES:
        stem = pattern.sub("", stem)
    return re.sub(r"-{2,}", "-", stem).strip("-_.")


# ---------------------------------------------------------------- the catalog

def _repo_packs(repo: str) -> list[dict]:
    """One repo's packs from its file tree: part 1 of each, its later parts beside it, each file with the size and
    sha256 the tree metadata carries. A file without both is left out: the page would not know what it asks for."""
    try:
        entries = _hf_json(f"/models/{repo}/tree/main")
    except Exception:  # noqa: BLE001 - one unreachable repo is skipped, the rest of the catalog still answers
        return []
    files: dict[str, dict] = {}
    for e in entries or []:
        if not isinstance(e, dict) or not isinstance(e.get("path"), str) or not FILE_RE.match(e["path"]):
            continue
        lfs = e.get("lfs") if isinstance(e.get("lfs"), dict) else {}
        size, oid = lfs.get("size"), lfs.get("oid")
        if not isinstance(size, int) or size <= 0 or not isinstance(oid, str) or len(oid) != 64:
            continue
        files[e["path"]] = {"name": e["path"], "size": size, "sha256": oid}
    packs: dict[str, list[dict]] = {}
    for name, f in files.items():
        m = PART_RE.match(name)
        base = m.group("base") + ".basalt" if m else name
        packs.setdefault(base, []).append(f)
    out = []
    for parts in packs.values():
        parts.sort(key=lambda f: f["name"])                # -01 before -02: the pack runs in part order
        out.append({"files": parts, "bytes": sum(f["size"] for f in parts)})
    return out


class Catalog:
    """The packs this engine's Hugging Face repos offer, cached: one author listing and one tree read per repo, for
    CATALOG_TTL_S. `configured()` names the model files the running config points at (absolute path -> alias), so a
    row can say it is registered already."""

    def __init__(self, configured, models_dir: Path):
        self.configured = configured                       # () -> {absolute model path: alias}
        self.models_dir = Path(models_dir)
        self._lock = threading.Lock()
        self._at = 0.0
        self._rows: list[dict] = []
        self._owners: list[str] = []

    def _read(self) -> None:
        official = official_models()
        known = {_repo_of(m.get("pack")): m for m in official}
        owners = list(dict.fromkeys([OFFICIAL_OWNER] + [o for o in (_owner_of(m.get("pack")) for m in official) if o]))
        rows: list[dict] = []
        for owner in owners:
            try:
                repos = _hf_json(f"/models?author={owner}&limit=100")
            except Exception:  # noqa: BLE001 - no network: the page reads the empty catalog and says so
                repos = []
            for r in repos or []:
                repo = r.get("id") if isinstance(r, dict) else None
                if isinstance(repo, str) and PACK_RE.match(repo):
                    for pack in _repo_packs(repo):
                        m = known.get(repo) or {}
                        rows.append({"repo": repo, "file": pack["files"][0]["name"], "files": pack["files"],
                                     "bytes": pack["bytes"], "quant": quant_of(pack["files"][0]["name"]),
                                     "official": bool(m), "model": m.get("name") or "",
                                     "model_id": m.get("id") or "", "max_context": m.get("maxContext"),
                                     "max_gpus": m.get("maxGpus"),
                                     "input": m.get("input") or [], "guide": m.get("guide") or ""})
        self._rows, self._owners, self._at = rows, owners, time.time()

    def rows(self) -> dict:
        """The catalog as the page lists it: one row per pack, the engine maker's repos first, then a model's other
        makers, each section by model and within it the smaller pack first; installed and registered marked; and at
        the end, the packs this machine holds that no repo ships (converted by hand, say)."""
        with self._lock:
            if time.time() - self._at >= CATALOG_TTL_S:
                self._read()
            rows, at, owners = [dict(r) for r in self._rows], self._at, list(self._owners)
            repo_names = {f["name"] for r in self._rows for f in r["files"]}
        have = {str(p): alias for p, alias in self.configured().items()}
        for row in rows:
            first = self.models_dir / row["file"]
            path = str(first) if first.is_file() else \
                next((p for p in have if p == row["file"] or p.endswith("/" + row["file"])), None)
            row["installed"] = path is not None
            row["path"] = path
            row["alias"] = have.get(path) if path else None

        def order(r: dict):
            if r.get("local"):
                return (3, "", "", r["file"].lower())
            owner = r["repo"].split("/")[0]
            maker = 0 if owner == OFFICIAL_OWNER else 1 if r["official"] else 2
            model = (r["model"] or model_label(r["file"])).lower()
            return (maker, r["repo"].lower(), model, r["bytes"], r["file"].lower())
        rows.extend(self._local_packs(have, repo_names))
        rows.sort(key=order)
        return {"packs": rows, "read_at": at, "owners": owners}

    def _local_packs(self, have: dict, repo_names: set) -> list[dict]:
        """The models folder's own packs: every .basalt whose name matches no repo row, a multi-part pack under its
        part 1. The folder is read on every call, so a pack converted or copied in shows up without waiting out the
        catalog's cache."""
        if not self.models_dir.is_dir():
            return []
        out, seen = [], set()
        for f in sorted(self.models_dir.glob("*.basalt")):
            if f.name in seen or f.name in repo_names:
                continue
            stem = pack_stem(f.name)
            names = [f.name] + [p.name for p in sorted(self.models_dir.glob(stem + "-??.basalt"))]
            seen.update(names)
            files = []
            for n in names:
                fp = self.models_dir / n
                if fp.is_file():
                    files.append({"name": n, "size": fp.stat().st_size, "sha256": ""})
            if not files:
                continue
            path = str(self.models_dir / names[0])
            out.append({"repo": "", "file": names[0], "files": files, "bytes": sum(x["size"] for x in files),
                        "quant": quant_of(names[0]), "official": False, "local": True,
                        "model": "", "model_id": "", "max_context": None, "input": [], "guide": "",
                        "installed": True, "path": path, "alias": have.get(path)})
        return out


# ---------------------------------------------------------------- the download

class Cancelled(Exception):
    """The page called the download off; the .part files stay for the next try."""


def _content_range_start(header: str | None) -> int | None:
    """The offset a 206's Content-Range names (bytes 100-200/300 -> 100), or None when unreadable."""
    if not header or not header.startswith("bytes "):
        return None
    head = header[6:].split("/")[0].split("-")[0].strip()
    return int(head) if head.isdigit() else None


class Pull:
    """One download job: a pack's files, in part order, over one worker thread. Each file lands as a hidden .part
    beside its final name and moves into place once its sha256 matches; a successful job leaves the pack complete."""

    def __init__(self, files: list[dict], dest: Path, sidecar: Path | None = None):
        self.files = files                                 # [{repo, name, size, sha256}], the pack's part order
        self.dest = dest
        self.sidecar = sidecar
        self.started = time.time()
        self.state = "downloading"                         # downloading, success, error, cancelled
        self.error = None
        self.progress = [{"name": f["name"], "size": f["size"], "done": 0, "state": "downloading"}
                         for f in files]
        self.speed = None
        self._cancel = threading.Event()
        self._lock = threading.Lock()
        self._beat = [time.monotonic(), 0]                 # when the speed window opened, bytes done then
        self._write_sidecar()
        threading.Thread(target=self._run, daemon=True, name="manage-pull").start()

    def _write_sidecar(self) -> None:
        """The job on one line beside the parts: a restart rebuilds the same download from it instead of waiting
        for the page to ask again. Removed when the job settles."""
        if not self.sidecar:
            return
        try:
            self.sidecar.write_text(json.dumps({"files": self.files}), encoding="utf-8")
        except OSError:
            self.sidecar = None

    def _drop_sidecar(self) -> None:
        if self.sidecar and self.sidecar.exists():
            self.sidecar.unlink(missing_ok=True)

    def _run(self) -> None:
        total = sum(f["size"] for f in self.files)
        try:
            free = psutil.disk_usage(str(self.dest)).free
        except Exception:  # noqa: BLE001 - no space figure: the engine's own start checks are the backstop
            free = None
        if free is not None and free <= total:
            self._fail(f"{self.dest}: {total} bytes needed, {free} free")
            return
        for i, f in enumerate(self.files):
            try:
                self._file(i, f)
            except Cancelled:
                with self._lock:
                    self.state = "cancelled"
                self._drop_sidecar()                        # a cancel stays cancelled, across restarts too
                return
            except Exception as e:  # noqa: BLE001 - the job stops; the parts stay for the next try
                self._fail(str(e) or e.__class__.__name__)
                self._drop_sidecar()                        # sha mismatch removed the part: nothing to resume
                return
        with self._lock:
            self.state = "success"
        self._drop_sidecar()

    def _file(self, i: int, f: dict) -> None:
        name, final = f["name"], self.dest / f["name"]
        temp = self.dest / f".{name}.part"
        if final.is_file() and final.stat().st_size == f["size"]:
            self.progress[i].update(done=f["size"], state="done")   # finished in an earlier life of this job
            return
        url = f.get("url") or f"{HF}/{f['repo']}/resolve/main/{urllib.parse.quote(name)}"
        done = temp.stat().st_size if temp.is_file() else 0
        if done > f["size"]:
            temp.unlink()                                  # a part of another, larger attempt: start over
            done = 0
        sha = hashlib.sha256()
        fresh = done == 0
        if done:                                            # the hash covers the whole file: feed it the part first
            with open(temp, "rb") as held:
                held.seek(0)
                while (chunk := held.read(CHUNK)):
                    sha.update(chunk)
            self.progress[i]["done"] = done                 # resumed from a part of an earlier try
        while True:
            if done >= f["size"]:
                break
            if self._cancel.is_set():
                self.progress[i]["state"] = "cancelled"
                raise Cancelled()
            req = urllib.request.Request(url)
            if done:
                req.add_header("Range", f"bytes={done}-")
            with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_S) as r:   # noqa: S310 - the catalog's own URL
                if r.status == 206:
                    start = _content_range_start(r.headers.get("Content-Range"))
                    if start != done:
                        raise OSError(f"{name}: the server resumed at {start}, not {done}")
                elif r.status == 200 and not fresh:
                    done, sha, fresh = 0, hashlib.sha256(), True    # the Range was ignored: read from the top
                    self.progress[i]["done"] = 0
                elif r.status != 200:
                    raise OSError(f"{name}: HTTP {r.status}")
                with open(temp, "r+b" if done else "wb") as out:
                    out.seek(done)
                    while True:
                        if self._cancel.is_set():
                            self.progress[i]["state"] = "cancelled"
                            raise Cancelled()
                        chunk = r.read(CHUNK)
                        if not chunk:
                            break
                        out.write(chunk)
                        sha.update(chunk)
                        done += len(chunk)
                        self._step(i, done)
        if done != f["size"]:
            raise OSError(f"{name}: the stream ended at {done} of {f['size']} bytes; the part is kept for the next try")
        if sha.hexdigest() != f["sha256"]:
            temp.unlink()                                  # complete but wrong: there is nothing to resume from
            raise OSError(f"{name}: the sha256 does not match what the repo publishes")
        os.replace(temp, final)
        self.progress[i].update(done=done, state="done")

    def _step(self, i: int, done: int) -> None:
        now = time.monotonic()
        with self._lock:
            self.progress[i]["done"] = done
            opened, then = self._beat
            span = now - opened
            if span >= SPEED_WINDOW_S:
                self.speed = (sum(f["done"] for f in self.progress) - then) / span
                self._beat = [now, sum(f["done"] for f in self.progress)]

    def _fail(self, message: str) -> None:
        with self._lock:
            self.state = "error"
            self.error = message

    def cancel(self) -> None:
        self._cancel.set()

    def snapshot(self) -> dict:
        """The job as the page polls it: the overall state, every file's, and the bytes."""
        with self._lock:
            progress = [dict(f) for f in self.progress]
            done = sum(f["done"] for f in progress)
            total = sum(f["size"] for f in progress)
            return {"state": self.state, "error": self.error, "files": progress, "done": done, "total": total,
                    "percent": int(100 * done / total) if total else None,
                    "bytes_per_s": self.speed, "started": self.started}

    def active(self) -> bool:
        return self.state == "downloading"


class Puller:
    """The server's one download slot: a pack until it is done, cancelled or failed, then the next."""

    def __init__(self, catalog: Catalog, models_dir: Path):
        self.catalog = catalog
        self.models_dir = Path(models_dir)
        self.current: Pull | None = None
        self.resumed = False
        self._lock = threading.Lock()

    def start(self, repo: str, names) -> dict:
        """Start one pack's download. The repo and every file name must be rows of the catalog, so nothing the page
        invented becomes a URL; the files run in their part order. ValueError for a bad ask or a busy slot."""
        repo = str(repo or "").strip()
        pack = next((p for p in self.catalog.rows()["packs"] if p["repo"] == repo), None)
        if pack is None:
            raise ValueError(f"{repo!r} is not in the catalog (GET /api/manage/catalog lists the repos)")
        if not isinstance(names, list) or not names:
            raise ValueError("files: the pack's file names, as the catalog lists them")
        by_name = {f["name"]: f for f in pack["files"]}
        picked = []
        for n in names:
            n = str(n)
            if n not in by_name:
                raise ValueError(f"{n!r} is not a file of {repo}")
            picked.append(n)
        picked.sort(key=lambda n: [f["name"] for f in pack["files"]].index(n))
        with self._lock:
            if self.current is not None and self.current.active():
                raise ValueError("a pack is downloading already; wait for it or cancel it")
            self.models_dir.mkdir(parents=True, exist_ok=True)
            self.current = Pull([{**by_name[n], "repo": repo} for n in picked], self.models_dir)
            return self.current.snapshot()

    def snapshot(self) -> dict | None:
        return self.current.snapshot() if self.current is not None else None

    def busy(self) -> bool:
        return self.current is not None and self.current.active()

    def cancel(self) -> bool:
        if self.busy():
            self.current.cancel()
            return True
        return False

    def resume_interrupted(self) -> dict | None:
        """Rebuild a download that a restart cut in half, from the sidecar the job left beside its parts. Called
        once, on the hub's first use: the .part files and the sidecar are the whole record, so what resumes is
        exactly what was running. A sidecar whose parts are already complete is cleaned up instead."""
        if self.resumed:
            return None
        self.resumed = True
        sidecars = sorted(self.models_dir.glob(".*.basalt.part.meta"))
        if not sidecars:
            return None
        newest = max(sidecars, key=lambda s: s.stat().st_mtime)
        for stale in sidecars:
            if stale is not newest:
                stale.unlink(missing_ok=True)
        try:
            job = json.loads(newest.read_text(encoding="utf-8"))
            files = [f for f in job.get("files", []) if manage_config.FILE_RE.match(f.get("name", ""))]
        except (OSError, ValueError):
            newest.unlink(missing_ok=True)
            return None
        if not files:
            newest.unlink(missing_ok=True)
            return None
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.current = Pull(files, self.models_dir, sidecar=newest)
        return self.current.snapshot()
class Manage:
    """The Manage page's hub over one start: the catalog, the one download slot and the config writes, each reading
    this server's models folder, config file and engine binary. The handler reaches it through `shared.manage`.
    `restart_argv` is how this process was started (python -m serve.server ...), or None when a restart in place
    cannot know how to bring the server back."""

    def __init__(self, models_dir: Path, config_path: str | None, engine_bin: str | None):
        self.models_dir = Path(models_dir)
        self.config_path = config_path
        self.engine_bin = engine_bin
        self.restart_argv: list[str] | None = None
        self._options: dict | None = None
        self._capabilities: dict = {}                  # probed once per file: the engine's word on a pack
        self.catalog = Catalog(lambda: manage_config.configured_paths(config_path), models_dir)
        self.puller = Puller(self.catalog, models_dir)

    def capabilities(self, alias: str) -> dict | None:
        """The engine's word on a registered entry's pack: its gpu-mode verdicts and KV list, probed once per file.
        None when there is nothing to ask (no engine binary, no config, no such alias or file)."""
        raw = manage_config.entry_probe_inputs(self.config_path, alias)
        if raw is None:
            return None
        key = (raw["path"], raw["mtime"], self.engine_bin)
        cached = self._capabilities.get(alias)
        if cached is not None and cached.get("_key") == key:
            return cached
        if not self.engine_bin:
            return None
        cap = pack_capabilities(self.engine_bin, raw["path"], raw["gpu"])
        cap["_key"] = key
        self._capabilities[alias] = cap
        return cap

    def delete_plan(self, name: str) -> dict:
        return delete_plan(self.models_dir, self.config_path, name)

    def delete_pack(self, name: str) -> dict:
        return delete_pack(self.models_dir, self.config_path, name, self.engine_bin)

    def option_catalog(self) -> dict:
        """The settings each section may hold. The engine binary's own flag list is asked once and kept: the catalog
        offers only what this engine accepts."""
        if self._options is None:
            known = None
            if self.engine_bin:
                try:
                    known = engine_flags_of(self.engine_bin)
                except ValueError:
                    known = None
            self._options = option_catalog(known)
        return self._options


def restart(argv: list[str], router, delay_s: float = 0.5) -> None:
    """Re-exec this server in place once `delay_s` has passed, on a thread of its own so the restart answer goes out
    first. The engines come down the way Ctrl+C takes them (their own QUIT, no orphans holding VRAM), and execv
    replaces the process image: same PID, the config file read fresh at start. The page reloads when /health
    answers again."""
    def run():
        time.sleep(delay_s)
        print("[manage] restarting in place: the config file is re-read at start", flush=True)
        try:
            router.stop()
        except Exception:  # noqa: BLE001 - the exec replaces everything anyway; do not skip it for a stop error
            pass
        os.execv(argv[0], argv)          # noqa: S606 - the argv is this process's own start command
    threading.Thread(target=run, daemon=True, name="manage-restart").start()


def option_catalog(known: set[str] | None = None) -> dict:
    """The settings each section may hold, from the flag table: a model entry's own options and the engine flags it may
    carry, the engine defaults, and the server's own. `known` is the engine binary's own flag list, so a flag the
    running engine does not take is not offered; None offers every flag the table declares. Each item carries its
    type, choices and default as the table spells them, for the page's add-a-setting rows."""
    from serve.config import ENGINE_FLAGS, SERVER_FLAGS, flag_table

    def items(keys, table):
        out = []
        for k in keys:
            f = flag_table.facts(table[k])
            out.append({"key": k, "type": f.get("type") or "", "choices": f.get("choices"),
                        "default": f.get("default"), "action": f.get("action")})
        return out

    entry = sorted(k for k, e in SERVER_FLAGS.items()
                   if flag_table.facts(e).get("scope") in ("model-entry", "entry"))
    engine = sorted(f for f in ENGINE_FLAGS if known is None or ("--" + f) in known)
    server = sorted(k for k, e in SERVER_FLAGS.items()
                    if flag_table.facts(e).get("scope") not in ("command-line", "model-entry", "entry")
                    and not flag_table.facts(e).get("hidden")
                    and k not in ("api-key", "api-key-file", "engine-bin", "config"))
    return {"entry": items(entry, SERVER_FLAGS), "engine": items(engine, ENGINE_FLAGS), "server": items(server, SERVER_FLAGS)}


def models_dir_of(a) -> Path:
    """The models folder this start names: a value that came from the config file arrives resolved beside it already;
    the command line's or the default reads beside the config file too, or beside the working directory with no
    config file."""
    p = Path(a.models_dir or "models")
    if not p.is_absolute():
        p = (config_dir(a.config) if a.config else Path.cwd()) / p
    return p


def delete_plan(models_dir: Path, config_path: str | None, name: str) -> dict:
    """What deleting `name` removes: the pack's files (a multi-part pack's later parts with its part 1), any .part
    left over from a stopped download, the config entry that names it, and that model's totals file. Nothing is
    touched here; the caller shows the plan and asks twice before calling `delete_pack`."""
    if not isinstance(name, str) or not FILE_RE.match(name):
        raise ValueError("file: the pack's file name, as the catalog or the models folder lists it")
    here = Path(models_dir)
    stem = pack_stem(name)
    names = sorted({name, *(p.name for p in here.glob(stem + "-??.basalt"))})
    files, bytes_total = [], 0
    for n in names:
        f = here / n
        if f.is_file():
            files.append(n)
            bytes_total += f.stat().st_size
    for leftover in sorted(here.glob(f".{stem}.basalt.part")):
        files.append(leftover.name)
        bytes_total += leftover.stat().st_size
    configured = manage_config.configured_paths(config_path)
    part_paths = {str(here / n) for n in names}
    alias = next((a for p, a in configured.items() if p in part_paths), None)
    totals = None
    if alias and config_path:
        from serve.totals import totals_path_for_model, totals_path_of
        base = totals_path_of(None, config_path)
        if base:
            candidate = Path(totals_path_for_model(base, alias))
            if candidate.is_file():
                totals = str(candidate)
    return {"file": name, "files": files, "bytes": bytes_total, "alias": alias, "totals": totals}


def delete_pack(models_dir: Path, config_path: str | None, name: str, engine_bin: str | None) -> dict:
    """Delete a model for good: its config entry (validated and backed up like any settings save, and refused when it
    is the config's last model), then its files and its totals file. The caller refuses a pack whose model is loaded
    or parked: the engine holds it open."""
    plan = delete_plan(models_dir, config_path, name)
    changed: list[str] = []
    if plan["alias"]:
        if not config_path:
            raise ValueError("this server runs without a config file; remove the model's entry by hand")
        removed = manage_config.remove_entry(config_path, plan["alias"], engine_bin)
        changed = removed["changed"]
    removed_files = []
    for n in plan["files"]:
        f = Path(models_dir) / n
        try:
            f.unlink()
            removed_files.append(n)
        except FileNotFoundError:
            pass
    if plan["totals"]:
        Path(plan["totals"]).unlink(missing_ok=True)
    return {"status": "deleted", "file": plan["file"], "alias": plan["alias"], "files": removed_files,
            "bytes": plan["bytes"], "changed": changed}
