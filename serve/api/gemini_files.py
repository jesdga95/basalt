"""The Files API and the cached contents behind `cachedContent`: what a server keeps for its Gemini clients, in memory
for the life of the process. An upload follows Google's resumable protocol (X-Goog-Upload-* headers) or its single
multipart request; a cached content is a stored prefix (system instruction, contents, tools) later requests name."""
from __future__ import annotations

import base64
import hashlib
import threading
import time
from datetime import datetime, timezone

FILE_TTL_S = 48 * 3600            # Google keeps a file 48 hours
FILE_BYTES_MAX = 512 << 20       # the uploaded bytes held at once
CACHE_TTL_S = 3600               # a cache lives an hour unless its ttl says otherwise
CACHES_MAX = 32


def rfc3339(stamp: float | None = None) -> str:
    at = datetime.fromtimestamp(time.time() if stamp is None else stamp, timezone.utc)
    return at.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def parse_ttl(value, default: float) -> float:
    """A cache's ttl: seconds as a number or as Google's "123.45s" string."""
    if value is None:
        return default
    seconds = value
    if isinstance(value, str):
        try:
            seconds = float(value[:-1]) if value.endswith("s") else float(value)
        except ValueError:
            seconds = None
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not 0 < seconds <= 365 * 86400:
        raise ValueError("ttl: seconds, up to a year, as a number or a \"123.45s\" string")
    return float(seconds)


class Files:
    """Uploaded files by id: their bytes, their mime type and their metadata row."""

    def __init__(self, bytes_max: int = FILE_BYTES_MAX):
        self.lock = threading.Lock()
        self.items: dict[str, dict] = {}            # id -> {"mime", "name", "data": bytearray, "final": bool, ...}
        self.bytes_max = bytes_max

    def _purge(self):
        now = time.time()
        for fid in [f for f, v in self.items.items() if v.get("expires", now) < now]:
            self.items.pop(fid, None)

    def start(self, mime: str, display: str | None) -> str:
        with self.lock:
            self._purge()
            fid = hashlib.sha256(f"{time.time_ns()}{len(self.items)}".encode()).hexdigest()[:32]
            self.items[fid] = {"mime": mime, "display": display, "data": bytearray(), "final": False,
                               "created": time.time()}
            return fid

    def held(self) -> int:
        return sum(len(v["data"]) for v in self.items.values())

    def append(self, fid: str, data: bytes):
        with self.lock:
            item = self.items.get(fid)
            if item is None:
                raise KeyError(fid)
            if self.held() + len(data) > self.bytes_max:
                raise OverflowError
            item["data"] += data

    def finalize(self, fid: str) -> dict:
        with self.lock:
            item = self.items.get(fid)
            if item is None:
                raise KeyError(fid)
            item["final"] = True
            item["expires"] = time.time() + FILE_TTL_S
            return self._row(fid, item)

    def _row(self, fid: str, item: dict) -> dict:
        stamp = rfc3339(item["created"])
        return {"name": f"files/{fid}", "displayName": item["display"] or f"file-{fid[:10]}",
                "mimeType": item["mime"], "sizeBytes": str(len(item["data"])), "createTime": stamp,
                "updateTime": rfc3339(), "expireTime": rfc3339(item.get("expires", time.time() + FILE_TTL_S)),
                "sha256": base64.b64encode(hashlib.sha256(item["data"]).digest()).decode(),
                "uri": f"https://generativelanguage.googleapis.com/v1beta/files/{fid}", "state": "ACTIVE"}

    def get(self, name: str):
        """(id, row) of the file `name` names ("files/<id>", an upload URL or a bare id), or (None, None)."""
        fid = name.rstrip("/").rsplit("/", 1)[-1].split("?")[0] if name else ""
        with self.lock:
            self._purge()
            item = self.items.get(fid)
            return (fid, self._row(fid, item)) if item is not None and item["final"] else (None, None)

    def bytes(self, fid: str) -> bytes:
        with self.lock:
            return bytes(self.items[fid]["data"])

    def delete(self, name: str) -> bool:
        fid = name.rstrip("/").rsplit("/", 1)[-1].split("?")[0] if name else ""
        with self.lock:
            return self.items.pop(fid, None) is not None

    def list(self) -> list[dict]:
        with self.lock:
            self._purge()
            return [self._row(fid, v) for fid, v in sorted(self.items.items(), key=lambda kv: kv[1]["created"])
                    if v["final"]]


class Caches:
    """The created cachedContents: a stored request prefix with its metadata."""

    def __init__(self):
        self.lock = threading.Lock()
        self.items: dict[str, dict] = {}            # id -> {"body", "created", "expires", "tokens"}

    def _purge(self):
        now = time.time()
        for cid in [c for c, v in self.items.items() if v["expires"] < now]:
            self.items.pop(cid, None)

    def create(self, body: dict, tokens: int) -> dict:
        with self.lock:
            self._purge()
            if len(self.items) >= CACHES_MAX:
                raise OverflowError
            cid = hashlib.sha256(f"cache{time.time_ns()}".encode()).hexdigest()[:32]
            created = time.time()
            self.items[cid] = {"body": body, "created": created, "expires": created + parse_ttl(body.get("ttl"), CACHE_TTL_S),
                               "tokens": tokens}
            return self._row(cid, self.items[cid])

    @staticmethod
    def _row(cid: str, item: dict) -> dict:
        body = item["body"]
        return {"name": f"cachedContents/{cid}", "model": body["model"], "displayName": body.get("displayName") or "",
                "createTime": rfc3339(item["created"]), "updateTime": rfc3339(item["created"]),
                "expireTime": rfc3339(item["expires"]), "usageMetadata": {"totalTokenCount": item["tokens"]},
                **({"ttl": body["ttl"]} if body.get("ttl") is not None else {})}

    def get(self, name: str):
        """(id, stored) for "cachedContents/<id>" or a bare id, or (None, None)."""
        cid = name.rstrip("/").rsplit("/", 1)[-1] if name else ""
        with self.lock:
            self._purge()
            return (cid, self.items[cid]) if cid in self.items else (None, None)

    def row(self, name: str) -> dict:
        return self._row(name.rsplit("/", 1)[-1], self.items[name.rsplit("/", 1)[-1]])

    def delete(self, name: str) -> bool:
        cid = name.rstrip("/").rsplit("/", 1)[-1] if name else ""
        with self.lock:
            return self.items.pop(cid, None) is not None

    def list(self) -> list[dict]:
        with self.lock:
            self._purge()
            return [self._row(cid, v) for cid, v in sorted(self.items.items(), key=lambda kv: kv[1]["created"])]

    def update(self, cid: str, fields: dict):
        with self.lock:
            item = self.items.get(cid)
            if item is None:
                raise KeyError(cid)
            if fields.get("ttl") is not None:
                seconds = parse_ttl(fields["ttl"], CACHE_TTL_S)
                item["body"]["ttl"] = fields["ttl"]
                item["expires"] = time.time() + seconds
            if "displayName" in fields:
                item["body"]["displayName"] = fields["displayName"]
            if not (fields.get("ttl") is not None or "displayName" in fields):
                raise ValueError("ttl: the new time to live, as seconds or a \"300s\" string")
            return self._row(cid, item)


def split_multipart(body: bytes, content_type: str) -> list[tuple[dict, bytes]]:
    """The parts of a multipart/related upload body as (headers, bytes); ValueError when it does not parse."""
    marker = "boundary="
    at = content_type.find(marker)
    if at < 0:
        raise ValueError("a multipart upload needs a boundary in its Content-Type")
    boundary = content_type[at + len(marker):].strip().strip('"').encode()
    out = []
    for piece in body.split(b"--" + boundary)[1:]:
        if piece.startswith(b"--"):
            break
        head, _, data = piece.partition(b"\r\n\r\n")
        headers = {}
        for line in head.lstrip(b"\r\n").split(b"\r\n"):
            k, sep, v = line.decode("latin-1").partition(":")
            if sep:
                headers[k.strip().lower()] = v.strip()
        out.append((headers, data[:-2] if data.endswith(b"\r\n") else data))
    if not out:
        raise ValueError("the multipart upload body has no parts")
    return out
