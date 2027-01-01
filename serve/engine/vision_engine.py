"""Engine-hosted vision encoder (`--vision dynamic`): `ENC` lines over the engine's own pipe."""
from __future__ import annotations

import contextlib
import hashlib
import os
import threading
import uuid
from pathlib import Path

from serve.engine import vision_debug as debug
from serve.engine.media_file import DataUriHashCache, image_keys, trim_raw_keys
from serve.engine.vision import (
    Media,
    ReadMedia,
    VideoRows,
    Vision,
    _normalized_key,
    _note_stats,
    _unlink_quietly,
)


class EngineVision(Vision):
    """The encoder inside the engine process (`--vision dynamic`): `ENC` lines go over the engine's own pipe, the engine
    borrows expert-cache slots for the encode and gives them back. Same cache, same files as the sidecar's."""
    in_engine = True

    def __init__(self, cfg: dict):
        self.mode = "dynamic"
        self._init_workdir(cfg.get("engine_bin"))       # the engine process writes the .part: gate on its image label
        self.engine = None                              # set by attach() once the engine exists
        self.stopped = False
        self.ready_s = 0.0
        self.lock = threading.Lock()
        self.under_way: set[str] = set()                # keys the engine encodes for a request now
        self.encoded = threading.Condition(self.lock)
        self.cache: dict[str, tuple[Path, int, int, str]] = {}
        self.cache_bytes = 0
        self.media_cache = bool(cfg.get("media_cache", False))
        self._verified_blobs: dict[str, bytes] = {}
        self._media_handles: dict[str, str] = {}
        self.pinned: dict[str, int] = {}
        self.videos: dict[str, VideoRows] = {}
        self.raw_keys: dict[str, str] = {}
        self._hash_local = threading.local()
        self._uri_cache = DataUriHashCache()
        self.seen = ReadMedia()

    def attach(self, engine) -> None:
        with self.lock:
            self._media_handles.clear()
            self.seen.clear()
            self.engine = engine

    def video_state(self):
        """Whether the engine's encoder reads video, from its start lines; None before the engine has run."""
        return getattr(self.engine, "video", None)

    @contextlib.contextmanager
    def _encoding(self, keys: set[str]):
        """The lock is given up meanwhile: another request's pictures reach the engine's line, and pass where they may."""
        self.under_way |= keys
        self.lock.release()
        try:
            yield
        finally:
            self.lock.acquire()
            self.under_way -= keys
            self.encoded.notify_all()

    def _encoded_by_now(self, keys: set[str]) -> None:
        self.encoded.wait_for(lambda: not self.under_way & keys)

    def _encv(self, video: Path, out: Path, words: str) -> str:
        """ENCV over the engine's own pipe: the engine borrows its slots once for the video's groups."""
        return self.engine.encode_video(video, out, words)

    def alive(self) -> bool:                            # the engine's life is the engine's business
        return True

    def unload(self):
        """The engine unloads itself; encoded images stay cached on disk."""

    def restart(self):
        pass

    def close(self):
        """Shutdown: the work folder goes with the embeddings cached in it."""
        self._close_workdir()

    def _encode_pinned(self, images: list[bytes], pins: list[str], need: set = frozenset(),
                       stats: dict | None = None) -> list[Media]:
        """Every image whose rows the request has to carry and that is not cached goes to the engine in one call, so it
        borrows its slots once for a few of them."""
        keys, datas = [], {}                              # each key is pinned where it is known; datas[k] hashes to k
        parsed = {}
        named = {}                                        # index -> an image sent by its name
        results = {}                                      # key -> an image with the verified bytes the model gets
        raw_keys = getattr(self, "raw_keys", {})
        read_keys = [image_keys(self, data) for data in images]
        need_norm = []
        with self.lock:
            for i, (data, (rkey, remembered)) in enumerate(zip(images, read_keys)):
                nkey = _normalized_key(raw_keys, rkey, remembered)
                if (known := self._named(nkey or rkey, i in need)) is not None:
                    keys.append(known.key)
                    named[i] = known
                    continue
                if nkey is None:
                    keys.append(rkey)
                    datas[rkey] = data
                    self._pin(rkey, pins)
                    continue
                # read() left these bytes as they came, so only the cached answer can stand for them: it is read
                # here, as on the sidecar path. Without it the image is normalized again, never encoded as it came.
                if nkey not in results:
                    blob = self._read_verified(nkey)
                    if blob is not None:
                        results[nkey] = self._carried(nkey, blob)
                if nkey in results:
                    keys.append(nkey)
                    self._pin(nkey, pins)
                else:
                    keys.append(None)
                    need_norm.append((i, data, rkey))
        normalized = [(i, rkey, self.normalize(data)) for i, data, rkey in need_norm]
        with self.lock:
            for i, rkey, data in normalized:
                key = hashlib.sha256(data).hexdigest()[:32]
                raw_keys[rkey] = key
                raw_keys[rkey] = raw_keys.pop(rkey)
                trim_raw_keys(raw_keys)
                keys[i] = key
                datas[key] = data
                self._pin(key, pins)

            def answer():
                return [named.get(i) or results[k] for i, k in enumerate(keys)]

            self._encoded_by_now(datas.keys() - results.keys())
            todo = []
            for k in dict.fromkeys(k for i, k in enumerate(keys) if i not in named):
                if k in results:
                    continue
                blob = self._read_verified(k)
                if blob is None:
                    todo.append(k)
                else:
                    results[k] = self._carried(k, blob)
            def tally() -> None:
                # Named and already-cached rows are resends; a key the batch encoded once is work, its repeats
                # are resends of that work.
                seen_encoded: set[str] = set()
                for i, k in enumerate(keys):
                    if i in named or k in cached_keys:
                        _note_stats(stats, True)
                    elif k in todo_set:
                        if k in seen_encoded:
                            _note_stats(stats, True)
                        else:
                            seen_encoded.add(k)
                            _note_stats(stats, False)

            cached_keys, todo_set = set(results), set(todo)
            if not todo:
                tally()
                debug.record_batch(keys, named, results, parsed)
                return answer()
            # per attempt, as on the sidecar path: the engine holds an image while it reads it
            tag = uuid.uuid4().hex[:8]
            directory = self._ensure_workdir()
            jobs = [(directory / f"{k}-{tag}.img", directory / f"{k}-{tag}.part") for k in todo]
            try:
                for (img, _), k in zip(jobs, todo):
                    img.write_bytes(datas[k])
                register = self.media_cache and getattr(self.engine, "info", {}).get("media_cache") == 1
                sizes = [debug.image_size(datas[k]) or (0, 0) for k in todo]
                more, error = {"register": True} if register else {}, None
                if refusal := self._refusal():
                    known = {i: m.rows for i, k in enumerate(keys) if (m := named.get(i) or results.get(k)) is not None}

                    def enough(lines: list[str]) -> bool:
                        nonlocal error
                        new = {k: int(line.split()[1]) for k, line in zip(todo, lines)}
                        error = refusal(known | {i: new[k] for i, k in enumerate(keys) if i not in known and k in new}, images)
                        return error is not None
                    more["enough"] = enough
                with self._encoding(set(todo)):
                    lines = self.engine.encode_images(jobs, pixels=[w * h for w, h in sizes], **more)
                for k, (_, part), line in zip(todo, jobs, lines):
                    info = debug.encoded(line)
                    out = directory / f"{k}.sve"
                    os.replace(part, out)                 # published whole: a reader never sees half of it
                    blob, _ = self._remember(k, out, info.tokens, info.fit)
                    results[k] = self._carried(k, blob)
                    parsed[k] = info
                    handle = next((w[6:] for w in line.split() if w.startswith("media=")), None)
                    if register and handle:
                        self._media_handles[k] = handle
                tally()
                if error is not None:                     # what was encoded stays in the cache
                    raise error
            finally:
                for img, part in jobs:
                    _unlink_quietly(img)
                    _unlink_quietly(part)
                debug.record_batch(keys, named, results, parsed)
            return answer()
