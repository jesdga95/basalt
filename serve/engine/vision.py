"""The image and video encoder process, and the GPU helpers the engine and encoder environments are built from."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
import queue
from pathlib import Path

from serve.engine import lifeline, vision_debug as debug
from serve.engine.image_source import VIDEO, ImageSources, load_image
from serve.engine.media_file import (DataUriHashCache, Media, MediaFile, MediaManifest, ReadMedia, VideoRows,
                                     _unlink_quietly, enc_path as _enc_path, image_keys, note_image_keys, read_cached_raw,
                                     trim_raw_keys, video_rows)
from serve.engine.vision_env import (GPU_MODES, VISION_MODES, VISION_USAGE, check_gpu, child_env, engine_args,
                                     gpu_card_name, gpu_list, gpu_text, gpus_in_play, vision_card, vision_env,
                                     vision_item, vision_mode)
from serve.util.console import tagged

# Reads of the encoder's pipe have a timeout: a read that never returns would hold the request turn for good.
# Generous: a cold model load or a slow encode is not a hang. A silent encoder is killed and the next request
# starts a fresh one.
VISION_READY_S = 300.0
VISION_ENCODE_S = 300.0
VISION_CACHE_BYTES = 1 << 30                    # room for about 64 images
IMAGE_MAX_PIXELS = 64 << 20                     # matches the decoder's kMaxImagePixels
EXIF_ORIENTATION = (b"\xff\xe1\0\x22Exif\0\0MM\0\x2a\0\0\0\x08"      # a JPEG segment: EXIF data with one tag
                    b"\0\x01\x01\x12\0\x03\0\0\0\x01\0%c\0\0\0\0\0\0")
IMAGE_REQUEST_BYTES = 1 << 30                   # one request's images, as the encoder will get them
IMAGE_WAITING_BYTES = 2 << 30                   # all requests' read images waiting for their turn to encode
VIDEO_REQUEST_BYTES = 1 << 30                   # one request's videos, as read
VIDEO_MAX_TOKENS = 8192                         # one video's merged tokens over all its groups (--video-max-tokens)
# what Pillow decodes for a client: formats whose header gives the size that decoding will produce, and whose cost is
# in proportion. Out: EPS (runs Ghostscript), ICO (the size checked is not the size decoded), JPEG 2000 (seconds of
# work that stall the server).
PILLOW_FORMATS = ("JPEG", "PNG", "BMP", "GIF", "WEBP", "TIFF", "AVIF", "HEIF", "TGA", "PPM", "QOI")
_decodes = threading.Semaphore(4)               # reads run outside the request turn: this bounds Pillow's memory
# A probe can hang past its timeout on a loaded machine without the engine ever having answered: it is retried
# before its failure is taken at face value, which would refuse a model or keep a flag the model lacks.
PROBE_TIMEOUT_S = 60.0
PROBE_ATTEMPTS = 3
PROBE_RETRY_DELAY_S = 2.0


def _run_probe(cmd: list[str]) -> subprocess.CompletedProcess:
    """`subprocess.run` of one engine probe, retrying a transient spawn failure or timeout (`run` kills and waits
    for the child itself); raises the last error once the attempts are used."""
    last: Exception | None = None
    for attempt in range(PROBE_ATTEMPTS):
        try:
            return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                                  timeout=PROBE_TIMEOUT_S)
        except (FileNotFoundError, NotADirectoryError, PermissionError, IsADirectoryError):
            # Waiting on each flag cannot fix a bad engine path or missing execute permission.
            raise
        except (OSError, subprocess.SubprocessError) as e:
            last = e
            if attempt + 1 < PROBE_ATTEMPTS:
                time.sleep(PROBE_RETRY_DELAY_S * (attempt + 1))
    assert last is not None
    raise last


def model_plan(engine_bin: str, path: str, value, words: list[str], mode=None, share=None) -> dict:
    """The engine's choice for the gpu, gpu-mode and gpu-share settings (`basalt --gpu-plan`) for a model with its flags: the
    cards, main first, as "devices" (their CUDA_VISIBLE_DEVICES spelling) and "cards", the "mode" and the "shares", plus the
    lines to print once. The engine parses the flags by the model's own rules first and loads nothing. ValueError with the
    engine's reason."""
    text, mode_text, share_text = gpu_text(value), gpu_text(mode), gpu_text(share)
    cmd = [engine_bin, "--model", path, *words, "--gpu-plan"] + (["--gpu", text] if text else []) + \
        (["--gpu-mode", mode_text] if mode_text else []) + (["--gpu-share", share_text] if share_text else [])
    try:
        run = _run_probe(cmd)
    except (OSError, subprocess.SubprocessError):
        raise ValueError(f"{engine_bin} could not check this model's flags") from None
    errors = [ln.split("error: ", 1)[1].strip() for ln in run.stderr.splitlines() if "error: " in ln]
    try:
        plan = json.loads(run.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        plan = {}
    if plan.get("error"):
        raise ValueError(plan["error"])
    if run.returncode != 0 or not plan:
        raise ValueError("; ".join(errors) or f"{engine_bin} could not check this model's flags (exit code {run.returncode})")
    return plan


def flag_refused(engine_bin: str, path: str, group: list[str]) -> bool:
    """Whether the model refuses the flag. Trailing help exits after parsing the group, before GPU planning."""
    # Keep dry-run mode even if an incomplete group consumes the help argument as its value.
    try:
        run = _run_probe([engine_bin, "--model", path, "--gpu-plan", *group, "--help"])
    except (OSError, subprocess.SubprocessError):
        return False
    return f"unknown argument: {group[0]}" in run.stderr


def _labeled_dir() -> Path | None:
    """A temp directory a Low-integrity process may write, or None if the call is refused: a process started from
    an image labeled Low runs at Low and cannot write the Medium dir this server creates (No-Write-Up), failing
    every embedding write. The DACL is tempfile's own private one (owner, SYSTEM, administrators), inherited here."""
    try:
        import ctypes
        from ctypes import wintypes

        class SecurityAttributes(ctypes.Structure):
            _fields_ = [("nLength", wintypes.DWORD), ("lpSecurityDescriptor", ctypes.c_void_p),
                        ("bInheritHandle", wintypes.BOOL)]

        advapi32, kernel32 = ctypes.windll.advapi32, ctypes.windll.kernel32
        advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW.argtypes = \
            [wintypes.LPCWSTR, wintypes.DWORD, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(wintypes.DWORD)]
        kernel32.CreateDirectoryW.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(SecurityAttributes)]
        psd = ctypes.c_void_p()
        sddl = "D:P(A;OICI;FA;;;OW)(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)S:(ML;OICI;NW;;;LW)"
        if not advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl, 1, ctypes.byref(psd), None):
            return None
        try:
            for _ in range(10):
                directory = Path(tempfile.gettempdir()) / f"basalt-vision-{uuid.uuid4().hex[:8]}"
                if kernel32.CreateDirectoryW(str(directory),
                                             ctypes.byref(SecurityAttributes(ctypes.sizeof(SecurityAttributes), psd,
                                                                            False))):
                    return directory
        finally:
            kernel32.LocalFree(psd)
    except Exception:
        pass
    return None


def _runs_low(exe) -> bool:
    """Whether the process started from `exe` runs at Low integrity: the only case where the scratch dir this Medium
    server creates is closed to the encoder by No-Write-Up. An unsigned image labeled Low runs at Low; a signed image's
    label is ignored, but the encoder we ship is unsigned. Absent or unreadable: False, the safe side that keeps the
    ordinary private dir rather than opening a Low write to every Low process on the machine."""
    if not exe:
        return False
    try:
        import ctypes
        import re
        from ctypes import wintypes

        advapi32, kernel32 = ctypes.windll.advapi32, ctypes.windll.kernel32
        advapi32.GetNamedSecurityInfoW.restype = wintypes.DWORD
        advapi32.GetNamedSecurityInfoW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                                                   ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                                   ctypes.POINTER(ctypes.c_void_p)]
        advapi32.ConvertSecurityDescriptorToStringSecurityDescriptorW.restype = wintypes.BOOL
        advapi32.ConvertSecurityDescriptorToStringSecurityDescriptorW.argtypes = \
            [ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(ctypes.c_void_p),
             ctypes.POINTER(wintypes.DWORD)]
        psd = ctypes.c_void_p()
        if advapi32.GetNamedSecurityInfoW(str(exe), 1, 0x00000010, None, None, None, None, ctypes.byref(psd)) != 0:
            return False
        try:
            text, size = ctypes.c_void_p(), wintypes.DWORD()
            if not advapi32.ConvertSecurityDescriptorToStringSecurityDescriptorW(psd, 1, 0x00000010,
                                                                                 ctypes.byref(text), ctypes.byref(size)):
                return False
            try:
                # a Low mandatory label ACE; S-1-16-4096 in case the well-known-SID name is not resolved
                return bool(re.search(r"\(ML;[^)]*;;;(?:LW|S-1-16-4096)\)", ctypes.wstring_at(text.value)))
            finally:
                kernel32.LocalFree(text)
        finally:
            kernel32.LocalFree(psd)
    except Exception:
        return False


def _vision_dir(exe=None) -> Path:
    """The encoder's scratch directory: images in, embeddings out, shared with the encoder process by path. Labeled Low
    only when `exe`, the process that writes it, is a Low image; an ordinary Medium encoder gets tempfile's own private
    dir, so the Low write is not opened to every Low process on the machine."""
    if os.name == "nt" and _runs_low(exe):
        directory = _labeled_dir()
        if directory is not None:
            return directory
    return Path(tempfile.mkdtemp(prefix="basalt-vision-"))


def _locked(path: Path, mode="ab"):
    """The file, open, and locked until it is closed or this process ends. OSError while another process holds it."""
    f = open(path, mode)
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        raise
    return f


def _remove_leftovers() -> None:
    """Remove the scratch directories of servers that could not do it themselves: a closed window, a kill, a power cut."""
    for lock in Path(tempfile.gettempdir()).glob("basalt-vision-*.lock"):
        directory = lock.with_suffix("")
        try:
            with _locked(lock, "r+b"):
                shutil.rmtree(directory, ignore_errors=True)
            if not directory.exists():                  # else a file in it is still open: the next start tries again
                lock.unlink()
        except OSError:                                 # its server runs, or it is another user's
            pass


def _normalized_key(raw_keys, raw, remembered=None):
    """Touch the shared entry under the vision lock. The waiting request can outlive that entry."""
    key = raw_keys.pop(raw, None)
    if key is None:
        return remembered
    raw_keys[raw] = key
    return key


class Vision:
    """The resident `basalt-vision` encoder: `ENC <image> <out>` and `ENCV <video> <out>` lines in, embeddings out,
    cached by content hash."""

    mode = "cpu"
    _held = None                                        # the lock beside the scratch directory, open

    def __init__(self, cfg: dict, log=None, env: dict | None = None, start: bool = True, owns_log: bool = False):
        """`start` false: down until the service restarts it, as an unloaded encoder is."""
        args = [cfg["vision_bin"], "--model", cfg["model"]] + (["--gpu"] if cfg.get("gpu") else [])
        self.mode = "gpu" if cfg.get("gpu") else "cpu"
        self._owns_log = owns_log
        if isinstance(log, (str, os.PathLike)):
            log = open(log, "a", encoding="utf-8")
            self._owns_log = True
        self._log = log
        self._init_workdir(cfg["vision_bin"])
        self.spawn = (args, log, env)                   # to start again
        self.stopped = False
        self.ready_s = 0.0                              # last start's time to READY
        self.proc = None
        self.lock = threading.Lock()
        self.cache: dict[str, tuple[Path, int, int, str]] = {}  # LRU cache: file, image tokens, bytes, publish digest
        self.cache_bytes = 0
        self.media_cache = bool(cfg.get("media_cache", False))
        self._verified_blobs: dict[str, bytes] = {}
        self._media_handles: dict[str, str] = {}
        self.pinned: dict[str, int] = {}                # image -> requests using it
        self.videos: dict[str, VideoRows] = {}          # a cached video's groups, beside its cache entry
        self.raw_keys: dict[str, str] = {}              # raw image sha256 -> normalized cache key
        self._hash_local = threading.local()
        self._uri_cache = DataUriHashCache()
        self.seen = ReadMedia()
        if start:
            try:
                self._start()
            except BaseException:
                self.close()
                raise
        else:
            self.stopped = True

    def _init_workdir(self, exe) -> None:
        self._workdir_lock = threading.Lock()
        self._workdir_exe = exe
        self._workdir_closed = False
        _remove_leftovers()
        self._new_workdir()

    def _new_workdir(self) -> None:
        directory = _vision_dir(self._workdir_exe)      # keep the encoder's Windows integrity label
        self._let_go()
        self.dir, lock = directory, Path(f"{directory}.lock")
        try:
            self._held = _locked(lock)
        except OSError:                                 # without locks there, a killed server's directory stays
            _unlink_quietly(lock)

    def _let_go(self) -> None:
        held, self._held = self._held, None
        if held is not None:
            held.close()
            if not self.dir.exists():                   # else a file in it is still open: a later start removes both
                _unlink_quietly(Path(held.name))

    def _ensure_workdir(self) -> Path:
        with self._workdir_lock:
            if self._workdir_closed:
                raise ValueError("the vision encoder has shut down")
            if not self.dir.is_dir():
                self._new_workdir()
            return self.dir

    def _close_workdir(self) -> None:
        with self._workdir_lock:
            self._workdir_closed = True
        getattr(self, "_verified_blobs", {}).clear()
        shutil.rmtree(self.dir, ignore_errors=True)
        self._let_go()

    def _cleanup_proc(self, proc=None) -> None:
        """Kill, reap, and close the pipes of a sidecar child process."""
        proc = self.proc if proc is None else proc
        if proc is None:
            return
        poll = getattr(proc, "poll", None)
        kill = getattr(proc, "kill", None)
        try:
            if callable(kill) and (not callable(poll) or poll() is None):
                kill()
        except OSError:
            pass
        wait = getattr(proc, "wait", None)
        if callable(wait):
            try:
                wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                pass
        for stream in (getattr(proc, "stdin", None), getattr(proc, "stdout", None), getattr(proc, "stderr", None)):
            if stream is not None and hasattr(stream, "close"):
                try:
                    stream.close()
                except (OSError, ValueError):
                    pass
        if self.proc is proc:
            self.proc = None

    def _start(self):
        from serve.engine.process import frame_pipes  # keep the server dependencies out of config parsing

        args, log, env = self.spawn
        t0 = time.time()
        proc = lifeline.popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log or subprocess.DEVNULL,
                              text=True, encoding="utf-8", bufsize=1, env=env)
        self.proc = proc
        try:
            frame_pipes(proc, False)
            line = self._readline(VISION_READY_S, "the vision encoder did not start")
            if line.startswith("VIDEO "):                # whether it reads video, before READY
                self.video = line[6:].strip()
                line = self._readline(VISION_READY_S, "the vision encoder did not start")
            if not line.startswith("READY"):
                raise RuntimeError("the vision encoder did not start: " + line.strip())
        except BaseException:
            self.stopped = True
            self._cleanup_proc(proc)
            raise
        self.ready_s = time.time() - t0
        self.stopped = False

    def _readline(self, timeout: float, what: str) -> str:
        """One line from the encoder, waiting at most `timeout` s. On a timeout the encoder is killed, so the next
        request starts a fresh one, and the read raises RuntimeError instead of holding the request turn."""
        proc = self.proc
        got: queue.Queue = queue.Queue()

        def read():
            try:
                got.put(proc.stdout.readline())
            except (OSError, ValueError):               # killed under the read
                got.put("")

        threading.Thread(target=read, daemon=True).start()
        try:
            return got.get(timeout=timeout)
        except queue.Empty:
            try:
                proc.kill()
            except OSError:
                pass
            raise RuntimeError(f"{what}: it said nothing for {timeout:.0f} s") from None

    video = None                                        # "on <release> ..." or "off <reason>", from the encoder

    def alive(self) -> bool:
        return not self.stopped and self.proc is not None and self.proc.poll() is None

    def video_state(self):
        """Whether the encoder reads video ("on ..." / "off <reason>"); None before it has said."""
        return self.video

    def read_video(self, source, allowed: ImageSources | None = None) -> bytes:
        """A video's bytes, read under the request's policy (VIDEO_MAX_BYTES at most). Decoding is the encoder's."""
        return load_image(source, allowed, VIDEO)

    def unload(self):
        """Stop the encoder; encoded images stay cached on disk."""
        self._quit()
        self.stopped = True

    def restart(self):
        """Start the encoder again, keeping the cache."""
        self._cleanup_proc()
        self._start()

    def read(self, sources: list, allowed: ImageSources | None = None) -> list[bytes]:
        """The request's images, read under its policy and normalized, each source once. Called outside the request
        turn, so a slow source holds up only its own request."""
        seen: dict[str, bytes] = {}
        out, total = [], 0
        lock, raw_keys, cache = getattr(self, "lock", None), getattr(self, "raw_keys", None), getattr(self, "cache", None)
        report = debug.current.get()
        for source in sources:
            if not isinstance(source, str) or source not in seen:
                raw, rkey = read_cached_raw(self, source, allowed, load_image)
                hit = False
                if lock is not None and raw_keys is not None and cache is not None:
                    with lock:
                        nkey = _normalized_key(raw_keys, rkey)
                        hit = nkey is not None and (nkey in cache or self._named(nkey) is not None)
                data = raw if hit else self.normalize(raw)
                if not hit and data is not raw and rkey is not None and lock is not None and raw_keys is not None:
                    nkey = hashlib.sha256(data).hexdigest()[:32]
                    with lock:
                        raw_keys[rkey] = nkey
                        raw_keys[rkey] = raw_keys.pop(rkey)
                        trim_raw_keys(raw_keys)
                if data is raw and rkey is not None:
                    note_image_keys(self, data, rkey, nkey if hit else None)
                total += len(data)
                if total > IMAGE_REQUEST_BYTES:
                    raise ValueError(f"the request's images are larger than {IMAGE_REQUEST_BYTES >> 20} MiB")
                seen[source] = data
            out.append(seen[source])
            if report is not None:
                report.data.append(seen[source])
        return out

    @staticmethod
    def _orientation(data: bytes) -> int:
        """How a JPEG is stored turned (phones do this for portrait photos): its EXIF Orientation, 2 to 8, or the one in its
        XMP data. 1 without Pillow, or when there is none that can be read."""
        try:
            import io
            from PIL import Image
            with Image.open(io.BytesIO(data), formats=["JPEG"]) as im:
                turn = im.getexif().get(0x0112, 1)
                return next((n for n in range(2, 9) if n == turn), 1)
        except Exception:  # noqa: BLE001 - any failure leaves the image as it was sent
            return 1

    @staticmethod
    def normalize(data: bytes) -> bytes:
        """Formats the decoder reads pass through; others are converted to PNG. A JPEG stored turned gets its EXIF
        Orientation as its first segment, where the decoder looks for it (needs Pillow). An image past IMAGE_MAX_PIXELS
        is refused before its pixels are loaded; the decoder enforces the same budget for the formats it reads itself."""
        if data[:3] == b"\xff\xd8\xff":
            turn = Vision._orientation(data)
            tag = EXIF_ORIENTATION % turn if turn != 1 else b""
            return data if data.startswith(tag, 2) else data[:2] + tag + data[2:]
        if data[:8] == b"\x89PNG\r\n\x1a\n" or data[:2] == b"BM" or data[:6] in (b"GIF87a", b"GIF89a"):
            return data
        with _decodes:
            return Vision._converted(data)

    @staticmethod
    def _converted(data: bytes) -> bytes:
        """The image through Pillow, as a PNG."""
        try:
            import io
            from PIL import Image, UnidentifiedImageError
        except ImportError:
            raise ValueError("this image format needs Pillow (`uv sync` in the Basalt folder); JPEG, PNG, BMP and "
                             "GIF work without it") from None
        try:
            Image.init()                                 # plugin sets differ between builds
            im = Image.open(io.BytesIO(data), formats=[f for f in PILLOW_FORMATS if f in Image.OPEN])
            width, height = im.size
            if width * height > IMAGE_MAX_PIXELS:
                raise ValueError(f"the image is {width}x{height} pixels; the limit is "
                                 f"{IMAGE_MAX_PIXELS >> 20} megapixels")
            im.load()
            from PIL import ImageOps
            im = ImageOps.exif_transpose(im)             # the camera's orientation tag, applied
        except ValueError:
            raise                                        # the pixel budget's own message
        except Image.DecompressionBombError:
            raise ValueError(f"the image is larger than {IMAGE_MAX_PIXELS >> 20} megapixels") from None
        except UnidentifiedImageError:
            raise ValueError("the image could not be read: not a format this server decodes") from None
        except Exception as e:
            raise ValueError(f"the image could not be read ({e})") from None
        if im.mode in ("RGBA", "LA", "P") and "transparency" in im.info or im.mode in ("RGBA", "LA"):
            im = im.convert("RGBA")
            bg = Image.new("RGB", im.size, (255, 255, 255))   # transparency becomes white
            bg.paste(im, mask=im.split()[-1])
            im = bg
        elif im.mode != "RGB":
            im = im.convert("RGB")
        out = io.BytesIO()
        im.save(out, format="PNG", compress_level=1)
        return out.getvalue()

    def encode(self, images: list[bytes]) -> tuple[Path, list[int]]:
        """Encode a request's images (from read) into one embeddings file; return it and each image's token count."""
        return self.encode_media([("image", data, None) for data in images])

    def encode_media(self, jobs: list) -> tuple[Path, list]:
        """Encode a request's images and videos, (kind, bytes, video options) in prompt order, into one embeddings
        file; return it and per item an image's token count or a video's VideoRows."""
        pins = []
        try:
            media = self._gather(jobs, pins)
            return self._combine(jobs, media), [m.rows for m in media]
        finally:
            self._unpin(pins)

    def _gather(self, jobs: list, pins: list[str], need: set | None = None) -> list[Media]:
        """The request's pictures and videos; without bytes those the engine has read before, unless `need` has their
        place."""
        places = [i for i, (kind, _, _) in enumerate(jobs) if kind == "image"]
        images = dict(zip(places, self._encode_pinned([jobs[i][1] for i in places], pins,
                                                      {k for k, i in enumerate(places) if need and i in need})))
        return [images[i] if kind == "image" else self._encode_video(data, opts or {}, pins, bool(need) and i in need)
                for i, (kind, data, opts) in enumerate(jobs)]

    def _unpin(self, pins: list[str]) -> None:
        with self.lock:
            for k in pins:
                self.pinned[k] -= 1
                if not self.pinned[k]:
                    del self.pinned[k]
            self._evict()

    def _named(self, key: str, needed: bool = False) -> Media | None:
        """A picture or video whose name can stand for it in the request; None when its bytes have to go with it."""
        seen = getattr(self, "seen", None)
        if needed or seen is None:
            return None
        if getattr(self, "media_cache", False) and not (key.startswith("v-") and self._video_references()):
            return None
        return seen.get(key)

    def _carried(self, key: str, blob: bytes) -> Media:
        """A cached picture or video with its bytes. Encoded again it keeps the name the engine has read it under."""
        _, tokens, _, digest = self.cache[key]
        known = self.seen.get(key)
        return Media(key, known.name if known else digest, self.videos.get(key, tokens), blob,
                     getattr(self, "_fits", {}).get(key), digest)

    def _video_references(self) -> bool:
        return getattr(getattr(self, "engine", None), "info", {}).get("media_references") == 1

    def _combine(self, jobs: list, media: list[Media]):
        if not getattr(self, "media_cache", False):
            return MediaFile(self, jobs, media)
        if self._video_references() and any(kind == "video" for kind, _, _ in jobs):
            with self.lock:
                handles = dict(self._media_handles)
            return MediaFile(self, jobs, media, handles=handles)
        blobs = [m.blob for m in media]
        handles = []
        if getattr(self, "in_engine", False):
            with self.lock:
                by_blob = {id(blob): self._media_handles.get(k) for k, blob in self._verified_blobs.items()}
                handles = [by_blob.get(id(blob)) for blob in blobs]
        combined = self._ensure_workdir() / f"req-{uuid.uuid4().hex[:12]}.sve"
        try:
            with open(combined, "wb") as f:
                if handles and all(handles):
                    f.write(("SVM1\n" + "\n".join(handles) + "\n").encode("ascii"))
                else:
                    for blob in blobs:
                        f.write(blob)
        except BaseException:
            _unlink_quietly(combined)
            raise
        if handles and all(handles):
            def invalidate():
                # Other in-flight requests may still own manifests; each can retry independently.
                with self.lock:
                    stale = set(handles)
                    for key, handle in list(self._media_handles.items()):
                        if handle in stale:
                            del self._media_handles[key]
            return MediaManifest(combined, blobs, invalidate)
        return combined

    def _encode_video(self, data: bytes, opts: dict, pins: list[str], needed: bool = False) -> Media:
        """One video through ENCV, cached by its bytes and the sampling asked for."""
        words = " ".join(f"{k}={opts[k]!r}" if isinstance(opts[k], float) else f"{k}={opts[k]}" for k in sorted(opts))
        # Hash separately to avoid copying the entire clip on each follow-up turn.
        digest = hashlib.sha256(data)
        digest.update(b"\0" + words.encode())
        key = "v-" + digest.hexdigest()[:32]
        with self.lock:
            if (named := self._named(key, needed)) is not None:
                return named
            self._pin(key, pins)
            self._encoded_by_now({key})
            blob = self._read_verified(key)
            if blob is not None and key in self.videos:
                return self._carried(key, blob)
            tag = uuid.uuid4().hex[:8]                                 # per attempt, as for an image
            directory = self._ensure_workdir()
            vid, part, out = directory / f"{key}-{tag}.vid", directory / f"{key}-{tag}.part", directory / f"{key}.sve"
            try:
                vid.write_bytes(data)
                with self._encoding({key}):
                    line = self._encv(vid, part, words)
                if not line.startswith("OK"):
                    raise ValueError("the video could not be read: " + (line[4:] if line.startswith("ERR") else
                                                                         "the vision encoder stopped"))
                rows = video_rows(line)
                os.replace(part, out)                                  # publish only a complete encode
            finally:
                _unlink_quietly(vid)
                _unlink_quietly(part)                                  # a failed resume may have written earlier groups
            self.videos[key] = rows
            blob, _ = self._remember(key, out, rows.groups * rows.rows)
            return self._carried(key, blob)

    def _refusal(self):
        """What the request under way is asked with during its encode (image_memo), or None."""
        return getattr(getattr(self, "_hash_local", None), "refusal", None)

    def _encoding(self, keys: set[str]):
        """Around the encode of `keys` (lock held): the sidecar encodes one request at a time."""
        return contextlib.nullcontext()

    def _encoded_by_now(self, keys: set[str]) -> None:
        """Wait until no other request encodes any of `keys` (lock held)."""

    def _encv(self, video: Path, out: Path, words: str) -> str:
        """One ENCV round trip with the sidecar: its `OK <groups> ...` or `ERR ...` line."""
        if self.proc is None:
            self.stopped = True
            return ""
        try:
            self.proc.stdin.write(f"ENCV {_enc_path(video)} {_enc_path(out)} {words}".rstrip() + "\n")
            self.proc.stdin.flush()
        except (OSError, ValueError):                   # pipe broken: the sidecar stopped
            self.stopped = True
            self._cleanup_proc()
            return ""
        try:
            line = self._readline(VISION_ENCODE_S, "the video could not be read").strip()
        except RuntimeError as e:
            self.stopped = True
            self._cleanup_proc()
            raise ValueError(str(e)) from None
        if not line:
            self.stopped = True
            self._cleanup_proc()
        return line

    def _pin(self, key: str, pins: list[str]) -> None:
        self.pinned[key] = self.pinned.get(key, 0) + 1
        pins.append(key)
        if key in self.cache:
            self.cache[key] = self.cache.pop(key)

    def _encode_pinned(self, images: list[bytes], pins: list[str], need: set = frozenset()) -> list[Media]:
        media: list[Media] = []
        refusal, rows = self._refusal(), {}
        try:
            for i, data in enumerate(images):
                if refusal and (error := refusal(rows, images)):
                    raise error
                media.append(self._encode_one(data, pins, i in need))
                rows[i] = media[i].rows
            return media
        except ValueError:
            debug.note(None)
            raise

    def _encode_one(self, data: bytes, pins: list[str], needed: bool = False) -> Media:
        rkey, remembered = image_keys(self, data)
        with self.lock:
            nkey = _normalized_key(getattr(self, "raw_keys", {}), rkey, remembered)
            if (named := self._named(nkey or rkey, needed)) is not None:
                return debug.hit(named)
            if nkey is not None:
                blob = self._read_verified(nkey)
                if blob is not None:
                    self._pin(nkey, pins)
                    return debug.hit(self._carried(nkey, blob))
        if nkey is not None:
            data = self.normalize(data)
            key = hashlib.sha256(data).hexdigest()[:32]
        else:
            key = rkey
        with self.lock:
            self._pin(key, pins)
            blob = self._read_verified(key)
            if blob is not None:
                return debug.hit(self._carried(key, blob))
            # the image and the encoder's answer are written under names of this attempt: the encoder holds the image
            # while it reads it, so a second attempt at the same image must not write under that open handle
            tag = uuid.uuid4().hex[:8]
            directory = self._ensure_workdir()
            img, part, out = directory / f"{key}-{tag}.img", directory / f"{key}-{tag}.part", directory / f"{key}.sve"
            img.write_bytes(data)
            try:
                line = self._enc(img, part)
            finally:                                                   # also when the pipe is gone
                _unlink_quietly(img)
            if not line.startswith("OK"):
                _unlink_quietly(part)
                raise ValueError("the image could not be read: " + (line[4:] if line.startswith("ERR") else
                                                                     "the vision encoder stopped"))
            os.replace(part, out)                                      # published whole: a reader never sees half of it
            info = debug.encoded(line)
            blob, _ = self._remember(key, out, info.tokens, info.fit)
            debug.note(info)
            return self._carried(key, blob)

    def _enc(self, img: Path, out: Path) -> str:
        """One ENC round trip with the sidecar: its `OK <n> ...` or `ERR ...` line."""
        if self.proc is None:
            self.stopped = True
            return ""
        try:
            self.proc.stdin.write(f"ENC {_enc_path(img)} {_enc_path(out)}\n")
            self.proc.stdin.flush()
        except (OSError, ValueError):                   # pipe broken: the sidecar stopped
            self.stopped = True
            self._cleanup_proc()
            return ""
        try:
            line = self._readline(VISION_ENCODE_S, "the image could not be read").strip()
        except RuntimeError as e:                       # silent: the encoder was ended
            self.stopped = True                         # alive() is False, so the next request starts it again
            self._cleanup_proc()
            raise ValueError(str(e)) from None
        if not line:
            self.stopped = True
            self._cleanup_proc()
        return line

    def _remember(self, key: str, out: Path, n: int, fit: tuple[int, int] | None = None) -> tuple[bytes, int]:
        """Publish an encoder's answer: read and digest its bytes ONCE, and hand them back, so the request that
        published them sends the very bytes it verified rather than trusting a later read of a Low-writable file."""
        blob = out.read_bytes()
        self.cache[key] = (out, n, len(blob), hashlib.sha256(blob).hexdigest())
        if fit is not None:
            self.__dict__.setdefault("_fits", {})[key] = fit
        self.cache_bytes += len(blob)
        if getattr(self, "media_cache", False):
            self._verified_blobs[key] = blob
        self._evict()
        return blob, n

    def _read_verified(self, key: str) -> bytes | None:
        """A cache hit as the verified bytes the request will send, or None to fall through to a re-encode.
        The diagnostic memory cache retains the immutable publish bytes under the same eviction budget. Disk changes
        cannot alter those bytes. Otherwise the file is
        read ONCE and its digest checked against the one taken at publish, and it is THIS read's bytes the caller writes
        into its combined file, so a same-user Low process that swaps the cached .sve after this point cannot change what
        the model receives for this request. Residuals provenance cannot close while the scratch dir is Low-writable (the
        shipped encoder is unsigned, so the dir must be Low): a process that races the server's FIRST read of the answer
        at publish blesses its own digest, and the transient req-*.sve the engine reads back is written into the same
        Low dir. Both share the root cause of needing the Low dir at all, and are not closed by this check."""
        entry = self.cache.get(key)
        if entry is None:
            return None
        if getattr(self, "media_cache", False):
            blob = self._verified_blobs.get(key)
            if blob is not None:
                return blob
        try:
            blob = entry[0].read_bytes()
        except OSError:
            self._forget(key)
            return None
        if hashlib.sha256(blob).hexdigest() != entry[3]:
            self._forget(key)
            return None
        return blob

    def _forget(self, key: str) -> None:
        """Drop a cache entry and its file on eviction or failed verification. The caller's pin is left in place, so the image is
        re-encoded rather than left missing under a request that is already using it."""
        getattr(self, "_media_handles", {}).pop(key, None)
        getattr(self, "_verified_blobs", {}).pop(key, None)
        getattr(self, "_fits", {}).pop(key, None)
        entry = self.cache.pop(key, None)
        if entry is not None:
            _unlink_quietly(entry[0])
            self.cache_bytes -= entry[2]
            self.videos.pop(key, None)

    def _evict(self) -> None:
        for k in [k for k in self.cache if k not in self.pinned]:
            if self.cache_bytes <= getattr(self, "cache_limit", VISION_CACHE_BYTES):
                break
            self._forget(k)

    def _quit(self):
        with self.lock:                                   # the encodes write under it: QUIT must not split one
            proc = self.proc
            if proc is None:
                return
            try:
                if proc.poll() is None:
                    proc.stdin.write("QUIT\n")
                    proc.stdin.flush()
                    proc.stdin.close()
                    proc.wait(timeout=10)
            except Exception:
                pass
            self._cleanup_proc(proc)

    def close(self):
        """Shutdown: the encoder quits, and its work folder goes with the embeddings cached in it."""
        self._quit()
        if getattr(self, "_owns_log", False) and getattr(self, "_log", None) is not None:
            try:
                self._log.close()
            except OSError:
                pass
            self._log = None
        self._close_workdir()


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

    def _encode_pinned(self, images: list[bytes], pins: list[str], need: set = frozenset()) -> list[Media]:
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
            if not todo:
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
                if error is not None:                     # what was encoded stays in the cache
                    raise error
            finally:
                for img, part in jobs:
                    _unlink_quietly(img)
                    _unlink_quietly(part)
                debug.record_batch(keys, named, results, parsed)
            return answer()
