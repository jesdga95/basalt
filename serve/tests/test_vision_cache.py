"""The encoded-image cache on the sidecar and `--vision dynamic` paths."""
import builtins
import contextlib
import hashlib
import os
import shutil
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from serve.engine import media_file, vision
from serve.engine.media_file import MEDIA_HEAD, MEDIA_MAGIC, Media, ReadMedia, VideoRows
from serve.engine.vision import EngineVision, Vision
from serve.service_prompt import ServicePrompt

SVE = b"sve"
BUDGET = 64 * len(SVE)


def heads(file) -> list:
    """A request's file, per picture or video: (its identity, its bytes, or None and (parts, rows) of one sent by name)."""
    data, out, at = Path(file).read_bytes(), [], 0
    while at < len(data):
        magic, parts, rows, _, identity = MEDIA_HEAD.unpack_from(data, at)
        assert magic == MEDIA_MAGIC, data[at:]
        at += MEDIA_HEAD.size
        out.append((identity, None if rows else data[at:at + len(SVE)], (parts, rows) if rows else None))
        at += 0 if rows else len(SVE)
    return out


def carried(file) -> list:
    """The bytes a request's file holds per picture or video; None for one sent by name."""
    return [blob for _, blob, _ in heads(file)]


class Eng:
    def encode_images(self, jobs, **_):
        for img, out in jobs:
            out.write_bytes(self.rows(img.read_bytes()))
        return ["OK 7 2 2 5"] * len(jobs)

    def rows(self, image: bytes) -> bytes:
        return SVE


class RecordingEng(Eng):
    """The engine path's fake, keeping the names of the scratch files it is handed."""

    def __init__(self, seen: list):
        self.seen = seen

    def encode_images(self, jobs, **_):
        self.seen.extend(img.name for img, _ in jobs)
        return super().encode_images(jobs)


def sidecar():
    v = Vision.__new__(Vision)
    v._hash_local = threading.local()
    v._init_workdir("basalt-vision")
    v.lock, v.cache, v.cache_bytes, v.pinned, v.videos, v.seen = threading.Lock(), {}, 0, {}, {}, ReadMedia()

    def enc(img, out):
        out.write_bytes(SVE)
        return "OK 7 2 2 5"
    v._enc = enc
    return v


def dynamic():
    v = EngineVision({})
    v.attach(Eng())
    return v


def handed(v) -> list:
    """The bytes the encoder is handed from here on, one entry an image, in order."""
    seen = []
    encodes_as(v, lambda image: seen.append(image) or SVE)
    return seen


def encodes_as(v, rows) -> None:
    """From here on an image's bytes are encoded as `rows` of them."""
    if isinstance(v, EngineVision):
        v.engine = Eng()
        v.engine.rows = rows
    else:
        def enc(img, out):
            out.write_bytes(rows(img.read_bytes()))
            return "OK 7 2 2 5"
        v._enc = enc


def key(name):
    return hashlib.sha256(name.encode()).hexdigest()[:32]


def blobs(names):
    return [n.encode() for n in names]


PATHS = {"sidecar": sidecar, "dynamic": dynamic}


class BothPaths(unittest.TestCase):
    def setUp(self):
        p = mock.patch.object(vision, "VISION_CACHE_BYTES", BUDGET)
        p.start()
        self.addCleanup(p.stop)

    def each_path(self):
        for name, make in PATHS.items():
            with self.subTest(path=name):
                v = make()
                try:
                    yield v
                finally:
                    shutil.rmtree(v.dir, ignore_errors=True)


class VisionCache(BothPaths):
    def test_missing_workdir_is_replaced_before_the_next_encode(self):
        for name, make in PATHS.items():
            with self.subTest(path=name):
                v = make()
                self.addCleanup(lambda v=v: shutil.rmtree(v.dir, ignore_errors=True))
                missing = v.dir
                shutil.rmtree(missing)
                path, tokens = v.encode(blobs(["first image"]))
                self.assertEqual(tokens, [7])
                self.assertNotEqual(v.dir, missing)
                self.assertFalse(missing.exists())
                self.assertEqual(carried(path), [SVE])

    def test_closed_encoder_does_not_replace_its_workdir(self):
        v = dynamic()
        v.close()
        missing = v.dir
        with self.assertRaisesRegex(ValueError, "vision encoder has shut down"):
            v.encode(blobs(["late image"]))
        self.assertEqual(v.dir, missing)
        self.assertFalse(missing.exists())

    def readable(self, v, names):
        combined, counts = v.encode(blobs(names))
        return carried(combined) == [SVE] * len(names) and counts == [7] * len(names)

    def test_a_scratch_file_the_encoder_still_holds_does_not_fail_the_request(self):
        # Windows refuses the unlink while the encoder has the image open (WinError 32): the file is scratch, so the
        # request carries on instead of dying as a dropped connection
        real_unlink = Path.unlink

        def held(self, missing_ok=False):
            if self.suffix == ".img":
                raise PermissionError(13, "the file is in use", str(self))
            return real_unlink(self, missing_ok=missing_ok)

        for name, make in PATHS.items():
            with self.subTest(path=name):
                v = make()
                try:
                    with mock.patch.object(Path, "unlink", held):
                        self.assertTrue(self.readable(v, ["a"]))
                finally:
                    shutil.rmtree(v.dir, ignore_errors=True)

    def test_each_attempt_writes_scratch_files_of_its_own(self):
        for name, make in PATHS.items():
            with self.subTest(path=name):
                v = make()
                seen = []
                if isinstance(v, EngineVision):
                    v.engine = RecordingEng(seen)
                else:
                    def enc(img, out, seen=seen):
                        seen.append(img.name)
                        out.write_bytes(SVE)
                        return "OK 7 2 2 5"
                    v._enc = enc
                try:
                    self.assertTrue(self.readable(v, ["a"]))
                    v.cache.clear()
                    v.cache_bytes = 0                    # the same image encoded again: a second attempt
                    self.assertTrue(self.readable(v, ["a"]))
                    self.assertEqual(len(set(seen)), 2, seen)
                finally:
                    shutil.rmtree(v.dir, ignore_errors=True)

    def test_a_video_scratch_file_the_encoder_still_holds_does_not_fail_the_request(self):
        # the same on the video path, which also encodes into a name of its own and publishes the result whole
        seen = []

        def encv(video, out, words):
            seen.append((video.name, out.name))
            out.write_bytes(SVE)
            return "OK 3 3 2 12 0.3,1.5,2.4"

        real_unlink = Path.unlink

        def held(self, missing_ok=False):
            if self.suffix == ".vid":
                raise PermissionError(13, "the file is in use", str(self))
            return real_unlink(self, missing_ok=missing_ok)

        for name, make in PATHS.items():
            with self.subTest(path=name):
                v = make()
                v._encv = encv
                try:
                    with mock.patch.object(Path, "unlink", held):
                        combined, rows = v.encode_media([("video", b"clip", {})])
                    self.assertEqual(carried(combined), [SVE])
                    self.assertTrue(seen[-1][0].endswith(".vid") and seen[-1][1].endswith(".part"), seen)
                    self.assertFalse(list(v.dir.glob("*.part")))
                finally:
                    shutil.rmtree(v.dir, ignore_errors=True)

    def test_video_reuse_obeys_encoder_budget(self):
        for v in self.each_path():
            def encode(video, out, words):
                out.write_bytes(SVE)
                return "OK 3 3 2 12 0.3,1.5,2.4"
            v._encv = mock.Mock(side_effect=encode)
            v.cache_limit = len(SVE)
            for budget, calls in ((len(SVE), 1), (0, 1), (0, 2)):
                v.cache_limit = budget
                path, _ = v.encode_media([("video", b"clip", {})])
                self.assertEqual(carried(path), [SVE])
                self.assertEqual(v._encv.call_count, calls)
                self.assertLessEqual(v.cache_bytes, budget)

    def test_a_request_with_more_images_than_fit(self):
        for v in self.each_path():
            images = [f"a{i}" for i in range(80)]
            for _ in range(3):
                self.assertTrue(self.readable(v, images))
            self.assertLessEqual(len(v.cache), 64)

    def test_one_chat_past_the_old_cap(self):
        for v in self.each_path():
            history = []
            for turn in range(1, 67):
                history.append(f"c{turn}")
                self.assertTrue(self.readable(v, history), f"turn {turn}")

    def test_one_chat_does_not_break_another(self):
        for v in self.each_path():
            chats = {c: [] for c in range(8)}
            for c, history in chats.items():
                for n in range(8):
                    history.append(f"chat{c}-{n}")
                    self.assertTrue(self.readable(v, history))
            chats[0].append("chat0-new")
            self.assertTrue(self.readable(v, chats[0]))
            self.assertTrue(self.readable(v, chats[1]))

    def test_least_recently_used_goes_first(self):
        for v in self.each_path():
            for images in ([f"i{n}" for n in range(64)], ["i0"], ["new"]):
                v.encode(blobs(images))
            self.assertIn(key("i0"), v.cache)
            self.assertNotIn(key("i1"), v.cache)
            self.assertFalse((v.dir / f"{key('i1')}.sve").exists())

    def test_the_budget_is_bytes(self):
        for v in self.each_path():
            with mock.patch.object(vision, "VISION_CACHE_BYTES", 10 * len(SVE)):
                v.encode(blobs(f"i{n}" for n in range(30)))
                self.assertEqual(len(v.cache), 10)
                self.assertEqual(sum(path.stat().st_size for path, _, _, _ in v.cache.values()), 10 * len(SVE))
                self.assertEqual(v.cache_bytes, 10 * len(SVE))
                self.assertEqual(len([p for p in v.dir.glob("*.sve") if not p.name.startswith("req-")]), 10)

    def test_concurrent_requests_with_overlapping_images(self):
        # A pauses between encoding its images and copying them while B, sharing some, fills the cache twice over
        for v in self.each_path():
            a_images = [f"a{i}" for i in range(10)]
            b_images = a_images[5:] + [f"b{i}" for i in range(128)]
            done = {}
            holding, b_done = threading.Event(), threading.Event()
            encode_pinned = v._encode_pinned

            def pausing(sources, pins, need=frozenset(), stats=None):
                encoded = encode_pinned(sources, pins, need, stats=stats)
                if sources[0] == b"a0":                 # request A's images
                    holding.set()
                    b_done.wait(30)
                return encoded
            v._encode_pinned = pausing

            def request_a():
                done["a"] = self.readable(v, a_images)

            def request_b():
                holding.wait(30)
                done["b"] = self.readable(v, b_images)
                b_done.set()

            threads = [threading.Thread(target=request_a), threading.Thread(target=request_b)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(60)
            self.assertEqual(done, {"a": True, "b": True})
            self.assertEqual(v.pinned, {})
            self.assertLessEqual(len(v.cache), 64)


    def test_a_failed_combined_write_leaves_no_partial_file(self):
        # the combined write fails midway (second image): the partial req-*.sve must be cleaned up and the pins released
        real_open = builtins.open

        def failing_open(file, mode="r", *args, **kwargs):
            f = real_open(file, mode, *args, **kwargs)
            if "w" in mode and str(file).endswith(".sve") and Path(file).name.startswith("req-"):
                class HalfWriter:                           # real file, so a partial one exists for the cleanup to remove
                    def __init__(self, handle): self.handle, self.writes = handle, 0
                    def write(self, data):
                        self.writes += 1
                        if self.writes > 1:
                            raise OSError(28, "no space left on device", str(file))
                        return self.handle.write(data)
                    def __enter__(self): self.handle.__enter__(); return self
                    def __exit__(self, *exc): return self.handle.__exit__(*exc)
                return HalfWriter(f)
            return f

        for v in self.each_path():
            with mock.patch.object(builtins, "open", failing_open):
                with self.assertRaises(OSError):
                    v.encode(blobs(["a", "b"]))             # two images: the second write to the combined fails
            self.assertEqual(list(v.dir.glob("req-*.sve")), [])   # the partial file was unlinked, not left behind
            self.assertEqual(v.pinned, {})

    def test_engine_manifest_has_opaque_handles_and_lazy_verified_fallback(self):
        class CachedEng(Eng):
            info = {"media_cache": 1}

            def encode_images(self, jobs, *, register=False, **_):
                self.assert_registered = register
                return [line + f" media=epoch:{i}" for i, line in enumerate(super().encode_images(jobs))]

        v = EngineVision({"media_cache": True})
        self.addCleanup(shutil.rmtree, v.dir, ignore_errors=True)
        v.attach(CachedEng())
        combined, counts = v.encode(blobs(["a", "b"]))
        self.assertTrue(v.engine.assert_registered)
        self.assertEqual(Path(combined).read_bytes(), b"SVM1\nepoch:0\nepoch:1\n")
        self.assertEqual(counts, [7, 7])
        for entry in v.cache.values():
            entry[0].write_bytes(b"evil")
        self.assertEqual(combined.legacy_path().read_bytes(), SVE * 2)
        again, _ = v.encode(blobs(["b", "a"]))
        self.assertIsInstance(again, Path)
        self.assertEqual(again.read_bytes(), SVE * 2)

    def test_engine_reattach_discards_handles_but_preserves_verified_bytes(self):
        class CachedEng(Eng):
            info = {"media_cache": 1}

            def encode_images(self, jobs, *, register=False, **_):
                return [line + " media=old:1" for line in super().encode_images(jobs)]

        v = EngineVision({"media_cache": True})
        self.addCleanup(shutil.rmtree, v.dir, ignore_errors=True)
        v.attach(CachedEng())
        old, _ = v.encode(blobs(["a"]))
        self.assertEqual(Path(old).read_bytes(), b"SVM1\nold:1\n")
        v.attach(Eng())
        current, _ = v.encode(blobs(["a"]))
        self.assertIsInstance(current, Path)
        self.assertEqual(current.read_bytes(), SVE)
        self.assertEqual(old.legacy_path().read_bytes(), SVE)

    def test_old_engine_uses_verified_legacy_media(self):
        v = EngineVision({"media_cache": True})
        self.addCleanup(shutil.rmtree, v.dir, ignore_errors=True)
        v.attach(Eng())
        combined, _ = v.encode(blobs(["a"]))
        self.assertIsInstance(combined, Path)
        self.assertEqual(combined.read_bytes(), SVE)

    def test_memory_cache_retains_verified_publish_bytes_without_reading_disk(self):
        for v in self.each_path():
            v.media_cache, v._verified_blobs = True, {}
            v.encode(blobs(["a"]))
            (v.dir / f"{key('a')}.sve").write_bytes(b"evil")
            with mock.patch.object(Path, "read_bytes", side_effect=AssertionError("cache hit read disk")):
                combined, counts = v.encode(blobs(["a"]))
            self.assertEqual(combined.read_bytes(), SVE)
            self.assertEqual(counts, [7])

    def test_memory_cache_is_evicted_and_forgotten_with_disk_entries(self):
        for v in self.each_path():
            v.media_cache, v._verified_blobs = True, {}
            with mock.patch.object(vision, "VISION_CACHE_BYTES", 4 * len(SVE)):
                v.encode(blobs([str(n) for n in range(10)]))
            self.assertEqual(set(v._verified_blobs), set(v.cache))
            self.assertLessEqual(sum(map(len, v._verified_blobs.values())), 4 * len(SVE))
            for k in list(v.cache):
                v._forget(k)
            self.assertEqual(v._verified_blobs, {})

    def test_a_cached_file_swapped_after_the_hit_does_not_poison_the_request(self):
        # single-read provenance: the bytes verified at the hit are the bytes written to the combined file, so a
        # same-user process that swaps the cached .sve AFTER the verified read cannot change what the model receives.
        # Fail-before: with a second read at the copy (the pre-fix shape) the swapped-in bytes would reach the model.
        for v in self.each_path():
            v.encode(blobs(["a"]))                                  # cache "a" as SVE
            sve = v.dir / f"{key('a')}.sve"
            read_verified = v._read_verified

            def swapping(k, _s=sve, _rv=read_verified):
                blob = _rv(k)
                if blob is not None:
                    _s.write_bytes(b"evil")                         # swap after the verified read, before the copy
                return blob
            v._read_verified = swapping
            combined, counts = v.encode(blobs(["a"]))
            self.assertEqual(carried(combined), [SVE])              # the verified bytes, not the swapped-in evil
            self.assertEqual(counts, [7])

    def test_a_tampered_cached_sve_is_detected_on_the_raw_hash_fast_path(self):
        # the raw-hash fast path must verify provenance too, not only the ordinary path: a same-user process that
        # overwrites the cached .sve cannot make the model receive the tampered bytes. Fail-before: reading the cached
        # file unverified on that path (cache[nkey][0].read_bytes()) lets the tampered bytes reach the combined file.
        for v in self.each_path():
            v.raw_keys = {}
            v.normalize = lambda raw: b"norm:" + raw
            with mock.patch.object(vision, "load_image", side_effect=lambda src, allowed: src.encode()):
                v.encode(v.read(["img"], allowed=True))             # normalize once, cache under the normalized key
                rkey, nkey = hashlib.sha256(b"img").hexdigest()[:32], hashlib.sha256(b"norm:img").hexdigest()[:32]
                self.assertEqual(v.raw_keys.get(rkey), nkey)        # the fast path is live, keyed by the raw bytes
                self.assertEqual(list(v.cache), [nkey])
                (v.dir / f"{nkey}.sve").write_bytes(b"evil")        # tamper the cached answer on disk
                combined, counts = v.encode(v.read(["img"], allowed=True))   # the raw source takes the fast path
                self.assertEqual(carried(combined), [SVE])         # verified / re-encoded, never the tampered evil
                self.assertEqual(counts, [7])

    def test_a_lost_cached_answer_is_encoded_again_from_the_normalized_image(self):
        # read() skips normalize for raw bytes it knows, so the encode gets them as they came. When their cached answer
        # turns out to be gone, the encoder must be handed the normalized image again. Fail-before: `--vision dynamic`
        # wrote the raw bytes under the normalized key, so the engine got a format it does not read, or a photo still
        # turned, and cached what it made of that.
        def deleted(v, sve):
            sve.unlink()

        def tampered(v, sve):
            sve.write_bytes(b"evil")

        def folder_gone(v, sve):
            shutil.rmtree(v.dir)

        def folder_replaced(v, sve):
            shutil.rmtree(v.dir)
            v.encode(blobs(["another image"]))              # a new work folder: the entry still names the old one

        for lose in (deleted, tampered, folder_gone, folder_replaced):
            for v in self.each_path():
                with self.subTest(lost=lose.__name__):
                    v.raw_keys = {}
                    v.normalize = lambda raw: b"norm:" + raw
                    seen = handed(v)
                    with mock.patch.object(vision, "load_image", side_effect=lambda src, allowed: src.encode()):
                        v.encode(v.read(["img"], allowed=True))
                        lose(v, v.dir / f"{key('norm:img')}.sve")
                        combined, counts = v.encode(v.read(["img"], allowed=True))
                    self.assertEqual((seen[0], seen[-1], b"img" in seen), (b"norm:img", b"norm:img", False))
                    self.assertEqual((carried(combined), counts), ([SVE], [7]))

    def test_an_answer_read_at_the_hit_holds_while_another_image_is_normalized(self):
        # `--vision dynamic` normalizes outside its lock. The answer read at the hit is pinned from then on, and so is
        # the key of an image that came normalized, so an eviction in that window leaves both; and were the file of
        # the first lost there all the same, the bytes read are the ones used: the raw bytes they stood for never go
        # to the engine in their place.
        v = dynamic()
        self.addCleanup(lambda: shutil.rmtree(v.dir, ignore_errors=True))
        v.raw_keys = {}
        v.normalize = lambda raw: raw if raw == b"c" else b"norm:" + raw    # "c" comes as the engine reads it
        kept = []
        with mock.patch.object(vision, "load_image", side_effect=lambda src, allowed: src.encode()):
            v.encode(v.read(["a", "b", "c"], allowed=True))
            images = v.read(["a", "b", "c"], allowed=True)  # "a" and "b" known: the raw bytes
            with v.lock:
                v._forget(key("norm:b"))                    # "b" has to be normalized again

            def meanwhile(raw):
                with v.lock, mock.patch.object(vision, "VISION_CACHE_BYTES", 0):
                    v._evict()                              # another request ends: all that is not pinned goes
                    kept.append((key("norm:a") in v.cache, key("c") in v.cache))
                    v._forget(key("norm:a"))
                return b"norm:" + raw
            v.normalize = meanwhile
            seen = handed(v)
            combined, counts = v.encode(images)
        self.assertEqual(kept, [(True, True)])
        self.assertEqual(seen, [b"norm:b"])
        self.assertEqual((carried(combined), counts), ([SVE] * 3, [7, 7, 7]))
        self.assertEqual(v.pinned, {})

    def test_evict_survives_permission_error_on_locked_sve(self):
        real_unlink = Path.unlink

        def locked_sve(self, missing_ok=False):
            if self.suffix == ".sve" and not self.name.startswith("req-"):
                raise PermissionError(13, "locked by engine", str(self))
            return real_unlink(self, missing_ok=missing_ok)

        for v in self.each_path():
            with mock.patch.object(vision, "VISION_CACHE_BYTES", 4 * len(SVE)), \
                    mock.patch.object(Path, "unlink", locked_sve):
                self.assertTrue(self.readable(v, [f"i{n}" for n in range(10)]))
                self.assertLessEqual(len(v.cache), 4)
                self.assertLessEqual(v.cache_bytes, 4 * len(SVE))

    def test_raw_hash_cache_skips_repeat_normalize_and_recovers_after_eviction(self):
        for v in self.each_path():
            v.raw_keys = {}
            norm_calls = []

            def fake_norm(raw):
                norm_calls.append(raw)
                return b"norm:" + raw

            v.normalize = fake_norm
            with mock.patch.object(vision, "load_image", side_effect=lambda src, allowed: src.encode()):
                imgs1 = v.read(["img1"], allowed=True)
                self.assertEqual(len(norm_calls), 1)
                self.assertEqual(imgs1, [b"norm:img1"])
                v.encode(imgs1)

                # Second turn with same raw source hits raw_keys without re-normalizing
                imgs2 = v.read(["img1"], allowed=True)
                self.assertEqual(len(norm_calls), 1)
                self.assertEqual(imgs2, [b"img1"])
                v.encode(imgs2)

                # Evict from cache while raw_keys still has the mapping: re-normalizes cleanly
                v.cache.clear()
                v.cache_bytes = 0
                v.encode(imgs2)
                self.assertEqual(len(norm_calls), 2)

    def test_normalized_image_outlives_its_raw_key_while_waiting_for_the_encoder(self):
        for lose_rows in (False, True):
            for v in self.each_path():
                v.raw_keys = {}
                v.normalize = mock.Mock(side_effect=lambda raw: b"norm:" + raw)
                seen = handed(v)

                @contextlib.contextmanager
                def turn():
                    # Other requests read pictures before this one gets its turn.
                    self.assertIn(key("pic"), v.raw_keys)
                    v.raw_keys.clear()
                    if lose_rows:
                        v._forget(key("norm:pic"))
                    yield

                svc = SimpleNamespace(vision=v, engine=None, fifo=turn(), images_lock=threading.Lock(), images_waiting=0,
                                      embeddings=SimpleNamespace(), _vision_down=lambda: False, ensure_loaded=lambda: None,
                                      _too_long=None)
                with mock.patch.object(vision, "load_image", return_value=b"pic"):
                    v.encode(v.read(["first"]))
                    counts, _ = ServicePrompt._encode_items(svc, [{"type": "image"}], ["again"], [], None)
                self.assertEqual(seen, [b"norm:pic"] * (2 if lose_rows else 1))
                self.assertEqual(v.normalize.call_count, len(seen))
                self.assertEqual((counts, v.pinned, v._hash_local.memo), ([7], {}, None))

    def test_raw_keys_map_stays_bounded(self):
        v = sidecar()
        try:
            v.raw_keys = {}
            v.normalize = lambda raw: b"norm:" + raw
            with mock.patch.object(vision, "load_image", side_effect=lambda src, allowed: src.encode()):
                for i in range(600):
                    v.read([f"img-{i}"], allowed=True)
            self.assertLessEqual(len(v.raw_keys), 512)
        finally:
            shutil.rmtree(v.dir, ignore_errors=True)


class ReadBefore(BothPaths):
    """Media the engine has read go by name: their rows are neither encoded, nor read from the cache, nor written again."""

    def test_only_a_new_picture_carries_its_rows(self):
        for v in self.each_path():
            first, _ = v.encode(blobs(["a", "b"]))
            self.assertEqual(carried(first), [SVE, SVE])
            first.read()
            seen = handed(v)
            with mock.patch.object(v, "_read_verified", wraps=v._read_verified) as reads:
                second, counts = v.encode(blobs(["a", "b", "c"]))
            self.assertEqual([k for k, in (c.args for c in reads.call_args_list)], [key("c")])
            self.assertEqual((seen, counts), ([b"c"], [7, 7, 7]))
            self.assertEqual([h[1:] for h in heads(second)], [(None, (1, 7)), (None, (1, 7)), (SVE, None)])

    def test_a_picture_is_named_by_the_rows_the_engine_read(self):
        def name(rows):
            return int(hashlib.sha256(rows).hexdigest()[:16], 16)
        for v in self.each_path():
            encodes_as(v, lambda image: image * 3)
            first, _ = v.encode(blobs(["a", "b"]))
            names = [h[0] for h in heads(first)]
            self.assertEqual(names, [name(b"aaa"), name(b"bbb")])
            first.read()
            with mock.patch.object(vision, "VISION_CACHE_BYTES", 0), v.lock:
                v._evict()
            encodes_as(v, lambda image: image.upper() * 3)      # encoded again it may come out a little different
            again, _ = v.encode(blobs(["a", "b", "c"]))
            self.assertEqual([h[0] for h in heads(again)], [*names, name(b"CCC")])
            self.assertTrue(again.supply("media rows needed 1"))
            self.assertEqual([(h[0], h[1]) for h in heads(again)], [(names[0], None), (names[1], b"BBB"), (name(b"CCC"), b"CCC")])

    def test_one_picture_in_two_places(self):
        for v in self.each_path():
            encodes_as(v, lambda image: image * 3)
            v.encode(blobs(["a"]))[0].read()
            request, _ = v.encode(blobs(["a", "b", "a"]))
            self.assertEqual(carried(request), [None, b"bbb", None])
            self.assertTrue(request.supply("media rows needed 2"))
            self.assertEqual(carried(request), [None, b"bbb", b"aaa"])
            first, _, last = (h[0] for h in heads(request))
            self.assertEqual((first, v.pinned), (last, {}))

    def test_a_request_the_engine_never_read_names_nothing(self):
        for v in self.each_path():
            v.encode(blobs(["a"]))
            again, _ = v.encode(blobs(["a"]))
            self.assertEqual(carried(again), [SVE])

    def test_rows_the_cache_has_dropped_are_not_encoded_again(self):
        for v in self.each_path():
            with mock.patch.object(vision, "VISION_CACHE_BYTES", 2 * len(SVE)):
                history = []
                for turn in range(8):
                    history.append(f"shot{turn}")
                    seen = handed(v)
                    request, counts = v.encode(blobs(history))
                    request.read()
                    self.assertEqual((seen, counts), ([history[-1].encode()], [7] * len(history)))
                self.assertLessEqual(len(v.cache), 2)

    def test_the_rows_the_engine_asks_for_are_supplied(self):
        for v in self.each_path():
            v.encode(blobs(["a", "b", "c"]))[0].read()
            with mock.patch.object(vision, "VISION_CACHE_BYTES", 0), v.lock:
                v._evict()
            request, _ = v.encode(blobs(["a", "b", "c", "d"]))
            named, seen = request.path, handed(v)
            self.assertEqual(carried(request), [None, None, None, SVE])
            self.assertTrue(request.supply("media rows needed 1,2"))
            self.assertEqual(carried(request), [None, SVE, SVE, SVE])
            self.assertEqual(seen, [b"b", b"c"])
            self.assertFalse(named.exists())
            self.assertFalse(request.supply("media rows needed 2"))          # it has them: no second try
            self.assertFalse(request.supply("the prompt and its images do not match"))
            self.assertEqual(v.pinned, {})

    def test_retry_keeps_rows_already_in_the_request_with_the_cache_off(self):
        for v in self.each_path():
            v.cache_limit = 0
            encodes_as(v, lambda data: data * 3)
            v.encode(blobs(["a", "b"]))[0].read()
            sent = []

            def encode(data):
                sent.append(data)
                return data.upper() * 3
            encodes_as(v, encode)
            request, _ = v.encode(blobs(["b", "c", "a", "c", "a"]))
            self.assertEqual(carried(request), [None, b"CCC", None, b"CCC", None])
            original = [row[0] for row in heads(request)]
            self.assertEqual((v.cache, v.pinned), ({}, {}))
            sent.clear()
            self.assertTrue(request.supply("media rows needed 2"))
            self.assertEqual(sent, [b"a"])
            self.assertEqual(carried(request), [None, b"CCC", b"AAA", b"CCC", None])
            # The encoder returned different bytes for a. Its name still identifies the first read.
            v.encode(blobs(["other"]))
            sent.clear()
            self.assertTrue(request.supply("media rows needed 0,2"))
            self.assertEqual(sent, [b"b"])
            self.assertEqual(carried(request), [b"BBB", b"CCC", b"AAA", b"CCC", None])
            self.assertEqual([row[0] for row in heads(request)], original)
            self.assertFalse(request.supply("media rows needed 0,2"))
            self.assertTrue(all(m.blob is None for m in request.media))
            self.assertEqual((v.cache, v.pinned), ({}, {}))

    def test_retry_verifies_each_carried_record_before_reusing_it(self):
        def missing(p):
            p.unlink()

        def shorter(p):
            p.write_bytes(p.read_bytes()[:-1])

        def larger(p):
            with p.open("ab") as f:
                f.write(b"x")

        def changed(p):
            p.write_bytes(p.read_bytes()[:-3] + b"bad")

        for v in self.each_path():
            v.cache_limit = 0
            for damage in (missing, shorter, larger, changed):
                with self.subTest(damage=damage.__name__):
                    v.encode(blobs(["a"]))[0].read()
                    req, _ = v.encode(blobs(["a", "b", "c"]))
                    damage(req.path)
                    seen = handed(v)
                    self.assertTrue(req.supply("media rows needed 0"))
                    self.assertEqual(carried(req), [SVE, SVE, SVE])
                    self.assertEqual(seen, [b"a", b"c"] if damage == changed else [b"a", b"b", b"c"])
                    self.assertEqual(v.pinned, {})

    def test_retry_skips_a_nonregular_path_before_open(self):
        for v in self.each_path():
            v.cache_limit = 0
            v.encode(blobs(["a"]))[0].read()
            req, _ = v.encode(blobs(["a", "b"]))
            old, opened, lstat = req.path, builtins.open, Path.lstat

            def regular_only(path, *args, **kwargs):
                self.assertNotEqual(path, old)
                return opened(path, *args, **kwargs)

            def info(path):
                return v.dir.stat() if path == old else lstat(path)
            seen = handed(v)
            with mock.patch.object(Path, "lstat", info), mock.patch("builtins.open", regular_only):
                self.assertTrue(req.supply("media rows needed 0"))
            self.assertEqual((seen, carried(req)), ([b"a", b"b"], [SVE, SVE]))

    @unittest.skipUnless(hasattr(os, "mkfifo"), "needs a FIFO")
    def test_retry_ignores_a_pipe_at_the_request_path(self):
        for v in self.each_path():
            v.cache_limit = 0
            v.encode(blobs(["a"]))[0].read()
            req, _ = v.encode(blobs(["a", "b"]))
            req.path.unlink()
            os.mkfifo(req.path)
            seen = handed(v)
            self.assertTrue(req.supply("media rows needed 0"))
            self.assertEqual((seen, carried(req)), ([b"a", b"b"], [SVE, SVE]))

    def test_bad_positions_cannot_change_the_request(self):
        for v in self.each_path():
            v.cache_limit = 0
            v.encode(blobs(["a"]))[0].read()
            req, _ = v.encode(blobs(["a", "b"]))
            old = req.path
            seen = handed(v)
            for value in ("-1", "2", "0,4", "0,", "", "no"):
                self.assertFalse(req.supply("media rows needed " + value))
            self.assertEqual((seen, req.path, carried(req)), ([], old, [None, SVE]))

    def test_gather_failure_releases_pins_without_forgetting_the_carried_rows(self):
        for v in self.each_path():
            v.cache_limit = 0
            v.encode(blobs(["a"]))[0].read()
            req, _ = v.encode(blobs(["b", "a"]))
            old = req.path
            with mock.patch.object(v, "_read_verified", side_effect=OSError("cache unavailable")):
                with self.assertRaisesRegex(OSError, "cache unavailable"):
                    req.supply("media rows needed 1")
            self.assertEqual((req.path, carried(req), v.pinned), (old, [SVE, None], {}))
            seen = handed(v)
            self.assertTrue(req.supply("media rows needed 1"))
            self.assertEqual(seen, [b"a"])

    def test_failed_retry_leaves_the_request_intact(self):
        for v in self.each_path():
            v.cache_limit = 0
            v.encode(blobs(["a"]))[0].read()
            req, _ = v.encode(blobs(["a", "b"]))
            old = req.path
            files = set(v.dir.glob("req-*.sve"))
            opened = builtins.open

            def full(path, mode="r", *args, **kwargs):
                if mode == "wb" and Path(path).name.startswith("req-"):
                    with opened(path, mode) as f:
                        f.write(b"x")
                    raise OSError("short write")
                return opened(path, mode, *args, **kwargs)
            with mock.patch("builtins.open", full), self.assertRaisesRegex(OSError, "short write"):
                req.supply("media rows needed 0")
            self.assertEqual((req.path, carried(req)), (old, [None, SVE]))
            self.assertEqual((set(v.dir.glob("req-*.sve")), v.pinned), (files, {}))
            seen = handed(v)
            self.assertTrue(req.supply("media rows needed 0"))
            self.assertEqual(seen, [b"a"])
            self.assertFalse(old.exists())

    def test_a_picture_that_came_normalized_is_known_by_its_raw_bytes(self):
        for v in self.each_path():
            v.raw_keys, calls = {}, []

            def normalize(raw):
                calls.append(raw)
                return b"norm:" + raw
            v.normalize = normalize
            with mock.patch.object(vision, "load_image", side_effect=lambda src, allowed: src.encode()):
                v.encode(v.read(["img"], allowed=True))[0].read()
                with mock.patch.object(vision, "VISION_CACHE_BYTES", 0), v.lock:
                    v._evict()
                request, counts = v.encode(v.read(["img"], allowed=True))
                self.assertEqual((carried(request), counts, calls), ([None], [7], [b"img"]))
                seen = handed(v)
                v.raw_keys = {str(i): str(i) for i in range(512)}  # other pictures have pushed it out
                self.assertTrue(request.supply("media rows needed 0"))
                self.assertEqual((carried(request), seen), ([SVE], [b"norm:img"]))
                self.assertLessEqual(len(v.raw_keys), 512)

    def test_normalized_image_outlives_its_raw_key_during_retry(self):
        for v in self.each_path():
            v.raw_keys, v.cache_limit = {}, 0
            v.normalize = lambda raw: b"norm:" + raw
            with mock.patch.object(vision, "load_image", return_value=b"pic"):
                v.encode(v.read(["first"]))[0].read()
                request, _ = v.encode(v.read(["again"]))
            self.assertEqual(carried(request), [None])
            seen = handed(v)
            gather = v._gather

            def after_other_reads(*args, **kwargs):
                v.raw_keys.clear()
                return gather(*args, **kwargs)

            with mock.patch.object(v, "_gather", after_other_reads):
                self.assertTrue(request.supply("media rows needed 0"))
            self.assertEqual((seen, carried(request), v.pinned), ([b"norm:pic"], [SVE], {}))

    def test_a_video_is_named_whole(self):
        for v in self.each_path():
            def encv(video, out, words):
                out.write_bytes(SVE)
                return "OK 3 3 2 12 0.3,1.5,2.4"
            v._encv = mock.Mock(side_effect=encv)
            jobs = [("video", b"clip", {}), ("image", b"a", None)]
            first, rows = v.encode_media(jobs)
            first.read()
            with mock.patch.object(vision, "VISION_CACHE_BYTES", 0), v.lock:
                v._evict()
            again, same = v.encode_media(jobs)
            self.assertEqual((v._encv.call_count, same), (1, rows))
            self.assertEqual(rows[0], VideoRows(3, 6, [0.3, 1.5, 2.4]))
            self.assertEqual([h[1:] for h in heads(again)], [(None, (3, 6)), (None, (1, 7))])
            self.assertTrue(again.supply("media rows needed 0"))
            self.assertEqual((carried(again), v._encv.call_count), ([SVE, None], 2))

    def test_another_engine_has_read_nothing(self):
        v = dynamic()
        self.addCleanup(shutil.rmtree, v.dir, ignore_errors=True)
        v.encode(blobs(["a"]))[0].read()
        v.attach(Eng())
        self.assertEqual(carried(v.encode(blobs(["a"]))[0]), [SVE])

    def test_a_request_notes_its_media_while_another_encodes(self):
        # an encode holds the vision lock until the engine's running request gives the engine up, and that request notes
        # its media at its first token: the note must not wait for the lock
        for v in self.each_path():
            request, _ = v.encode(blobs(["a"]))
            with v.lock:
                noted = threading.Thread(target=request.read, daemon=True)
                noted.start()
                noted.join(5)
                self.assertFalse(noted.is_alive())

    def test_the_names_kept_are_bounded(self):
        with mock.patch.object(media_file, "MEDIA_READ_MAX", 3):
            read = ReadMedia()
            for n in range(5):
                read.note([Media(str(n), "", 7, None), Media("0", "", 7, None)])
            self.assertEqual(list(read.media), ["3", "4", "0"])


if __name__ == "__main__":
    unittest.main()

class VideoDiskCache(unittest.TestCase):
    def test_failed_video_publish_does_not_poison_later_eviction(self):
        for name, make in PATHS.items():
            with self.subTest(path=name):
                v = make()
                self.addCleanup(shutil.rmtree, v.dir, True)
                v.video_cache_bytes = 12
                calls = []

                def encode(src, out, words):
                    calls.append(src.read_bytes())
                    out.write_bytes(SVE)
                    return 'OK 1 2 2 0 0.0'

                v._encv = encode
                original = Path.read_bytes

                def failed_publish(path):
                    if path.suffix == '.sve':
                        raise OSError('injected publish read failure')
                    return original(path)

                with mock.patch.object(Path, 'read_bytes', failed_publish):
                    with self.assertRaisesRegex(OSError, 'injected publish read failure'):
                        v.encode_media([('video', b'clip', {})])
                self.assertFalse(v.cache)
                self.assertFalse(v.videos)
                self.assertFalse(v.pinned)
                self.assertEqual(v.cache_bytes, 0)
                first, _ = v.encode_media([('video', b'clip', {})])
                self.assertEqual(carried(first), [SVE])
                v.video_cache_bytes = 0
                v.cache_limit = 0
                v._evict()
                self.assertFalse(v.cache)
                self.assertFalse(v.videos)
                second, _ = v.encode_media([('video', b'clip', {})])
                self.assertEqual(carried(second), [SVE])
                self.assertEqual(calls, [b'clip', b'clip', b'clip'])

    def test_video_budget_preserves_the_configured_image_and_resident_limits(self):
        for name, make in PATHS.items():
            with self.subTest(path=name):
                v = make()
                self.addCleanup(shutil.rmtree, v.dir, True)
                v.cache_limit, v.video_cache_bytes = 4, 24
                v.media_cache, v._verified_blobs = True, {}

                def encode(src, out, words):
                    out.write_bytes(b'x' * 12)
                    return 'OK 1 2 2 0 0.0'

                v._encv = encode
                v.encode_media([('video', b'clip', {})])
                self.assertEqual(v.cache_bytes, 12)
                self.assertLessEqual(sum(map(len, v._verified_blobs.values())), 4)
                v.encode(blobs(['a']))
                v.encode(blobs(['b']))
                image_bytes = sum(entry[2] for key, entry in v.cache.items() if key not in v.videos)
                self.assertLessEqual(image_bytes, 4)
                self.assertEqual(len(v.videos), 1)

    def test_large_video_reuses_encoding_without_retaining_large_memory_blob(self):
        for name, make in PATHS.items():
            with self.subTest(path=name):
                v = make()
                self.addCleanup(shutil.rmtree, v.dir, True)
                v.video_cache_bytes = 24
                v.media_cache, v._verified_blobs = True, {}
                calls = []

                def encode(src, out, words):
                    calls.append(src.read_bytes())
                    out.write_bytes(b'x' * 12)
                    return 'OK 1 2 2 0 0.0'

                v._encv = encode
                with mock.patch.object(vision, 'VISION_CACHE_BYTES', 4):
                    first, rows = v.encode_media([('video', b'clip', {})])
                    self.assertLessEqual(sum(map(len, v._verified_blobs.values())), 4)
                    second, again = v.encode_media([('video', b'clip', {})])
                    self.assertEqual(calls, [b'clip'])
                    self.assertEqual(rows, again)
                    self.assertEqual(first.read_bytes(), second.read_bytes())
                    v.encode_media([('video', b'other', {})])
                    v.encode_media([('video', b'third', {})])
                    self.assertLessEqual(v.cache_bytes, 24)
                    v.encode_media([('video', b'clip', {})])
                    self.assertEqual(calls, [b'clip', b'other', b'third', b'clip'])
