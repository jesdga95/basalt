"""Mixed requests retain image handles and name video already held in KV."""
import shutil
import struct
import unittest
from pathlib import Path
from unittest import mock

from serve.engine.media_file import MEDIA_HEAD, MEDIA_HANDLE, MEDIA_MAGIC, MediaFile
from serve.engine.vision import EngineVision
from serve.tests.test_vision_cache import Eng, SVE, blobs


class RetainedEng(Eng):
    info = {"media_cache": 1, "media_references": 1}

    def encode_images(self, jobs, *, register=False, **_):
        if not register:
            raise AssertionError("image handle fast path disabled")
        return [line + f" media=epoch:{i}" for i, line in enumerate(super().encode_images(jobs))]


class VideoReferences(unittest.TestCase):
    def setUp(self):
        self.vision = EngineVision({"media_cache": True})
        self.addCleanup(shutil.rmtree, self.vision.dir, ignore_errors=True)
        self.vision.attach(RetainedEng())
        self.vision.video_cache_bytes = 1024

        def encode(video, out, words):
            out.write_bytes(SVE)
            return "OK 3 3 2 12 0.3,1.5,2.4"

        self.vision._encv = mock.Mock(side_effect=encode)
        self.jobs = [("image", b"a", None), ("video", b"clip", {})]

    def test_image_only_stays_manifest_and_mixed_reuses_its_handle(self):
        image, _ = self.vision.encode(blobs(["a"]))
        self.assertEqual(Path(image).read_bytes(), b"SVM1\nepoch:0\n")
        first, _ = self.vision.encode_media(self.jobs)
        raw = Path(first).read_bytes()
        self.assertIsInstance(first, MediaFile)
        self.assertEqual(raw[:8], struct.pack("<II", MEDIA_HANDLE, 7))
        self.assertEqual(raw[8:15], b"epoch:0")
        self.assertEqual(MEDIA_HEAD.unpack_from(raw, 15)[0], MEDIA_MAGIC)
        self.assertEqual(raw[15 + MEDIA_HEAD.size:], SVE)
        first.read()
        with mock.patch.object(Path, "read_bytes", side_effect=AssertionError("video read on KV hit")):
            again, _ = self.vision.encode_media(self.jobs)
        data = Path(again).read_bytes()
        self.assertEqual(len(data), 15 + MEDIA_HEAD.size)
        self.assertEqual(MEDIA_HEAD.unpack_from(data, 15)[1:3], (3, 6))
        self.assertEqual(self.vision._encv.call_count, 1)

    def test_stale_image_handle_supplies_verified_rows_before_video(self):
        first, _ = self.vision.encode_media(self.jobs)
        first.read()
        again, _ = self.vision.encode_media(self.jobs)
        self.assertTrue(again.supply("media rows needed 0"))
        raw = Path(again).read_bytes()
        self.assertEqual(raw[:len(SVE)], SVE)
        self.assertEqual(MEDIA_HEAD.unpack_from(raw, len(SVE))[1:3], (3, 6))
        self.assertFalse(again.supply("media rows needed 0"))
        self.assertEqual(self.vision._encv.call_count, 1)
        fresh, _ = self.vision.encode_media(self.jobs)
        self.assertEqual(Path(fresh).read_bytes()[:len(SVE)], SVE)

    def test_stale_snapshot_does_not_invalidate_a_newer_image_handle(self):
        first, _ = self.vision.encode_media(self.jobs)
        first.read()
        again, _ = self.vision.encode_media(self.jobs)
        image_key = again.media[0].key
        self.vision._media_handles[image_key] = "new-epoch:1"
        self.assertTrue(again.supply("media rows needed 0"))
        self.assertEqual(self.vision._media_handles[image_key], "new-epoch:1")
        fresh, _ = self.vision.encode_media(self.jobs)
        self.assertEqual(Path(fresh).read_bytes()[8:19], b"new-epoch:1")

    def test_retry_keeps_the_video_when_an_image_handle_expires(self):
        self.vision.cache_limit = 0
        request, info = self.vision.encode_media(self.jobs)
        self.assertEqual(Path(request).read_bytes()[:4], struct.pack("<I", MEDIA_HANDLE))
        self.assertTrue(request.supply("media rows needed 0"))
        raw = Path(request).read_bytes()
        self.assertEqual(raw[:len(SVE)], SVE)
        self.assertEqual(MEDIA_HEAD.unpack_from(raw, len(SVE))[1:3], (3, 0))
        self.assertEqual(raw[len(SVE) + MEDIA_HEAD.size:], SVE)
        self.assertEqual(request.media[1].rows, info[1])
        self.assertEqual(self.vision._encv.call_count, 1)
        self.assertFalse(request.supply("media rows needed 0"))

    def test_read_after_a_retry_names_the_video_before_reordered_images(self):
        request, _ = self.vision.encode_media(self.jobs)
        self.assertTrue(request.supply("media rows needed 0"))
        request.read()
        picture, clip = request.media
        self.assertEqual(self.vision.seen.get(clip.key), clip)
        with mock.patch.object(self.vision.engine, "encode_images", side_effect=AssertionError("re-encoded image")):
            next_request, _ = self.vision.encode_media([self.jobs[1], self.jobs[0], self.jobs[0]])
        data = Path(next_request).read_bytes()
        self.assertEqual(MEDIA_HEAD.unpack_from(data)[1:3], (3, 6))
        self.assertEqual(data[MEDIA_HEAD.size:], SVE * 2)
        self.assertEqual(next_request.media, [clip, picture, picture])
        self.assertEqual(self.vision._encv.call_count, 1)

    def test_failed_gather_keeps_the_request_file_but_forgets_the_expired_handle(self):
        request, _ = self.vision.encode_media(self.jobs)
        key = request.media[0].key
        path, original = Path(request), Path(request).read_bytes()
        self.assertIn(key, self.vision._media_handles)
        with mock.patch.object(self.vision, "_gather", side_effect=OSError("retry failed")):
            with self.assertRaises(OSError):
                request.supply("media rows needed 0")
        self.assertNotIn(key, self.vision._media_handles)
        self.assertEqual(Path(request), path)
        self.assertEqual(path.read_bytes(), original)
        self.assertTrue(request.supply("media rows needed 0"))
        self.assertEqual(Path(request).read_bytes()[:len(SVE)], SVE)
        self.assertEqual(self.vision._encv.call_count, 1)

    def test_lost_video_kv_supplies_only_video_rows_without_encoding(self):
        first, _ = self.vision.encode_media(self.jobs)
        first.read()
        again, _ = self.vision.encode_media(self.jobs)
        self.assertTrue(again.supply("media rows needed 1"))
        raw = Path(again).read_bytes()
        self.assertEqual(raw[:8], struct.pack("<II", MEDIA_HANDLE, 7))
        self.assertEqual(MEDIA_HEAD.unpack_from(raw, 15)[1:3], (3, 0))
        self.assertEqual(raw[15 + MEDIA_HEAD.size:], SVE)
        self.assertEqual(self.vision._encv.call_count, 1)
        self.assertFalse(again.supply("media rows needed 1"))

    def test_repeated_image_handle_and_reordered_video_preserve_records(self):
        first, _ = self.vision.encode_media(self.jobs)
        first.read()
        jobs = [self.jobs[1], self.jobs[0], self.jobs[0]]
        request, _ = self.vision.encode_media(jobs)
        data = Path(request).read_bytes()
        self.assertEqual(MEDIA_HEAD.unpack_from(data)[1:3], (3, 6))
        handle = struct.pack("<II", MEDIA_HANDLE, 7) + b"epoch:0"
        self.assertEqual(data[MEDIA_HEAD.size:], handle * 2)
        self.assertEqual(self.vision._encv.call_count, 1)

    def test_attach_clears_video_names_and_image_handles(self):
        first, _ = self.vision.encode_media(self.jobs)
        first.read()
        self.vision.attach(Eng())
        next_request, _ = self.vision.encode_media(self.jobs)
        self.assertEqual(Path(next_request).read_bytes(), SVE * 2)
        self.assertEqual(self.vision._encv.call_count, 1)

    def test_older_engine_keeps_its_supported_file_format(self):
        engine = RetainedEng()
        engine.info = {"media_cache": 1}
        self.vision.attach(engine)
        first, _ = self.vision.encode_media(self.jobs)
        self.assertIsInstance(first, Path)
        self.assertEqual(first.read_bytes(), SVE * 2)
        again, _ = self.vision.encode_media(self.jobs)
        self.assertEqual(again.read_bytes(), SVE * 2)
