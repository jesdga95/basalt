"""Separate disk and resident budgets for encoded video."""
import shutil
import unittest
from pathlib import Path
from unittest import mock

from serve.engine import vision
from serve.tests.test_vision_cache import PATHS, SVE, blobs, carried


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
