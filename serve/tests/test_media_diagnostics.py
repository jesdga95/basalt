"""The `media= read again` diagnostic distinguishes cached feature resends from encoder reruns (#5875).

A counting encoder (the `handed` fixture) records every image handed to the encoder. With the feature
cache warm, replacing an early image re-sends the later images' cached rows; after the features are
evicted, supplying those rows re-encodes them. The supply line must say which happened.
"""
import contextlib
import io
import unittest
from unittest import mock

from serve.engine import vision
from serve.tests.test_vision_cache import SVE, BothPaths, blobs, carried, handed, key


class MediaDiagnostics(BothPaths):
    def test_append_and_replace_encode_only_the_new_image_when_features_are_warm(self):
        for v in self.each_path():
            v.encode(blobs(["a", "b"]))[0].read()
            seen = handed(v)
            v.encode(blobs(["a", "b", "c"]))[0].read()
            self.assertEqual(seen, [b"c"])                       # append: only the new image reaches the encoder
            seen = handed(v)
            request, _ = v.encode(blobs(["d", "b", "c"]))
            self.assertEqual(seen, [b"d"])                       # replace first: B and C stay cached, not re-encoded
            self.assertEqual(carried(request), [SVE, None, None])

    def test_supply_resends_cached_rows_without_encoder_work(self):
        for v in self.each_path():
            v.encode(blobs(["a", "b", "c"]))[0].read()
            seen = handed(v)
            request, _ = v.encode(blobs(["d", "b", "c"]))
            self.assertEqual((seen, carried(request)), ([b"d"], [SVE, None, None]))
            seen = handed(v)
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertTrue(request.supply("media rows needed 1,2"))
            self.assertEqual(seen, [])                           # B and C came from the feature cache
            self.assertEqual(carried(request), [SVE] * 3)
            self.assertRegex(out.getvalue(), r"^\[server\] media=3 read again: 2 cached=2 encoded=0\n$")

    def test_supply_reencodes_rows_after_feature_eviction(self):
        for v in self.each_path():
            v.encode(blobs(["a", "b", "c"]))[0].read()
            seen = handed(v)
            request, _ = v.encode(blobs(["d", "b", "c"]))
            self.assertEqual(seen, [b"d"])
            with mock.patch.object(vision, "VISION_CACHE_BYTES", 0), v.lock:
                v._evict()
            self.assertNotIn(key("b"), v.cache)
            self.assertNotIn(key("c"), v.cache)
            seen = handed(v)
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertTrue(request.supply("media rows needed 1,2"))
            self.assertEqual(seen, [b"b", b"c"])                 # evicted: D, B and C have all reached the encoder
            self.assertEqual(carried(request), [SVE] * 3)
            self.assertRegex(out.getvalue(), r"^\[server\] media=3 read again: 2 cached=0 encoded=2\n$")

    def test_supply_counts_a_cached_video_row(self):
        for v in self.each_path():
            def encv(video, out, words):
                out.write_bytes(SVE)
                return "OK 3 3 2 12 0.3,1.5,2.4"
            v._encv = mock.Mock(side_effect=encv)
            jobs = [("video", b"clip", {}), ("image", b"a", None)]
            v.encode_media(jobs)[0].read()
            request, _ = v.encode_media(jobs)
            self.assertEqual(v._encv.call_count, 1)
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertTrue(request.supply("media rows needed 0"))
            self.assertEqual(v._encv.call_count, 1)              # the video row was a cache hit, not an ENCV
            self.assertEqual(carried(request), [SVE, None])
            self.assertRegex(out.getvalue(), r"^\[server\] media=2 read again: 1 cached=1 encoded=0\n$")

    def test_supply_counts_rows_regathered_when_the_file_bytes_fail_verification(self):
        # _recover_rows restores only spans whose bytes verify. Damage the last span and the row it held is
        # gathered again alongside the requested row, so the printed count is the rows gathered and
        # cached + encoded partition it (the recovered middle row is neither).
        for v in self.each_path():
            v.cache_limit = 0
            v.encode(blobs(["a"]))[0].read()
            request, _ = v.encode(blobs(["a", "b", "c"]))
            request.path.write_bytes(request.path.read_bytes()[:-3] + b"bad")
            with mock.patch.object(vision, "VISION_CACHE_BYTES", 0):
                seen = handed(v)
                with contextlib.redirect_stdout(io.StringIO()) as out:
                    self.assertTrue(request.supply("media rows needed 0"))
            self.assertEqual(seen, [b"a", b"c"])                 # b came from the file, a and c were re-encoded
            self.assertRegex(out.getvalue(), r"^\[server] media=3 read again: 2 cached=0 encoded=2\n$")


if __name__ == "__main__":
    unittest.main()
