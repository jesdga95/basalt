import base64
import sys
import unittest
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import threading
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.image_ids import ImageIds, owner
from serve.models.deepseek41_encoding import _extract_image


class Vision:
    def __init__(self):
        self.calls = []

    def read(self, sources, allowed):
        self.calls.append((sources, allowed))
        if sources[0].startswith("/"):
            raise ValueError("local file refused")
        return [b"pixels:" + sources[0].encode()]


def request(uid, source=None):
    return {"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": source} if source else None, "uuid": uid},
        {"type": "text", "text": "read this"}]}]}


class ImageUuidTests(unittest.TestCase):
    def test_plain_requests_do_not_enter_cache(self):
        cache = ImageIds()
        self.assertFalse(cache.requested({"messages": [{"role":"user", "content":"hello"}]}))
        self.assertTrue(cache.requested(request("frame")))

    def test_repeated_references_count_toward_request_byte_budget(self):
        cache, vision = ImageIds(byte_limit=40), Vision()
        cache.request(request("frame", "https://a"), "owner", vision, None)
        repeated = request("frame")
        repeated["messages"][0]["content"] *= 3
        with patch("serve.image_ids.base64.b64encode", wraps=base64.b64encode) as encode:
            with self.assertRaisesRegex(ValueError, "exceed the image cache byte limit"):
                cache.request(repeated, "owner", vision, None)
            self.assertEqual(encode.call_count, 2)

    def test_concurrent_uploads_cannot_rebind_uuid(self):
        cache = ImageIds()
        gate = threading.Barrier(2)
        def read(source):
            gate.wait(timeout=5)
            return source.encode()
        with ThreadPoolExecutor(max_workers=2) as pool:
            a = pool.submit(cache.resolve, "s", "frame", "a", 0, read)
            b = pool.submit(cache.resolve, "s", "frame", "b", 0, read)
            self.assertEqual(a.result(timeout=5), b.result(timeout=5))
        self.assertEqual(cache.size, 1)

    def test_anthropic_upload_and_lookup(self):
        cache, vision = ImageIds(), Vision()
        uploaded = {"messages": [{"role":"user", "content": [{"type":"image", "uuid":"one",
            "source":{"type":"url","url":"https://allowed.test/pic"}}]}]}
        first = cache.request(uploaded, "s", vision, None)
        lookup = {"messages": [{"role":"user", "content": [{"type":"image","uuid":"one"}]}]}
        second = cache.request(lookup, "s", vision, None)
        self.assertEqual(first, second)

    def test_dictionary_content_and_tool_result_images(self):
        cache, vision = ImageIds(), Vision()
        original = {"messages": [{"role": "user", "content": {
            "type": "image_url", "uuid": "one", "image_url": {"url": "https://a"}}}]}
        self.assertTrue(cache.requested(original))
        uploaded = cache.request(original, "s", vision, None)
        nested = {"messages": [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t",
            "content": [{"type": "image_url", "uuid": "one", "image_url": None}]}]}]}
        self.assertTrue(cache.requested(nested))
        resolved = cache.request(nested, "s", vision, None)
        self.assertEqual(resolved["messages"][0]["content"][0]["content"][0],
                         uploaded["messages"][0]["content"])
        self.assertEqual(len(vision.calls), 1)

    def test_normalized_image_mime_is_preserved(self):
        for data, mime in ((b"\xff\xd8\xffjpeg", "image/jpeg"), (b"GIF89agif", "image/gif"),
                           (b"\x89PNG\r\n\x1a\npng", "image/png"), (b"BMbitmap", "image/bmp")):
            with self.subTest(mime=mime):
                cache, vision = ImageIds(), Vision()
                cache.resolve("s", "one", "data", 0, lambda source: data)
                resolved = cache.request(request("one"), "s", vision, None)
                self.assertTrue(resolved["messages"][0]["content"][0]["image_url"]["url"].startswith(
                    f"data:{mime};base64,"))

    def test_roundtrip_preserves_request_and_dialect(self):
        cache, vision = ImageIds(), Vision()
        original = request("frame", "https://allowed.test/pic")
        first = cache.request(original, ("session", "a"), vision, "remote-policy")
        second = cache.request(request("frame"), ("session", "a"), vision, "remote-policy")
        self.assertEqual(first, second)
        self.assertEqual(original["messages"][0]["content"][0]["image_url"]["url"], "https://allowed.test/pic")
        part = second["messages"][0]["content"][0]
        self.assertTrue(_extract_image(part)["url"].startswith("data:"))
        self.assertEqual(vision.calls, [(["https://allowed.test/pic"], "remote-policy")])

    def test_miss_is_vllm_compatible_and_owner_scoped(self):
        cache, vision = ImageIds(), Vision()
        cache.request(request("frame", "https://allowed.test/pic"), "owner-a", vision, None)
        with self.assertRaisesRegex(ValueError, "Cache miss for image at index 0 but data is not provided."):
            cache.request(request("frame"), "owner-b", vision, None)

    def test_retained_uuid_cannot_be_rebound(self):
        cache, vision = ImageIds(), Vision()
        first = cache.request(request("frame", "https://a"), "owner", vision, None)
        rebound = cache.request(request("frame", "https://b"), "owner", vision, None)
        self.assertEqual(first, rebound)
        self.assertEqual(len(vision.calls), 1)

    def test_sources_obey_access_policy_before_registration(self):
        cache, vision = ImageIds(), Vision()
        with self.assertRaisesRegex(ValueError, "local file refused"):
            cache.request(request("frame", "/etc/private"), "owner", vision, "remote-policy")
        self.assertEqual(len(cache.items), 0)
        with self.assertRaisesRegex(ValueError, "Cache miss"):
            cache.request(request("frame"), "owner", vision, "remote-policy")

    def test_bounded_lru_and_byte_accounting(self):
        cache = ImageIds(capacity=2, byte_limit=5)
        read = lambda x: x.encode()
        self.assertEqual(cache.resolve("s", "a", "aa", 0, read), b"aa")
        cache.resolve("s", "b", "bb", 0, read)
        cache.resolve("s", "a", None, 0, read)
        cache.resolve("s", "c", "cc", 0, read)
        self.assertEqual(cache.size, 4)
        self.assertEqual(list(cache.items), [("s", "a"), ("s", "c")])
        with self.assertRaisesRegex(ValueError, "Cache miss"):
            cache.resolve("s", "b", None, 0, read)

    def test_invalid_uuid_and_oversize_do_not_enter_cache(self):
        cache = ImageIds(byte_limit=2)
        for uid in (None, 12, "", "x" * 1025):
            with self.assertRaises(ValueError):
                cache.resolve("s", uid, "data", 0, lambda _: b"a")
        with self.assertRaisesRegex(ValueError, "too large"):
            cache.resolve("s", "a", "data", 0, lambda _: b"abc")
        self.assertEqual(cache.size, 0)

    def test_no_shared_public_namespace_and_valid_session_reuse(self):
        a, token = owner({}, "")
        b, _ = owner({}, "")
        self.assertNotEqual(a, b)
        self.assertEqual(owner({"X-Basalt-Image-Session": token}, "")[0], a)
        self.assertEqual(owner({}, "key-a")[0], owner({"X-Basalt-Image-Session": token}, "key-a")[0])
        self.assertNotEqual(owner({}, "key-a")[0], owner({}, "key-b")[0])


if __name__ == "__main__":
    unittest.main()
