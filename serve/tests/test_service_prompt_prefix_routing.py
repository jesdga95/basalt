"""Unit tests verifying ServicePrompt._prompt_ids routes only media prompts through PromptPrefixCache."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from serve.frontend import media_of
from serve.models.mistral5 import Mistral5, Mistral5Template
from serve.models.qwen4 import Qwen4, Qwen4Template
from serve.prompt_prefix_cache import CachedTokenIds
from serve.service import Service
from serve.tests.test_prompt_prefix_cache import _CountingTokenizer, _StubEngine


class _StubVision:
    mode = "dynamic"
    in_engine = False


class TestServicePromptPrefixRouting(unittest.TestCase):
    def _make_service(self, dialect, tmpl):
        tok = _CountingTokenizer()
        svc = Service(_StubEngine(), tok, tmpl, dialect=dialect)
        svc.vision = _StubVision()
        return svc, tok

    def test_text_only_bypasses_prefix_cache_completely(self):
        svc, tok = self._make_service(Mistral5(), Mistral5Template())
        msgs = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello " + ("x" * 512)},
        ]
        media = media_of(msgs)
        self.assertEqual(media, [])

        calls = 0
        orig_encode = tok.encode

        def counting_encode(text, parse_special=False, plain=(), cuts=()):
            nonlocal calls
            calls += 1
            return orig_encode(text, parse_special=parse_special, plain=plain, cuts=cuts)

        tok.encode = counting_encode
        got1 = svc._prompt_ids(msgs, None, {}, None, None, media)
        got2 = svc._prompt_ids(msgs, None, {}, None, None, media)
        ref = svc.encode_prompt(msgs, None, {}, None, None)

        self.assertNotIsInstance(got1, CachedTokenIds)
        self.assertNotIsInstance(got2, CachedTokenIds)
        self.assertEqual(got1, ref)
        self.assertEqual(got2, ref)
        self.assertIsNone(getattr(svc, "_prompt_prefix_cache", None))
        # One single-pass tok.encode per _prompt_ids call, plus one for ref.
        self.assertEqual(calls, 3)

    def test_image_requests_use_prefix_cache_for_exact_hit_and_append(self):
        svc, tok = self._make_service(Mistral5(), Mistral5Template())
        svc._encode_media = lambda media, images, videos, image_access: ([12] * len(images), 0.1)

        turn1 = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": [
                {"type": "text", "text": "Inspect: " + ("a" * 1024)},
                {"type": "image", "source": "data:image/png;base64,AAAA"},
            ]},
        ]
        turn2 = turn1 + [
            {"role": "assistant", "content": "Looks fine."},
            {"role": "user", "content": "Follow-up question?"},
        ]

        got1 = svc._prompt_ids(turn1, None, {}, None, None, media_of(turn1))
        self.assertIsInstance(got1, CachedTokenIds)
        self.assertEqual(got1.geni_str, ",".join(map(str, got1)))
        ref1 = svc._expand_images(svc.encode_prompt(turn1, None, {}, None, None), [12])
        self.assertEqual(list(got1), ref1)
        cache = svc._prompt_prefix_cache
        self.assertEqual(cache.misses, 1)
        self.assertEqual(cache.hits, 0)

        # Exact replay hits cache without re-encoding the prompt body
        # (only the tiny image-marker spec tokens are looked up).
        tok.chars_encoded = 0
        got1_hit = svc._prompt_ids(turn1, None, {}, None, None, media_of(turn1))
        self.assertIsInstance(got1_hit, CachedTokenIds)
        self.assertEqual(list(got1_hit), ref1)
        self.assertEqual(got1_hit.geni_str, got1.geni_str)
        self.assertEqual(cache.hits, 1)
        self.assertLess(tok.chars_encoded, 32)

        # Incremental post-image append reuses the cached prefix.
        tok.chars_encoded = 0
        got2 = svc._prompt_ids(turn2, None, {}, None, None, media_of(turn2))
        append_chars = tok.chars_encoded
        self.assertIsInstance(got2, CachedTokenIds)
        ref2 = svc._expand_images(svc.encode_prompt(turn2, None, {}, None, None), [12])
        self.assertEqual(list(got2), ref2)
        self.assertEqual(got2.geni_str, ",".join(map(str, ref2)))
        self.assertEqual(cache.hits, 2)
        self.assertEqual(cache.misses, 1)
        self.assertLess(append_chars, 200)

    def test_video_requests_use_prefix_cache(self):
        svc, _tok = self._make_service(Qwen4(), Qwen4Template())
        svc._check_videos = lambda videos: None
        svc._video_state_check = lambda: None
        svc._encode_media = lambda media, images, videos, image_access: (
            [SimpleNamespace(times=[0.0], rows=4)] * len(videos),
            0.1,
        )
        msgs = [
            {"role": "user", "content": [
                {"type": "video", "source": "clip.mp4"},
                {"type": "text", "text": "Summarize this clip."},
            ]},
        ]
        got = svc._prompt_ids(msgs, None, {}, None, None, media_of(msgs))
        spliced = [svc.dialect.video_text([0.0], 4)]
        ref = svc.encode_prompt(msgs, None, {}, spliced, None)
        self.assertIsInstance(got, CachedTokenIds)
        self.assertEqual(list(got), ref)
        self.assertEqual(got.geni_str, ",".join(map(str, ref)))
        self.assertIsNotNone(getattr(svc, "_prompt_prefix_cache", None))


if __name__ == "__main__":
    unittest.main()
