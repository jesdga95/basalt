"""Unit tests for post-image GENI prefix tokenization cache and image hash/LRU cache."""
from __future__ import annotations

import base64
import io
import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from serve.engine.media_file import image_keys, image_memo, note_image_keys, read_cached_raw, trim_raw_keys
from serve.engine.vision import Vision
from serve.models.mistral5 import Mistral5, Mistral5Template
from serve.prompt_prefix_cache import (
    CachedTokenIds,
    PromptPrefixCache,
    _MAX_BOUNDS,
    _common_prefix_len,
    _cuts_prefix_limit,
    _filter_clean_bounds,
    _first_diff_idx,
    _norm_cuts,
    _norm_plain,
    _plain_prefix_limit,
    _select_suffix_cuts,
    _special_info,
    _thin_bounds,
)
from serve.service import Service
from serve.tests.test_server import CTX
from serve.util.text import ByteTokenizer


class _CountingTokenizer(ByteTokenizer):
    """ByteTokenizer with Mistral-style special literals that records chars passed to encode()."""

    def __init__(self):
        super().__init__()
        self.specials = {
            "<s>": 300,
            "[INST]": 301,
            "[/INST]": 302,
            "[IMG]": 303,
            "[TOOL_RESULTS]": 304,
            "[/TOOL_RESULTS]": 305,
            "[SYSTEM_PROMPT]": 306,
            "[/SYSTEM_PROMPT]": 307,
            "[ARGS]": 308,
        }
        import re
        self._special_re = re.compile("|".join(re.escape(k) for k in sorted(self.specials, key=len, reverse=True)))
        self.special_tokens = self.specials
        self.chars_encoded = 0

    def encode(self, text: str, parse_special: bool = False, plain=(), cuts=()) -> list[int]:
        self.chars_encoded += len(text)
        pat = self._special_re if parse_special else None
        if pat is None:
            return super().encode(text)
        spans = sorted((a, b) for a, b in plain if a < b)
        out: list[int] = []
        pos = 0
        j = 0
        for m in pat.finditer(text):
            st = m.start()
            while j < len(spans) and spans[j][1] <= st:
                j += 1
            if j < len(spans) and spans[j][0] <= st:
                continue
            if st > pos:
                out.extend(super().encode(text[pos:st]))
            out.append(self.specials[m.group(0)])
            pos = m.end()
        if pos < len(text):
            out.extend(super().encode(text[pos:]))
        return out


class _DummyVision:
    def __init__(self):
        self.lock = threading.Lock()
        self.raw_keys = {}
        self.cache = {}
        self.normalize_calls = 0

    def _named(self, key):
        return None

    def normalize(self, raw: bytes) -> bytes:
        self.normalize_calls += 1
        return Vision.normalize(raw)


def _make_png_uri(color: tuple[int, int, int]) -> str:
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), color).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _make_webp_uri(color: tuple[int, int, int]) -> str:
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), color).save(buf, format="WEBP")
    return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class _StubEngine:
    max_context = CTX
    eos_ids = staticmethod(lambda: set())
    stop_ids: set = set()
    last = None


class TestPromptPrefixCache(unittest.TestCase):
    def _service(self):
        tok = _CountingTokenizer()
        tmpl = Mistral5Template()
        svc = Service(_StubEngine(), tok, tmpl, dialect=Mistral5())
        return svc, tok

    def test_branching_from_a_complete_entry_keeps_the_original_ids(self):
        cache = PromptPrefixCache()
        tok = ByteTokenizer()
        root = cache.encode(tok, "root", (), ())
        for suffix in ("left", "right"):
            branch = cache.encode(tok, "root" + suffix, (), (4,))
            expected = tok.encode("root" + suffix)
            self.assertEqual(branch, expected)
            self.assertEqual(branch.geni_str, ",".join(map(str, expected)))
            branch.clear()
            self.assertEqual(cache.encode(tok, "root", (), ()), root)
        self.assertEqual(cache.misses, 1)

    def test_multiturn_append_byte_identical_and_incremental(self):
        svc, tok = self._service()
        msgs = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": [
                {"type": "text", "text": "Inspect this image: " + ("x" * 2000)},
                {"type": "image", "source": "data:image/png;base64,AAAA"},
            ]},
        ]
        counts = (12,)
        ref0 = svc._expand_images(svc.encode_prompt(msgs, None, {}), list(counts))
        got0 = svc._encode_prompt_cached(msgs, None, {}, img_counts=counts)
        self.assertIsInstance(got0, CachedTokenIds)
        self.assertEqual(list(got0), ref0)
        self.assertEqual(got0.geni_str, ",".join(str(t) for t in ref0))

        # Turn 2: append assistant + user + second image
        msgs2 = msgs + [
            {"role": "assistant", "content": "I see a red box."},
            {"role": "user", "content": [
                {"type": "text", "text": "And now this one:"},
                {"type": "image", "source": "data:image/webp;base64,BBBB"},
            ]},
        ]
        counts2 = (12, 7)
        ref2 = svc._expand_images(svc.encode_prompt(msgs2, None, {}), list(counts2))
        tok.chars_encoded = 0
        got2 = svc._encode_prompt_cached(msgs2, None, {}, img_counts=counts2)
        self.assertEqual(list(got2), ref2)
        self.assertEqual(got2.geni_str, ",".join(str(t) for t in ref2))
        # Must tokenize only the appended tail, not the 2000-byte historical message.
        self.assertLess(tok.chars_encoded, 400)

        # Turn 3: edit earlier message (branching) must produce exact payload
        msgs3 = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": [
                {"type": "text", "text": "DIFFERENT prefix: " + ("y" * 2000)},
                {"type": "image", "source": "data:image/png;base64,AAAA"},
            ]},
        ]
        ref3 = svc._expand_images(svc.encode_prompt(msgs3, None, {}), [12])
        got3 = svc._encode_prompt_cached(msgs3, None, {}, img_counts=(12,))
        self.assertEqual(list(got3), ref3)
        self.assertEqual(got3.geni_str, ",".join(str(t) for t in ref3))

        # Changing image token count for the same text must invalidate past that image.
        ref_cnt = svc._expand_images(svc.encode_prompt(msgs2, None, {}), [12, 9])
        got_cnt = svc._encode_prompt_cached(msgs2, None, {}, img_counts=(12, 9))
        self.assertEqual(list(got_cnt), ref_cnt)
        self.assertEqual(got_cnt.geni_str, ",".join(str(t) for t in ref_cnt))

        # Plain [IMG] literal inside user text stays literal while control [IMG] expands.
        msgs_lit = msgs + [{"role": "user", "content": "literal [IMG] here and [INST] too"}]
        ref_lit = svc._expand_images(svc.encode_prompt(msgs_lit, None, {}), [12])
        got_lit = svc._encode_prompt_cached(msgs_lit, None, {}, img_counts=(12,))
        self.assertEqual(list(got_lit), ref_lit)
        self.assertEqual(got_lit.geni_str, ",".join(str(t) for t in ref_lit))

    def test_cached_token_ids_mutations_drop_geni_str(self):
        c = CachedTokenIds([1, 2, 3], "1,2,3")
        self.assertEqual(c.geni_str, "1,2,3")
        self.assertFalse(hasattr(c + [4], "geni_str"))
        self.assertFalse(hasattr(c[:2], "geni_str"))
        self.assertFalse(hasattr([*c, 4], "geni_str"))

    def test_eviction_and_crossed_cuts_and_special_straddle(self):
        tok = _CountingTokenizer()
        cache = PromptPrefixCache(max_entries=2)
        # Crossed plain span bypasses segment splitting
        p = "hello [INST] world"
        got = cache.encode(tok, p, plain=[(4, 14)], cuts=[8])
        ref = tok.encode(p, parse_special=True, plain=[(4, 14)], cuts=[8])
        self.assertEqual(list(got), ref)
        self.assertEqual(got.geni_str, ",".join(str(t) for t in ref))

        # Special literal straddling a cut bypasses segment splitting
        got_s = cache.encode(tok, p, plain=[], cuts=[8])
        ref_s = tok.encode(p, parse_special=True, plain=[], cuts=[8])
        self.assertEqual(list(got_s), ref_s)
        self.assertEqual(got_s.geni_str, ",".join(str(t) for t in ref_s))

        # Eviction past max_entries=2
        for k in range(5):
            txt = f"<s>branch-{k}"
            r = cache.encode(tok, txt, plain=[], cuts=[3])
            self.assertEqual(list(r), tok.encode(txt, parse_special=True, cuts=[3]))
        self.assertLessEqual(len(cache._entries), 2)

        # tail_ids appended cleanly without duplicating entry
        t1 = cache.encode(tok, "<s>abc", plain=[], cuts=[3], tail_ids=(99, 100))
        n_before = len(cache._entries)
        t2 = cache.encode(tok, "<s>abc", plain=[], cuts=[3], tail_ids=(101,))
        self.assertEqual(len(cache._entries), n_before)
        self.assertEqual(list(t1)[-2:], [99, 100])
        self.assertEqual(list(t2)[-1:], [101])
        self.assertEqual(t2.geni_str, ",".join(str(t) for t in t2))

    def test_vision_raw_keys_lru_512_and_data_uri_cache(self):
        rk = {f"k{i}": f"n{i}" for i in range(600)}
        trim_raw_keys(rk)
        self.assertEqual(len(rk), 512)
        self.assertNotIn("k0", rk)
        self.assertIn("k599", rk)

        try:
            from PIL import Image  # noqa: F401
        except ImportError:
            self.skipTest("Pillow unavailable")

        png_uri = _make_png_uri((255, 0, 0))
        webp_uri = _make_webp_uri((0, 0, 255))
        dv = _DummyVision()
        from serve.engine.image_source import load_image
        raw1, h1 = read_cached_raw(dv, png_uri, None, load_image)
        raw2, h2 = read_cached_raw(dv, png_uri, None, load_image)
        self.assertIs(raw1, raw2)
        self.assertEqual(h1, h2)
        # WebP normalized once, then cached in raw_keys
        loads = 0

        def counting_load(src, allowed):
            nonlocal loads
            loads += 1
            return load_image(src, allowed)

        w1, wh1 = read_cached_raw(dv, webp_uri, None, counting_load)
        self.assertEqual(loads, 1)
        d1 = dv.normalize(w1)
        self.assertEqual(dv.normalize_calls, 1)
        w2, wh2 = read_cached_raw(dv, webp_uri, None, counting_load)
        self.assertEqual(loads, 1)  # served from DataUriHashCache
        self.assertIs(w1, w2)
        self.assertEqual(wh1, wh2)
        self.assertEqual(d1[:8], b"\x89PNG\r\n\x1a\n")
        dv._hash_local = threading.local()
        with image_memo(dv):
            note_image_keys(dv, w1, wh1, "converted")
            self.assertEqual(image_keys(dv, w1), (wh1, "converted"))
        self.assertEqual(image_keys(dv, w1), (wh1, None))

    def test_shorter_cut_aligned_prefix_does_not_leak_suffix(self):
        tok = _CountingTokenizer()
        cache = PromptPrefixCache(max_entries=8)
        # Exact minimal repro: short -> longer with cut -> short again
        r1 = cache.encode(tok, "HELLO", plain=(), cuts=())
        r2 = cache.encode(tok, "HELLO|SECRET", plain=(), cuts=(5,))
        r3 = cache.encode(tok, "HELLO", plain=(), cuts=())
        r3_tail = cache.encode(tok, "HELLO", plain=(), cuts=(), tail_ids=(99,))
        self.assertEqual(list(r1), tok.encode("HELLO", parse_special=True))
        self.assertEqual(list(r2), tok.encode("HELLO|SECRET", parse_special=True, cuts=(5,)))
        self.assertEqual(list(r3), list(r1))
        self.assertEqual(r3.geni_str, ",".join(str(t) for t in r1))
        self.assertEqual(list(r3_tail), list(r1) + [99])
        self.assertEqual(r3_tail.geni_str, ",".join(str(t) for t in list(r1) + [99]))

        # Live smoke repro: png_turn1 -> png_turn2 -> webp_turn1 with image expansion
        svc, _ = self._service()
        turn1_png = [{"role": "user", "content": [
            {"type": "image", "source": "data:image/png;base64,AAAA"},
            {"type": "text", "text": "Describe the image."},
        ]}]
        turn2_png = turn1_png + [
            {"role": "assistant", "content": "A red circle; CODE 7391."},
            {"role": "user", "content": "Confirm CODE and reply ECHO."},
        ]
        turn1_webp = [{"role": "user", "content": [
            {"type": "image", "source": "data:image/webp;base64,BBBB"},
            {"type": "text", "text": "Describe the image."},
        ]}]
        ref1 = svc._expand_images(svc.encode_prompt(turn1_png, None, {}), [12])
        ref2 = svc._expand_images(svc.encode_prompt(turn2_png, None, {}), [12])
        got1 = svc._encode_prompt_cached(turn1_png, None, {}, img_counts=(12,))
        got2 = svc._encode_prompt_cached(turn2_png, None, {}, img_counts=(12,))
        got_webp = svc._encode_prompt_cached(turn1_webp, None, {}, img_counts=(12,))
        self.assertEqual(list(got1), ref1)
        self.assertEqual(list(got2), ref2)
        self.assertEqual(list(got_webp), ref1)
        self.assertEqual(got_webp.geni_str, ",".join(str(t) for t in ref1))
        self.assertLess(len(got_webp), len(got2))

    def test_img_counts_mismatch_and_multi_entry_and_empty_and_raw_prev(self):
        tok = _CountingTokenizer()
        pad = tok.specials["[IMG]"]
        start = tok.specials["[INST]"]
        img_spec = (pad, start, (901, 902))

        def expand_fn(p, cnt):
            return [p] * cnt

        def refuse_fn(msg):
            raise ValueError(msg)

        cache = PromptPrefixCache(max_entries=8)
        # Exact hit with wrong img_counts (too many or too few) must still refuse.
        ok = cache.encode(tok, "[INST][IMG]hi", plain=(), cuts=(),
                          img_counts=(4,), img_spec=img_spec, expand_fn=expand_fn, refuse_fn=refuse_fn)
        self.assertEqual(ok.count(pad), 4)
        with self.assertRaises(ValueError):
            cache.encode(tok, "[INST][IMG]hi", plain=(), cuts=(),
                         img_counts=(4, 2), img_spec=img_spec, expand_fn=expand_fn, refuse_fn=refuse_fn)
        with self.assertRaises(ValueError):
            cache.encode(tok, "[INST][IMG]hi", plain=(), cuts=(),
                         img_counts=(), img_spec=img_spec, expand_fn=expand_fn, refuse_fn=refuse_fn)

        # Longer entry with second image; shorter exact prefix with extra img_count must refuse; right count must slice cleanly.
        cache.encode(tok, "[INST][IMG]hi|[INST][IMG]sec", plain=(), cuts=(13,),
                     img_counts=(4, 3), img_spec=img_spec, expand_fn=expand_fn, refuse_fn=refuse_fn)
        with self.assertRaises(ValueError):
            cache.encode(tok, "[INST][IMG]hi", plain=(), cuts=(),
                         img_counts=(4, 3), img_spec=img_spec, expand_fn=expand_fn, refuse_fn=refuse_fn)
        sliced = cache.encode(tok, "[INST][IMG]hi", plain=(), cuts=(),
                              img_counts=(4,), img_spec=img_spec, expand_fn=expand_fn, refuse_fn=refuse_fn)
        self.assertEqual(list(sliced), list(ok))
        self.assertEqual(sliced.geni_str, ok.geni_str)

        # Empty prompt with and without tail_ids, before and after non-empty entries.
        e0 = cache.encode(tok, "", plain=(), cuts=())
        self.assertEqual(list(e0), [])
        self.assertEqual(e0.geni_str, "")
        e0t = cache.encode(tok, "", plain=(), cuts=(), tail_ids=(77, 88))
        self.assertEqual(list(e0t), [77, 88])
        self.assertEqual(e0t.geni_str, "77,88")
        cache.encode(tok, "NONEMPTY", plain=(), cuts=())
        e0_again = cache.encode(tok, "", plain=(), cuts=())
        self.assertEqual(list(e0_again), [])
        self.assertEqual(e0_again.geni_str, "")

        # Raw prev_tok parity across a cut when count == 0 leaves seg_exp empty:
        # [INST][IMG] | [IMG]tail -> second [IMG] follows raw [IMG], not [INST], so it stays literal.
        p_zero = "[INST][IMG][IMG]tail"
        got_z1 = cache.encode(tok, p_zero, plain=(), cuts=(11,),
                              img_counts=(0,), img_spec=img_spec, expand_fn=expand_fn, refuse_fn=refuse_fn)
        got_z2 = cache.encode(tok, p_zero + "|more", plain=(), cuts=(11, 20),
                              img_counts=(0,), img_spec=img_spec, expand_fn=expand_fn, refuse_fn=refuse_fn)
        self.assertEqual(list(got_z1), [start, 901, 902, *b"tail"])
        self.assertEqual(got_z1.geni_str, ",".join(str(t) for t in got_z1))
        self.assertEqual(list(got_z2), [start, 901, 902, *b"tail|more"])
        self.assertEqual(got_z2.geni_str, ",".join(str(t) for t in got_z2))

        # Out-of-range plain span end is clamped instead of dropped.
        p_plain = "ab[INST]cd"
        got_pl = cache.encode(tok, p_plain, plain=[(0, 999)], cuts=())
        ref_pl = tok.encode(p_plain, parse_special=True, plain=[(0, 999)], cuts=())
        self.assertEqual(list(got_pl), ref_pl)
        self.assertEqual(got_pl.geni_str, ",".join(str(t) for t in ref_pl))

        # Multi-entry order: newer longer prefix must not corrupt older exact match.
        c2 = PromptPrefixCache(max_entries=8)
        s_a = c2.encode(tok, "ALPHA", plain=(), cuts=())
        s_b = c2.encode(tok, "ALPHA|BETA", plain=(), cuts=(5,))
        s_a2 = c2.encode(tok, "ALPHA", plain=(), cuts=())
        self.assertEqual(list(s_a2), list(s_a))
        self.assertEqual(s_a2.geni_str, s_a.geni_str)
        self.assertNotEqual(list(s_a2), list(s_b))

    def test_randomized_equivalence_against_direct_encode(self):
        import random
        rng = random.Random(20261224)
        tok = _CountingTokenizer()
        pad = tok.specials["[IMG]"]
        start = tok.specials["[INST]"]
        img_spec = (pad, start, (910, 911))

        def expand_fn(p, cnt):
            return [p] * cnt

        def refuse_fn(msg):
            raise ValueError(msg)

        def ref_encode(prompt, plain, cuts, tail_ids, img_counts, use_img):
            raw = tok.encode(prompt, parse_special=True, plain=plain, cuts=cuts)
            if use_img:
                out, k = [], 0
                for j, t in enumerate(raw):
                    if t == pad and (j > 0 and raw[j - 1] == start):
                        if k == len(img_counts):
                            raise ValueError("mismatch")
                        out.extend(expand_fn(pad, img_counts[k]))
                        k += 1
                    elif t == pad:
                        out.extend((910, 911))
                    else:
                        out.append(t)
                if k != len(img_counts):
                    raise ValueError("mismatch")
                raw = out
            return raw + list(tail_ids)

        pieces = ["abc", "xy", "[INST]", "[/INST]", "[IMG]", "[INST][IMG]", "|", ""]
        cache = PromptPrefixCache(max_entries=6)
        history: list[tuple[str, list[tuple[int, int]], list[int]]] = []
        for _ in range(250):
            if history and rng.random() < 0.65:
                base_p, base_pl, base_cuts = rng.choice(history)
                if rng.random() < 0.4 and base_cuts:
                    cut = rng.choice(base_cuts)
                    prompt = base_p[:cut]
                    plain = [s for s in base_pl if s[1] <= cut]
                    cuts = [c for c in base_cuts if c < cut]
                else:
                    prompt = base_p
                    plain = list(base_pl)
                    cuts = list(base_cuts)
                    for _ in range(rng.randint(0, 3)):
                        if prompt:
                            cuts.append(len(prompt))
                        seg = rng.choice(pieces)
                        a = len(prompt)
                        prompt += seg
                        if seg and rng.random() < 0.25:
                            plain.append((a, len(prompt)))
            else:
                prompt, plain, cuts = "", [], []
                for _ in range(rng.randint(0, 5)):
                    if prompt and rng.random() < 0.7:
                        cuts.append(len(prompt))
                    seg = rng.choice(pieces)
                    a = len(prompt)
                    prompt += seg
                    if seg and rng.random() < 0.25:
                        plain.append((a, len(prompt)))
            if len(history) < 40:
                history.append((prompt, plain, cuts))
            tail_ids = tuple(rng.randint(1, 50) for _ in range(rng.randint(0, 2)))
            use_img = rng.random() < 0.6
            if use_img:
                raw_probe = tok.encode(prompt, parse_special=True, plain=plain, cuts=cuts)
                need = sum(1 for j, t in enumerate(raw_probe) if t == pad and j > 0 and raw_probe[j - 1] == start)
                if rng.random() < 0.15:
                    cnt = need + rng.choice([-1, 1])
                    img_counts = tuple(rng.randint(0, 4) for _ in range(max(0, cnt))) if cnt >= 0 else ()
                else:
                    img_counts = tuple(rng.randint(0, 4) for _ in range(need))
            else:
                img_counts = None

            ref_err = None
            try:
                expected = ref_encode(prompt, plain, cuts, tail_ids, img_counts or (), use_img)
            except ValueError:
                ref_err = True
                expected = None

            got_err = None
            try:
                got = cache.encode(
                    tok, prompt, plain=plain, cuts=cuts, tail_ids=tail_ids,
                    img_counts=img_counts, img_spec=(img_spec if use_img else None),
                    expand_fn=expand_fn, refuse_fn=refuse_fn,
                )
            except ValueError:
                got_err = True
                got = None

            self.assertEqual(got_err, ref_err, f"mismatch error for {prompt!r} cuts={cuts} plain={plain} counts={img_counts}")
            if not ref_err:
                self.assertEqual(list(got), expected, f"token mismatch for {prompt!r} cuts={cuts} plain={plain} counts={img_counts}")
                self.assertEqual(got.geni_str, ",".join(str(t) for t in expected))

    def test_tool_result_edit_and_data_uri_swap_and_eviction(self):
        svc, tok = self._service()
        base = [
            {"role": "system", "content": "System prompt " + ("s" * 500)},
            {"role": "user", "content": "Check status."},
            {"role": "assistant", "content": "Calling tool.", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "status", "arguments": {}}},
            ]},
            {"role": "tool", "tool_call_id": "c1", "content": "RESULT_ALPHA " + ("a" * 800)},
            {"role": "assistant", "content": "Done alpha."},
        ]
        edited = list(base)
        edited[3] = {"role": "tool", "tool_call_id": "c1", "content": "RESULT_BETA " + ("b" * 800)}
        ref_base = svc.encode_prompt(base, None, {})
        got_base = svc._encode_prompt_cached(base, None, {})
        self.assertEqual(list(got_base), ref_base)
        self.assertEqual(got_base.geni_str, ",".join(str(t) for t in ref_base))

        # Editing the tool result keeps earlier turns cached and yields exact edited tokens.
        ref_edit = svc.encode_prompt(edited, None, {})
        tok.chars_encoded = 0
        got_edit = svc._encode_prompt_cached(edited, None, {})
        self.assertEqual(list(got_edit), ref_edit)
        self.assertEqual(got_edit.geni_str, ",".join(str(t) for t in ref_edit))
        self.assertNotEqual(list(got_edit), list(got_base))
        self.assertLess(tok.chars_encoded, len(svc.render_text(edited, None, {})[0]))

        # DataUriHashCache: distinct URIs with same format never collide, and LRU evicts past max_entries.
        from serve.engine.media_file import DataUriHashCache
        uri_a = "data:image/png;base64," + base64.b64encode(b"IMG_A" * 10).decode("ascii")
        uri_b = "data:image/png;base64," + base64.b64encode(b"IMG_B" * 10).decode("ascii")
        dv = _DummyVision()
        ra, ha = read_cached_raw(dv, uri_a, None, lambda src, _a: base64.b64decode(src.split(",", 1)[1]))
        rb, hb = read_cached_raw(dv, uri_b, None, lambda src, _a: base64.b64decode(src.split(",", 1)[1]))
        self.assertNotEqual(ra, rb)
        self.assertNotEqual(ha, hb)
        uc = DataUriHashCache(max_entries=2, max_bytes=1024)
        uc.put("u1", b"1111", "h1")
        uc.put("u2", b"2222", "h2")
        self.assertIsNotNone(uc.get("u1"))  # touch u1 -> u2 becomes LRU
        uc.put("u3", b"3333", "h3")
        self.assertIsNone(uc.get("u2"))
        self.assertIsNotNone(uc.get("u1"))
        self.assertIsNotNone(uc.get("u3"))

    def test_concurrent_tokenizer_switch_does_not_publish_stale_entry(self):
        class _BlockingTok:
            def __init__(self, token: int, block_text: str | None = None,
                         entered: threading.Event | None = None,
                         release: threading.Event | None = None):
                self._token = token
                self._block_text = block_text
                self._entered = entered
                self._release = release

            def encode(self, text: str, parse_special: bool = True, plain=(), cuts=()) -> list[int]:
                if self._block_text is not None and text == self._block_text:
                    assert self._entered is not None and self._release is not None
                    self._entered.set()
                    assert self._release.wait(timeout=5.0), "encoder wait timed out"
                return [self._token]

        entered = threading.Event()
        release = threading.Event()
        tok_a = _BlockingTok(17, block_text="alpha", entered=entered, release=release)
        tok_b = _BlockingTok(33)
        cache = PromptPrefixCache(max_entries=8)
        out_a: list[CachedTokenIds] = []
        err_a: list[BaseException] = []

        def run_a():
            try:
                out_a.append(cache.encode(tok_a, "alpha", plain=(), cuts=()))
            except BaseException as exc:
                err_a.append(exc)

        t = threading.Thread(target=run_a)
        t.start()
        try:
            self.assertTrue(entered.wait(timeout=5.0))
            got_beta = cache.encode(tok_b, "beta", plain=(), cuts=())
            self.assertEqual(list(got_beta), [33])
            self.assertEqual(got_beta.geni_str, "33")
        finally:
            release.set()
            t.join(timeout=5.0)
        self.assertFalse(t.is_alive())
        self.assertEqual(err_a, [])
        self.assertEqual(list(out_a[0]), [17])
        self.assertEqual(out_a[0].geni_str, "17")

        got_alpha_b = cache.encode(tok_b, "alpha", plain=(), cuts=())
        self.assertEqual(list(got_alpha_b), [33])
        self.assertEqual(got_alpha_b.geni_str, "33")

    def test_concurrent_clear_does_not_repopulate_cleared_cache(self):
        class _BlockingTok:
            def __init__(self, token: int, block: bool = False,
                         entered: threading.Event | None = None,
                         release: threading.Event | None = None):
                self._token = token
                self._block = block
                self._entered = entered
                self._release = release

            def encode(self, text: str, parse_special: bool = True, plain=(), cuts=()) -> list[int]:
                if self._block:
                    assert self._entered is not None and self._release is not None
                    self._entered.set()
                    assert self._release.wait(timeout=5.0), "encoder wait timed out"
                return [self._token]

        entered = threading.Event()
        release = threading.Event()
        tok_a = _BlockingTok(17, block=True, entered=entered, release=release)
        cache = PromptPrefixCache(max_entries=8)
        out_a: list[CachedTokenIds] = []
        err_a: list[BaseException] = []

        def run_a():
            try:
                out_a.append(cache.encode(tok_a, "alpha", plain=(), cuts=()))
            except BaseException as exc:
                err_a.append(exc)

        t = threading.Thread(target=run_a)
        t.start()
        try:
            self.assertTrue(entered.wait(timeout=5.0))
            cache.clear()
        finally:
            release.set()
            t.join(timeout=5.0)
        self.assertFalse(t.is_alive())
        self.assertEqual(err_a, [])
        self.assertEqual(list(out_a[0]), [17])
        self.assertEqual(out_a[0].geni_str, "17")
        self.assertEqual(len(cache._entries), 0)

        tok_a2 = _BlockingTok(44)
        got_after = cache.encode(tok_a2, "alpha", plain=(), cuts=())
        self.assertEqual(list(got_after), [44])
        self.assertEqual(got_after.geni_str, "44")

    def test_data_uri_hash_cache_accounts_for_uri_string_bytes(self):
        from serve.engine.media_file import DataUriHashCache
        uc = DataUriHashCache(max_entries=16, max_bytes=120)
        # Each key is 50 UTF-8 bytes and raw is 20 bytes -> 70 bytes per entry (fits 1, evicts on 2nd).
        u1 = "data:image/png;base64," + ("A" * 28)
        u2 = "data:image/png;base64," + ("B" * 28)
        self.assertEqual(len(u1.encode("utf-8")), 50)
        uc.put(u1, b"x" * 20, "h1")
        self.assertEqual(uc._bytes, 70)
        uc.put(u2, b"y" * 20, "h2")
        self.assertIsNone(uc.get(u1))
        self.assertIsNotNone(uc.get(u2))
        self.assertEqual(uc._bytes, 70)
        # Entry whose combined UTF-8 URI + raw exceeds max_bytes is skipped without evicting u2.
        u_big = "data:image/png;base64," + ("C" * 120)
        uc.put(u_big, b"z", "h3")
        self.assertIsNone(uc.get(u_big))
        self.assertIsNotNone(uc.get(u2))
        self.assertEqual(uc._bytes, 70)

    def test_data_uri_hash_cache_counts_multibyte_keys_at_limit(self):
        from serve.engine.media_file import DataUriHashCache
        source = "data:,é"
        raw = b"\xc3\xa9"
        size = len(source.encode("utf-8")) + len(raw)
        for limit in (size - 1, size):
            with self.subTest(limit=limit):
                cache = DataUriHashCache(max_bytes=limit)
                cache.put(source, raw, "key")
                self.assertEqual(cache.get(source), (raw, "key") if limit == size else None)

    def test_prefix_bound_helpers_edge_cases(self):
        self.assertEqual(_common_prefix_len("", "", 0), 0)
        self.assertEqual(_common_prefix_len("abc", "abc", 3), 3)
        self.assertEqual(_common_prefix_len("abc", "abcdef", 3), 3)
        self.assertEqual(_common_prefix_len("abcdef", "abc", 3), 3)
        self.assertEqual(_common_prefix_len("abcX", "abcY", 3), 3)
        self.assertEqual(_common_prefix_len("abc", "abd", 3), 2)
        self.assertEqual(_common_prefix_len("xbc", "abc", 3), 0)
        long_a = ("a" * 300) + "X" + ("b" * 700)
        long_b = ("a" * 300) + "Y" + ("b" * 700)
        self.assertEqual(_common_prefix_len(long_a, long_b, len(long_a)), 300)
        self.assertEqual(_common_prefix_len(long_a, long_a, len(long_a)), len(long_a))
        self.assertEqual(_common_prefix_len(long_a, long_a + "z", len(long_a)), len(long_a))
        for pos in (0, 1, 255, 256, 257, 767, 768, 769):
            sa = ("a" * pos) + "X" + ("b" * 50)
            sb = ("a" * pos) + "Y" + ("b" * 50)
            self.assertEqual(_common_prefix_len(sa, sb, len(sa)), pos)

        # _plain_prefix_limit matches cut_pos filtering even with overlapping spans.
        self.assertEqual(_plain_prefix_limit(((0, 5), (6, 10)), ((0, 5), (6, 10)), 10), 11)
        self.assertEqual(_plain_prefix_limit(((0, 5), (6, 10)), ((0, 5), (6, 12)), 12), 10)
        self.assertEqual(_plain_prefix_limit(((0, 5), (6, 10)), ((0, 5), (5, 10)), 10), 10)
        self.assertEqual(_plain_prefix_limit(((0, 5), (6, 10)), ((0, 5), (6, 10), (10, 15)), 15), 15)
        self.assertEqual(_plain_prefix_limit(((0, 10), (2, 5)), ((0, 10), (2, 6)), 10), 5)
        # Conservative safe bound when a matching shorter span follows a differing longer span.
        self.assertEqual(_plain_prefix_limit(((0, 10), (1, 12), (2, 4)), ((0, 10), (1, 13), (2, 4)), 13), 4)

        self.assertEqual(_first_diff_idx((1, 2, 3), (1, 2, 3)), 3)
        self.assertEqual(_first_diff_idx((1, 2), (1, 2, 3)), 2)
        self.assertEqual(_first_diff_idx((1, 2, 3), (1, 2)), 2)
        self.assertEqual(_first_diff_idx((1, 9, 3), (1, 2, 3)), 1)
        self.assertEqual(_first_diff_idx((9,), (1,)), 0)

        self.assertEqual(_cuts_prefix_limit((3, 7, 15), (3, 7, 15), 20), 20)
        self.assertEqual(_cuts_prefix_limit((3, 7, 15), (3, 7, 10, 15), 20), 10)
        self.assertEqual(_cuts_prefix_limit((3, 7), (3, 7, 10), 20), 10)
        self.assertEqual(_cuts_prefix_limit((3, 7, 10), (3, 7), 20), 10)
        self.assertEqual(_cuts_prefix_limit((), (5,), 10), 5)
        self.assertEqual(_cuts_prefix_limit((3, 7, 15), (3, 7, 10, 15), 6), 6)

        self.assertEqual(_norm_cuts([2, 5, 8], 10), (2, 5, 8))
        self.assertEqual(_norm_cuts([8, 2, 5, 5, 0, 10, -1], 10), (2, 5, 8))
        self.assertEqual(_norm_plain([(0, 3), (5, 8)], 10), ((0, 3), (5, 8)))
        self.assertEqual(_norm_plain([(5, 12), (-2, 3), (4, 4)], 10), ((0, 3), (5, 10)))

        # Coarse selection keeps all cuts when <= 8, else spaces by 16384 plus last 6 cuts.
        few = (10, 20, 30, 40, 50, 60, 70, 80)
        self.assertEqual(_select_suffix_cuts(few, 0, 100), list(few))
        many = tuple(range(1000, 60000, 1000))
        picked = _select_suffix_cuts(many, 0, 61000)
        self.assertEqual(picked[-6:], list(many[-6:]))
        self.assertLessEqual(len(picked), 12)
        self.assertEqual(picked, sorted(set(picked)))

        # _thin_bounds caps checkpoints at _MAX_BOUNDS while keeping 0, end, last 6, and aligned indices.
        n_b = 70
        b_full = tuple(i * 10 for i in range(n_b))
        t_ends = [i * 2 for i in range(1, n_b)]
        i_ends = [i for i in range(1, n_b)]
        g_ends = [i * 5 for i in range(1, n_b)]
        l_raw = [i * 100 for i in range(1, n_b)]
        tb, tt, ti, tg, tl = _thin_bounds(b_full, t_ends, i_ends, g_ends, l_raw)
        self.assertEqual(len(tb), _MAX_BOUNDS)
        self.assertEqual(tb[0], 0)
        self.assertEqual(tb[-1], b_full[-1])
        self.assertEqual(tb[-7:-1], b_full[-7:-1])
        for k, b in enumerate(tb[1:]):
            orig_i = b // 10
            self.assertEqual(tt[k], orig_i * 2)
            self.assertEqual(ti[k], orig_i)
            self.assertEqual(tg[k], orig_i * 5)
            self.assertEqual(tl[k], orig_i * 100)

        # _filter_clean_bounds drops cuts crossed by plain spans or special tokens.
        tok = _CountingTokenizer()
        pat, max_len = _special_info(tok)
        self.assertEqual(_filter_clean_bounds(pat, max_len, "hello [INST] world", ((0, 3),), [3, 8, 12]), [3, 12])
        self.assertEqual(_filter_clean_bounds(pat, max_len, "hello world!!!!!!", ((2, 10),), [5, 10, 12]), [10, 12])


if __name__ == "__main__":
    unittest.main()
