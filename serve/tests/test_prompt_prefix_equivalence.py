from __future__ import annotations

import unittest

from serve.models.mistral5 import Mistral5Template
from serve.prompt_prefix_cache import (
    _MAX_BOUNDS,
    PromptPrefixCache,
    _norm_cuts,
    _norm_plain,
)
from serve.tests.test_prompt_prefix_cache import _CountingTokenizer
from serve.util.text import ByteTokenizer


class PrefixEquivalence(unittest.TestCase):
    def test_coarse_cache_fuzz_with_cut_aware_tokenizer_and_thinning(self):
        import random

        class _CutAwareTokenizer(_CountingTokenizer):
            """Splits on cuts before matching special tokens inside each segment."""

            def encode(self, text: str, parse_special: bool = False, plain=(), cuts=()) -> list[int]:
                self.chars_encoded += len(text)
                if not parse_special:
                    return list(text.encode("utf-8"))
                n = len(text)
                cs = sorted({c for c in cuts if 0 < c < n})
                pl = sorted((max(0, a), min(n, b)) for a, b in plain if max(0, a) < min(n, b))
                bs = [0, *cs, n]
                out: list[int] = []
                for j in range(len(bs) - 1):
                    b0, b1 = bs[j], bs[j + 1]
                    seg = text[b0:b1]
                    # Relative plain spans clipped to this segment.
                    sp = [(max(0, a - b0), min(b1 - b0, b - b0)) for a, b in pl if a < b1 and b > b0]
                    out.extend(super().encode(seg, parse_special=True, plain=sp))
                return out

        tok = _CutAwareTokenizer()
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

        rng = random.Random(20261225)
        pieces = ["abc", "xy", "[INST]", "[/INST]", "[IN", "ST]", "[IMG]", "[INST][IMG]", "|", ""]
        cache = PromptPrefixCache(max_entries=6)
        history: list[tuple[str, list[tuple[int, int]], list[int]]] = []
        for step in range(600):
            if history and rng.random() < 0.7:
                base_p, base_pl, base_cuts = rng.choice(history)
                mode = rng.random()
                if mode < 0.25 and base_cuts:
                    # Shorter prefix cut.
                    cut = rng.choice(base_cuts)
                    prompt = base_p[:cut]
                    plain = [s for s in base_pl if s[1] <= cut]
                    cuts = [c for c in base_cuts if c < cut]
                elif mode < 0.45:
                    # Same prompt with mutated interior cuts (must not falsely reuse).
                    prompt = base_p
                    plain = list(base_pl)
                    cuts = list(base_cuts)
                    if cuts and rng.random() < 0.5:
                        cuts.pop(rng.randrange(len(cuts)))
                    if len(prompt) > 2:
                        cuts.append(rng.randint(1, len(prompt) - 1))
                elif mode < 0.6:
                    # Exact replay with possible tail_ids.
                    prompt, plain, cuts = base_p, list(base_pl), list(base_cuts)
                else:
                    # Append new segments.
                    prompt, plain, cuts = base_p, list(base_pl), list(base_cuts)
                    for _ in range(rng.randint(1, 4)):
                        if prompt:
                            cuts.append(len(prompt))
                        seg = rng.choice(pieces)
                        a = len(prompt)
                        prompt += seg
                        if seg and rng.random() < 0.3:
                            plain.append((a, len(prompt)))
            else:
                prompt, plain, cuts = "", [], []
                for _ in range(rng.randint(0, 14)):
                    if prompt and rng.random() < 0.8:
                        cuts.append(len(prompt))
                    seg = rng.choice(pieces)
                    a = len(prompt)
                    prompt += seg
                    if seg and rng.random() < 0.3:
                        plain.append((a, len(prompt)))
                # Occasionally add a plain span crossing an interior cut or a special token straddle.
                if len(prompt) > 4 and rng.random() < 0.2:
                    a = rng.randint(0, len(prompt) - 2)
                    b = rng.randint(a + 1, len(prompt))
                    plain.append((a, b))
            if len(history) < 60:
                history.append((prompt, plain, cuts))
            tail_ids = tuple(rng.randint(1, 50) for _ in range(rng.randint(0, 2)))
            use_img = rng.random() < 0.5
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

            self.assertEqual(got_err, ref_err, f"step={step} error mismatch for {prompt!r} cuts={cuts} plain={plain} counts={img_counts}")
            if not ref_err:
                self.assertEqual(list(got), expected, f"step={step} token mismatch for {prompt!r} cuts={cuts} plain={plain} counts={img_counts}")
                self.assertEqual(got.geni_str, ",".join(map(str, expected)))

        # Verify long growing conversation caps stored checkpoints at _MAX_BOUNDS.
        grow_cache = PromptPrefixCache(max_entries=4)
        gp, gc = "", []
        for i in range(60):
            if gp:
                gc.append(len(gp))
            gp += f"turn-{i}|"
            r = grow_cache.encode(tok, gp, plain=(), cuts=gc)
            exp = tok.encode(gp, parse_special=True, cuts=gc)
            self.assertEqual(list(r), exp)
            self.assertEqual(r.geni_str, ",".join(map(str, exp)))
        newest = next(reversed(grow_cache._entries.values()))
        self.assertLessEqual(len(newest.bounds), _MAX_BOUNDS)

    def test_interleaved_text_chats_exact_and_mixed_history(self):
        from serve.models.qwen4 import Qwen4Template

        class _FastByteTok(ByteTokenizer):
            def encode(self, text: str, parse_special: bool = False, plain=(), cuts=()) -> list[int]:
                return list(text.encode("utf-8"))

        def make_chats(tmpl, n_prior: int, start_idx: int, n_chats: int = 8, diverge: str = "start"):
            q = "What is the status of module X? "  # 32 chars
            a = "Module X is running cleanly right now"  # 37 chars
            out = []
            for c in range(start_idx, start_idx + n_chats):
                if diverge == "start":
                    sys_msg = f"You are assistant {c:02d} helping with engineering tasks in this workspace."
                else:
                    sys_msg = "You are assistant 00 helping with engineering tasks in this workspace."
                msgs = [{"role": "system", "content": sys_msg}]
                for t in range(n_prior):
                    qt = q * 8
                    if diverge == "mid" and t == n_prior // 2:
                        qt = f"Q{c:02d}" + qt[3:]
                    elif diverge == "end" and t == n_prior - 1:
                        qt = f"Q{c:02d}" + qt[3:]
                    msgs.append({"role": "user", "content": qt})
                    msgs.append({"role": "assistant", "content": a * 8})
                msgs.append({"role": "user", "content": "Short final question?"})
                out.append(tmpl.render_spans(msgs, enable_thinking=False))
            return out

        tok = _FastByteTok()
        for tmpl in (Qwen4Template(), Mistral5Template()):
            for n_prior in (16, 64):
                warm = make_chats(tmpl, n_prior, 0, 8, "start")
                diff = make_chats(tmpl, n_prior, 8, 8, "start")
                mixed = [warm[i // 2] if i % 2 == 0 else diff[i // 2] for i in range(8)]
                cache = PromptPrefixCache(max_entries=8)
                for p, pl, cu in warm:
                    got = cache.encode(tok, p, pl, cu)
                    ref = tok.encode(p, parse_special=True, plain=pl, cuts=cu)
                    self.assertEqual(list(got), ref)
                    self.assertEqual(got.geni_str, ",".join(map(str, ref)))
                for p, pl, cu in diff:
                    got = cache.encode(tok, p, pl, cu)
                    ref = tok.encode(p, parse_special=True, plain=pl, cuts=cu)
                    self.assertEqual(list(got), ref)
                    self.assertEqual(got.geni_str, ",".join(map(str, ref)))
                # Exact-hit replay in insertion order hits the fast path for all 8 entries.
                cache_hit = PromptPrefixCache(max_entries=8)
                for p, pl, cu in warm:
                    cache_hit.encode(tok, p, pl, cu)
                hits_before = cache_hit.hits
                for p, pl, cu in warm:
                    got = cache_hit.encode(tok, p, pl, cu)
                    ref = tok.encode(p, parse_special=True, plain=pl, cuts=cu)
                    self.assertEqual(list(got), ref)
                    self.assertEqual(got.geni_str, ",".join(map(str, ref)))
                self.assertEqual(cache_hit.hits - hits_before, 8)
                # Mixed-history control alternating exact hits and early-diverging chats.
                cache_mix = PromptPrefixCache(max_entries=8)
                for p, pl, cu in warm:
                    cache_mix.encode(tok, p, pl, cu)
                for p, pl, cu in mixed:
                    got = cache_mix.encode(tok, p, pl, cu)
                    ref = tok.encode(p, parse_special=True, plain=pl, cuts=cu)
                    self.assertEqual(list(got), ref)
                    self.assertEqual(got.geni_str, ",".join(map(str, ref)))

            # Mid and end divergence with shared system prefix must preserve exact tokens.
            for div in ("mid", "end"):
                warm = make_chats(tmpl, 16, 0, 4, div)
                diff = make_chats(tmpl, 16, 4, 4, div)
                cache = PromptPrefixCache(max_entries=8)
                for p, pl, cu in warm + diff:
                    got = cache.encode(tok, p, pl, cu)
                    ref = tok.encode(p, parse_special=True, plain=pl, cuts=cu)
                    self.assertEqual(list(got), ref)
                    self.assertEqual(got.geni_str, ",".join(map(str, ref)))

        # 128-turn Qwen4 chats keep coarse checkpoints bounded and lookup fast.
        import time
        warm_128 = make_chats(Qwen4Template(), 128, 0, 8, "start")
        diff_128 = make_chats(Qwen4Template(), 128, 8, 8, "start")
        cache_128 = PromptPrefixCache(max_entries=8)
        for p, pl, cu in warm_128:
            cache_128.encode(tok, p, pl, cu)
        self.assertLessEqual(len(next(reversed(cache_128._entries.values())).bounds), 16)
        t0 = time.perf_counter()
        for p, pl, cu in diff_128:
            plen = len(p)
            plain_t = _norm_plain(pl, plen)
            cuts_t = _norm_cuts(cu, plen)
            cache_128._find_best_prefix(tok, p, plain_t, cuts_t, (), None)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertLess(elapsed_ms, 50.0, f"_find_best_prefix too slow for 8x128-turn chats: {elapsed_ms:.2f} ms")


if __name__ == "__main__":
    unittest.main()
