"""The thinking budget against the thinking mock engines."""
from __future__ import annotations

import contextlib
import io
import json
import sys
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))   # the real tokenizer
from serve.frontend import ChatTemplate  # noqa: E402
from serve.engine.mock import MockEngine  # noqa: E402
from serve.handler import serve  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402
from serve.tests.test_server import CTX, ANSWER, ROOT  # noqa: E402


class ThinkingEngine(MockEngine):
    """Thinks THOUGHT, then answers; a prompt already ending its thinking gets the answer at once. Records prompts."""
    # 184 reasoning tokens (one per byte); its 92 are more than the loop watch takes for a repeated passage
    THOUGHT = "Let me think step by step about two plus two. Two and two are four, so the answer is clear. " * 2
    ANSWER = "The answer is 4."
    end_in_thought = False      # the turn ends inside the thinking (the end token right after THOUGHT)

    def __init__(self, tok):
        super().__init__(tok, "x", max_context=CTX)
        self.prompts = []
        self.caps = []          # each pass's max_new

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
        self.prompts.append(list(ids))
        self.caps.append(max_new)
        text = self.tok.decode(ids)
        if text.endswith("</think>\n\n"):
            text = self.ANSWER
        else:   # a pass that continues an earlier one picks up where its prompt ends
            full = self.THOUGHT + ("" if self.end_in_thought else "</think>\n\n" + self.ANSWER)
            said = text.split("<think>\n")[-1] if "<think>\n" in text else ""
            text = full[len(said):] if full.startswith(said) else full
        for t in (self.tok.encode(text) + self.tok.encode("<|im_end|>", parse_special=True))[:max_new]:
            if cancel.is_set():
                return
            yield t


class CachingThinkingEngine(ThinkingEngine):
    """Each pass ends with a DONE-like `last`: a cache holding FIRST tokens, and what the pass's prompt shares with
    the previous pass's stream (a continued request finds its own prompt and tokens there)."""
    FIRST = 3

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
        reused = self.FIRST if not self.prompts else len(self.prompts[-1])
        n = 0
        try:
            for t in super().generate(ids, max_new, sampling, cancel, embeddings):
                n += 1
                yield t
        finally:
            self.last = {"generated": n, "prompt_tokens": len(ids), "prompt_ms": 40.0, "decode_ms": 20.0 * n,
                         "finish": "stop", "reused": min(reused, len(ids)), "hits": 9, "lookups": 10}


class TimedThinkingEngine(CachingThinkingEngine):
    """CachingThinkingEngine with the engine's read times: the first pass reads the prompt (READ ms), a later pass
    only the few tokens that continue the reply (CONTINUE ms)."""
    READ, CONTINUE = 1000.0, 5.0

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
        first = not self.prompts
        try:
            yield from super().generate(ids, max_new, sampling, cancel, embeddings)
        finally:
            self.last = dict(self.last, prompt_ms=self.READ if first else self.CONTINUE)


class ThinkingBudget(unittest.TestCase):
    """reasoning_budget_tokens: at the budget the thinking is wrapped up and the model answers."""

    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = ThinkingEngine(self.tok)
        self.svc = Service(self.engine, self.tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def post(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(), headers={
            "Content-Type": "application/json", "anthropic-version": "2023-06-01"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                raw = r.read().decode()
                return r.status, (json.loads(raw) if not body.get("stream") else raw)
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def openai(self, **extra):
        return self.post("/v1/chat/completions", {"model": "basalt", "messages": [{"role": "user", "content": "2+2?"}],
                                                  "max_tokens": 600, **extra})

    def test_off_by_default(self):
        code, b = self.openai()
        self.assertEqual(code, 200, b)
        msg = b["choices"][0]["message"]
        self.assertEqual((msg["reasoning_content"], msg["content"]), (ThinkingEngine.THOUGHT, ThinkingEngine.ANSWER))
        self.assert_one_reply()

    def assert_one_reply(self):
        """Every pass after the first (the first stops at the thinking budget) extends the one before with exactly what
        it wrote: nothing inserted, so the reply is the one a single pass gives."""
        from serve.service_core import REASONING_CLOSE
        ps = self.engine.prompts
        for a, b in zip(ps, ps[1:]):
            said = self.tok.decode(b[len(a):])
            self.assertEqual(b[:len(a)], a)
            self.assertNotIn(REASONING_CLOSE, said)          # the server closed nothing

    def test_cached_tokens_of_a_wrapped_up_request_come_from_its_first_pass(self):
        self.engine = CachingThinkingEngine(self.tok)
        self.svc.engine = self.engine
        code, b = self.openai(reasoning_budget_tokens=20)
        self.assertEqual(code, 200, b)
        self.assertEqual(len(self.engine.prompts), 2)               # the second pass extends the first
        self.assertEqual(b["usage"]["prompt_tokens_details"]["cached_tokens"], CachingThinkingEngine.FIRST)
        self.assertEqual(b["timings"]["cache_n"], CachingThinkingEngine.FIRST)
        self.assertEqual(b["timings"]["prompt_n"] + b["timings"]["cache_n"], b["usage"]["prompt_tokens"])

    def test_prompt_time_of_a_wrapped_up_request_comes_from_its_first_pass(self):
        """The prompt is read in the first pass; a later pass's read time, beside the whole prompt, gave a rate
        hundreds of times too high."""
        self.engine = TimedThinkingEngine(self.tok)
        self.svc.engine = self.engine
        code, b = self.openai(reasoning_budget_tokens=20)
        self.assertEqual(code, 200, b)
        self.assertEqual(len(self.engine.prompts), 2)
        t = b["timings"]
        self.assertEqual(t["prompt_ms"], TimedThinkingEngine.READ)
        self.assertAlmostEqual(t["prompt_per_second"], t["prompt_n"] / (TimedThinkingEngine.READ / 1000), places=1)
        self.assertEqual(self.svc.history[-1]["prompt_ms"], TimedThinkingEngine.READ)

    def test_one_request_line_for_both_budget_passes(self):
        from unittest import mock
        from serve.engine import process
        from serve.prompt import PromptText
        from serve.tests.test_protocol_facts import RequestLines

        engine = RequestLines._mem_batch_engine(continuous=True)
        counts = []

        def generate(ids, max_new, sampling, cancel, embeddings=None, session=None):
            if isinstance(ids, PromptText):
                ids, max_new = ids.resolve(max_new, engine.max_context)
            tokens = list(self.engine.generate(ids, max_new, sampling, cancel))
            counts.append(len(tokens))

            def send(cmd, **kw):
                if cmd.startswith("BGEN "):
                    slot = int(cmd.split()[1])
                    engine.lines.put(f"DONE 0 {len(ids)} 10.0 0.0 length 0 0 0 0 0 0 0 0.0 {len(ids)} 0 0")
                    engine.lines.put(f"BADM {slot} 2")
                    engine.slot_q[slot].put(f"BT {slot} " + " ".join(map(str, tokens)))
                    reason = "length" if len(tokens) == max_new else "stop"
                    engine.slot_q[slot].put(f"BDONE {slot} {len(tokens)} {reason} 50.0 0 0 1")

            engine._send = send
            yield from engine._generate_batched(ids, {"handle": 1, "gen": 1}, len(ids), max_new, {}, cancel,
                                                 None, None, None)

        engine.generate = generate
        self.svc.engine = engine
        out = io.StringIO()
        with mock.patch.object(process, "REQUEST_LINES", True), contextlib.redirect_stdout(out):
            code, body = self.openai(reasoning_budget_tokens=20)
        self.assertEqual(code, 200, body)
        self.assertEqual(len(counts), 2)
        lines = [line for line in out.getvalue().splitlines() if line.startswith("[server] request ")]
        self.assertEqual(len(lines), 1)
        self.assertIn(f"prompt {body['usage']['prompt_tokens']} cached 0 output {sum(counts)} "
                      "prompt_read 20 ms total 120 ms", lines[0])

    def test_the_budget_wraps_up_the_thinking(self):
        from serve.service_core import REASONING_WRAP_UP
        code, b = self.openai(reasoning_budget_tokens=20)
        self.assertEqual(code, 200, b)
        msg = b["choices"][0]["message"]
        wrap = REASONING_WRAP_UP.split("</think>")[0]
        self.assertEqual(msg["reasoning_content"], ThinkingEngine.THOUGHT[:20] + wrap)
        self.assertEqual(msg["content"], ThinkingEngine.ANSWER)
        self.assertEqual(b["choices"][0]["finish_reason"], "stop")
        first, second = self.engine.prompts
        extra = self.tok.encode(REASONING_WRAP_UP, parse_special=True)
        self.assertEqual(second, first + self.tok.encode(ThinkingEngine.THOUGHT[:20]) + extra)   # a prefix + more
        self.assertEqual(b["usage"]["completion_tokens"], 20 + len(extra) + len(ThinkingEngine.ANSWER) + 1)
        self.assertEqual(b["usage"]["prompt_tokens"], len(first))

    def test_the_usage_names_a_wrap_up_the_server_made(self):
        """A budget or loop wrap-up is in the usage, never in the text; a thinking that ends on its own has none."""
        code, b = self.openai(reasoning_budget_tokens=20)
        self.assertEqual(code, 200, b)
        self.assertEqual(b["usage"]["completion_tokens_details"]["reasoning_wrap_up"], "budget")
        code, b = self.openai(reasoning_budget_tokens=len(ThinkingEngine.THOUGHT) + 5)
        self.assertNotIn("reasoning_wrap_up", b["usage"]["completion_tokens_details"])
        code, b = self.openai()
        self.assertNotIn("reasoning_wrap_up", b["usage"]["completion_tokens_details"])
        self.engine.THOUGHT = "Let me see. " + "0" * 400
        code, b = self.openai(max_tokens=2000)
        self.assertEqual(b["usage"]["completion_tokens_details"]["reasoning_wrap_up"], "loop")

    def test_the_wrap_up_is_in_the_streamed_usage_of_every_api(self):
        code, raw = self.openai(reasoning_budget_tokens=20, stream=True, stream_options={"include_usage": True})
        chunks = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: {")]
        usage = [c["usage"] for c in chunks if c.get("usage")]
        self.assertEqual([u["completion_tokens_details"]["reasoning_wrap_up"] for u in usage], ["budget"])
        code, b = self.post("/v1/responses", {"model": "basalt", "input": "2+2?", "max_output_tokens": 600,
                                              "reasoning_budget_tokens": 20})
        self.assertEqual(code, 200, b)
        self.assertEqual(b["usage"]["output_tokens_details"]["reasoning_wrap_up"], "budget")
        code, raw = self.post("/v1/responses", {"model": "basalt", "input": "2+2?", "max_output_tokens": 600,
                                                "reasoning_budget_tokens": 20, "stream": True})
        self.assertEqual(code, 200, raw)
        events = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: {")]
        done = [e for e in events if e.get("type") == "response.completed"][-1]
        self.assertEqual(done["response"]["usage"]["output_tokens_details"]["reasoning_wrap_up"], "budget")
        for stream in (False, True):
            with self.subTest(anthropic_stream=stream):
                code, b = self.post("/v1/messages", {"model": "basalt", "max_tokens": 600, "stream": stream,
                                                     "messages": [{"role": "user", "content": "2+2?"}],
                                                     "reasoning_budget_tokens": 20})
                self.assertEqual(code, 200, b)
                if stream:
                    deltas = [json.loads(line[6:]) for line in b.splitlines() if line.startswith("data: {")]
                    usage = [d["usage"] for d in deltas if d.get("type") == "message_delta"][-1]
                else:
                    usage = b["usage"]
                self.assertEqual(usage["reasoning_wrap_up"], "budget")

    def test_the_budget_caps_the_engine_pass(self):
        """The first pass asks for the budget's tokens only, so the engine stops on its last one and the next pass
        extends what it holds (an overshoot would be read again through the prompt path, which rounds differently)."""
        code, b = self.openai(reasoning_budget_tokens=20)
        self.assertEqual(code, 200, b)
        self.assertEqual(self.engine.caps[0], 20)

    def test_a_thinking_shorter_than_the_budget_answers_as_one_reply(self):
        """The thinking ends inside the capped pass: the answer goes on in a further pass, unchanged."""
        code, b = self.openai(reasoning_budget_tokens=len(ThinkingEngine.THOUGHT) + 5)
        self.assertEqual(code, 200, b)
        msg = b["choices"][0]["message"]
        self.assertEqual((msg["reasoning_content"], msg["content"]), (ThinkingEngine.THOUGHT, ThinkingEngine.ANSWER))
        self.assertEqual(self.engine.caps[0], len(ThinkingEngine.THOUGHT) + 5)
        self.assertEqual(b["choices"][0]["finish_reason"], "stop")

    def test_a_token_repeated_in_the_thinking_ends_it(self):
        """256 of one token in a row inside the thinking: the thinking is ended and the model answers."""
        from serve.service_core import REASONING_CLOSE
        self.engine.THOUGHT = "Let me see. " + "0" * 400
        code, b = self.openai(max_tokens=2000)
        self.assertEqual(code, 200, b)
        msg = b["choices"][0]["message"]
        self.assertEqual(msg["reasoning_content"], "Let me see. " + "0" * 256 + REASONING_CLOSE.split("</think>")[0])
        self.assertEqual(msg["content"], ThinkingEngine.ANSWER)
        self.assertEqual(b["choices"][0]["finish_reason"], "stop")
        first, second = self.engine.prompts
        extra = self.tok.encode(REASONING_CLOSE, parse_special=True)
        self.assertEqual(second, first + self.tok.encode("Let me see. " + "0" * 256) + extra)

    def test_a_shorter_run_in_the_thinking_and_any_run_in_the_answer_stay(self):
        self.engine.THOUGHT = "Let me see. " + "0" * 255 + "1" + "0" * 255
        self.engine.ANSWER = "0" * 600
        code, b = self.openai(max_tokens=2000)
        self.assertEqual(code, 200, b)
        msg = b["choices"][0]["message"]
        self.assertEqual((msg["reasoning_content"], msg["content"]), (self.engine.THOUGHT, "0" * 600))
        self.assertEqual(len(self.engine.prompts), 1)

    def test_a_few_words_over_and_over_end_the_thinking(self):
        self.engine.THOUGHT = "Let me see. " + "run the tunnel " * 200
        code, b = self.openai(max_tokens=3500)
        self.assertEqual(code, 200, b)
        msg = b["choices"][0]["message"]
        self.assertEqual(msg["content"], ThinkingEngine.ANSWER)
        self.assertLess(len(msg["reasoning_content"]), len(self.engine.THOUGHT) // 2)
        self.assertEqual(len(self.engine.prompts), 2)

    def test_the_watch_catches_exact_and_longer_period_loops(self):
        from serve.service_think import ThinkWatch

        def ends(tokens, limit=256):
            w = ThinkWatch(limit)
            for i, t in enumerate(tokens, 1):
                w.token(t, True)
                if w.looping(limit):
                    return i, w.looping(limit)
            return None
        self.assertEqual(ends([7] * 400), (256, "repeated one token 256 times"))
        self.assertEqual(ends([1, 2, 3] * 200)[0], 256)
        self.assertEqual(ends([9, 9, 8] + [1, 2, 3] * 200)[0], 259)
        self.assertEqual(ends(list(range(64)) * 20)[0], 512)                             # exact short period: 8x
        long_hit = ends(list(range(65)) * 20)                                            # >64 period caught by 5-gram
        self.assertIsNotNone(long_hit)
        self.assertIn("5-grams", long_hit[1])
        broken_hit = ends(([1, 2, 3] * 80 + [5]) * 4)                                    # interrupted loop caught
        self.assertIsNotNone(broken_hit)
        self.assertIn("5-grams", broken_hit[1])
        self.assertIsNone(ends([1, 2, 3] * 80))
        self.assertIsNone(ends([x for i in range(300) for x in (1, 2, 1000 + i)]))       # a list that counts on
        self.assertIsNone(ends([1, 2, 3] * 200, limit=0))

    def test_watch_history_expires_and_resets_after_reasoning(self):
        """A long passage expires once pushed past history, repeats immediately, and resets after leaving reasoning."""
        from serve.service_think import ThinkWatch
        w = ThinkWatch(256)
        passage = list(range(1000, 1640))
        filler = list(range(10000, 10000 + w._history + w._window + 256))
        for t in passage + filler + passage:
            w.token(t, True)
            self.assertEqual(w.looping(256), "")
        hit = ""
        for t in passage + passage:
            w.token(t, True)
            hit = w.looping(256)
            if hit:
                break
        self.assertIn("5-grams", hit)
        w.token(4, False)
        for t in passage:
            w.token(t, True)
            self.assertEqual(w.looping(256), "")

    def test_a_shuffled_phrase_loop_in_the_thinking_ends_it(self):
        """Shuffled short phrases (which break exact period matching) still end thinking via 5-gram watch."""
        self.engine.max_context = 16384
        phrases = [
            "Wait, let me check that again.\n",
            "Actually, let me double check.\n",
            "Hold on, let me verify this.\n",
            "Let me re-read carefully now.\n",
        ]
        order = [0, 1, 2, 3, 1, 0, 3, 2, 2, 0, 1, 3, 3, 1, 0, 2] * 6
        self.engine.THOUGHT = "Start:\n" + "".join(phrases[i] for i in order)
        code, b = self.openai(max_tokens=4000)
        self.assertEqual(code, 200, b)
        self.assertEqual(b["usage"]["completion_tokens_details"]["reasoning_wrap_up"], "loop")
        self.assertEqual(b["choices"][0]["message"]["content"], ThinkingEngine.ANSWER)
        self.assertEqual(len(self.engine.prompts), 2)

    def test_a_passage_near_the_history_length_repeated_in_the_thinking_ends_it(self):
        """A passage of distinct paragraphs, repeated after ~2,800 tokens, still finds its earlier copy."""
        import random
        self.engine.max_context = 32768
        rng = random.Random(7)
        words = "court term penalty appeal statute article sentence fraction regime record hearing clerk".split()
        passage = ""
        while len(passage) < 2800:
            passage += " ".join(rng.choices(words, k=8)).capitalize() + ".\n\n"
        self.engine.THOUGHT = passage[:2798] + "\n\n"
        self.engine.THOUGHT *= 5
        code, b = self.openai(max_tokens=16000)
        self.assertEqual(code, 200, b)
        self.assertEqual(b["usage"]["completion_tokens_details"].get("reasoning_wrap_up"), "loop")
        self.assertEqual(b["choices"][0]["message"]["content"], ThinkingEngine.ANSWER)

    def test_truth_table_in_the_thinking_stays_one_pass(self):
        """Structured non-looping reasoning stays one pass, while repeated compact JSON objects still stop."""
        from itertools import product
        self.engine.max_context = 16384
        # 1. Markdown truth table (64 distinct rows)
        self.engine.THOUGHT = "".join(
            "| " + " | ".join(row) + " |\n" for row in product("01", repeat=6)
        )
        code, b = self.openai(max_tokens=4800)
        self.assertEqual(code, 200, b)
        self.assertEqual(len(self.engine.prompts), 1)
        self.assertEqual(b["choices"][0]["message"]["reasoning_content"], self.engine.THOUGHT)
        # 2. Indented JSON objects closed at indent 0 followed by a summary line
        self.engine.THOUGHT = "[\n" + ",\n".join(
            "  {\n" + ",\n".join(f'    "x{j}": {v}' for j, v in enumerate(r)) + "\n  }"
            for r in product("01", repeat=5)
        ) + "\n]\nDone checking these 32 records.\n"
        code, b = self.openai(max_tokens=4800)
        self.assertEqual(code, 200, b)
        self.assertEqual(len(self.engine.prompts), 2)
        self.assertEqual(b["choices"][0]["message"]["reasoning_content"], self.engine.THOUGHT)
        # 3. Indented nested JSON arrays
        rows = [list(map(int, row)) for row in product("01", repeat=6)]
        self.engine.THOUGHT = json.dumps(rows, indent=2)
        code, b = self.openai(max_tokens=4800)
        self.assertEqual(code, 200, b)
        self.assertEqual(len(self.engine.prompts), 3)
        self.assertEqual(b["choices"][0]["message"]["reasoning_content"], self.engine.THOUGHT)
        # 4. Compact single-line JSON array of distinct objects (no newlines)
        compact_rows = [dict(id=i, **{f"gate{j}": False for j in range(16)}) for i in range(20)]
        self.engine.THOUGHT = json.dumps(compact_rows, separators=(",", ":"))
        code, b = self.openai(max_tokens=7200)
        self.assertEqual(code, 200, b)
        self.assertEqual(len(self.engine.prompts), 4)
        self.assertEqual(b["choices"][0]["message"]["reasoning_content"], self.engine.THOUGHT)
        # 5. Single-line binary enumeration without newlines
        self.engine.THOUGHT = ", ".join("".join(row) for row in product("01", repeat=7))
        code, b = self.openai(max_tokens=4800)
        self.assertEqual(code, 200, b)
        self.assertEqual(len(self.engine.prompts), 5)
        self.assertEqual(b["choices"][0]["message"]["reasoning_content"], self.engine.THOUGHT)
        # 6. Repeated compact JSON objects (genuine single-line loop) still get caught
        dup_rows = [dict(id=0, **{f"gate{j}": False for j in range(16)}) for _ in range(12)]
        self.engine.THOUGHT = json.dumps(dup_rows, separators=(",", ":"))
        code, b = self.openai(max_tokens=4800)
        self.assertEqual(code, 200, b)
        self.assertEqual(b["usage"]["completion_tokens_details"].get("reasoning_wrap_up"), "loop")
        self.assertEqual(b["choices"][0]["message"]["content"], ThinkingEngine.ANSWER)

    def test_long_records_differing_after_512_chars_and_single_line_sql(self):
        """Records differing past 512 chars and single-line ;-statements advance freely, while repeats still stop."""
        import re
        from serve.service_think import ThinkWatch

        def replay(text):
            vocab = {}
            w = ThinkWatch(256)
            for idx, piece in enumerate(re.findall(r"\w+|[^\w]", text), 1):
                tid = vocab.setdefault(piece, len(vocab) + 1)
                w.token(tid, True)
                w.stagnated(piece, True, 0)
                hit = w.looping(256)
                if hit:
                    return idx, hit
            return None

        # 1. Compact JSON records > 512 chars whose changing field (`invoice_id`) appears after char 512
        pad = {f"field_{j:02d}": f"constant_value_{j:02d}_payload" for j in range(18)}
        long_distinct = [json.dumps({**pad, "invoice_id": i}, separators=(",", ":")) for i in range(40)]
        self.assertGreater(len(long_distinct[0]), 550)
        self.assertIsNone(replay(", ".join(long_distinct)))
        self.assertIsNone(replay(",\n".join(long_distinct)))
        long_dup = [long_distinct[0]] * 40
        self.assertIsNotNone(replay(", ".join(long_dup)))
        self.assertIsNotNone(replay(",\n".join(long_dup)))

        # 2. Single-line space-separated SQL statements advancing on account_id vs identical repeat control
        sql_tmpl = (
            "UPDATE accounts SET state = 'processed', updated_at = CURRENT_TIMESTAMP "
            "WHERE tenant_id = 42 AND account_id = %d AND state = 'pending' AND deleted_at IS NULL "
            "AND billing_country = 'US' AND last_login_at IS NOT NULL AND email_verified = TRUE "
            "AND created_at < CURRENT_TIMESTAMP - INTERVAL '30 days' "
            "AND EXISTS (SELECT 1 FROM payments WHERE payments.account_id = accounts.id "
            "AND payments.state = 'settled');"
        )
        self.assertIsNone(replay(" ".join(sql_tmpl % i for i in range(60))))
        self.assertIsNotNone(replay(" ".join(sql_tmpl % 0 for _ in range(60))))

    def test_the_watch_starts_anew_behind_the_thinking(self):
        from serve.service_think import ThinkWatch
        w = ThinkWatch()
        for t in [1, 2, 3] * 80:
            w.token(t, True)
        w.token(4, False)
        for t in [1, 2, 3] * 80:
            w.token(t, True)
        self.assertEqual(w.looping(256), "")

    def test_the_loop_safeguard_can_be_turned_off(self):
        from unittest.mock import patch
        from serve.service_think import ThinkWatch
        self.svc.thinking_loop_tokens = 0
        self.engine.THOUGHT = "Let me see. " + "0" * 400
        with patch.object(ThinkWatch, "token") as record:
            code, b = self.openai(max_tokens=2000)
        record.assert_not_called()
        self.assertEqual(code, 200, b)
        self.assertEqual(b["choices"][0]["message"]["reasoning_content"], self.engine.THOUGHT)
        self.assertEqual(len(self.engine.prompts), 1)

    def test_thinking_max_codeblocks_wraps_after_nth_block(self):
        self.svc.thinking_loop_tokens = 0
        self.svc.thinking_max_codeblocks = 3
        self.svc.answer_room = 0
        blk = "```python\nx = 1\n```\n"
        self.engine.THOUGHT = "Drafting:\n" + blk * 5
        self.engine.ANSWER = "Final answer."
        code, b = self.openai(max_tokens=2000)
        self.assertEqual(code, 200, b)
        msg = b["choices"][0]["message"]
        self.assertEqual(len(self.engine.prompts), 2)
        self.assertEqual(msg["reasoning_content"].count("```"), 6)
        self.assertEqual(msg["content"], "Final answer.")

    def test_thinking_max_codeblocks_off_by_default_and_ignores_answer(self):
        self.svc.thinking_loop_tokens = 0
        self.svc.answer_room = 0
        blk = "```python\nx = 1\n```\n"
        self.engine.THOUGHT = "Drafting:\n" + blk * 5
        self.engine.ANSWER = "Answer:\n" + blk * 5
        code, b = self.openai(max_tokens=2000)
        self.assertEqual(code, 200, b)
        self.assertEqual(len(self.engine.prompts), 1)
        self.svc.thinking_max_codeblocks = 2
        self.engine.THOUGHT = "Short plan:\n" + blk
        self.engine.ANSWER = "Answer:\n" + blk * 5
        code, b = self.openai(max_tokens=2000)
        self.assertEqual(code, 200, b)
        self.assertEqual(len(self.engine.prompts), 2)
        self.assertEqual(b["choices"][0]["message"]["content"], self.engine.ANSWER)

    def test_a_looped_thinking_that_fills_the_cap_is_length(self):
        """No room left after the end of the thinking: finish_reason stays "length"."""
        self.svc.answer_room = 0
        self.engine.THOUGHT = "0" * 400
        code, b = self.openai(max_tokens=260)
        self.assertEqual(code, 200, b)
        self.assertEqual(b["choices"][0]["finish_reason"], "length")

    def test_a_turn_ended_while_thinking_is_closed_and_answered(self):
        from serve.service_core import REASONING_CLOSE
        self.engine.end_in_thought = True
        code, b = self.openai()
        self.assertEqual(code, 200, b)
        msg = b["choices"][0]["message"]
        self.assertEqual(msg["reasoning_content"].strip(), ThinkingEngine.THOUGHT.strip())
        self.assertEqual(msg["content"], ThinkingEngine.ANSWER)
        self.assertEqual(b["choices"][0]["finish_reason"], "stop")
        first, second = self.engine.prompts
        extra = self.tok.encode(REASONING_CLOSE, parse_special=True)
        self.assertEqual(second, first + self.tok.encode(ThinkingEngine.THOUGHT) + extra)   # the end token dropped

    def test_a_stop_string_is_found_in_the_answer_after_the_wrap_up(self):
        """The continuation after the thinking budget is cut at a stop string too."""
        code, b = self.openai(reasoning_budget_tokens=20, stop=["answer is"])
        self.assertEqual(code, 200, b)
        msg = b["choices"][0]["message"]
        self.assertEqual((msg["content"], b["choices"][0]["finish_reason"]), ("The ", "stop"))

    def test_answer_room_wraps_up_long_thinking_without_a_budget(self):
        """From max_tokens 1024 on, thinking with no budget keeps the answer a quarter of the cap: 1024 - 512."""
        from serve.service_core import REASONING_WRAP_UP
        self.engine.THOUGHT = ThinkingEngine.THOUGHT * 4               # 736 reasoning tokens, more than the 512
        code, b = self.openai(max_tokens=1024)
        self.assertEqual(code, 200, b)
        msg = b["choices"][0]["message"]
        self.assertEqual(msg["reasoning_content"], self.engine.THOUGHT[:512 - self.svc.wrap_up_cost()] + REASONING_WRAP_UP.split("</think>")[0])
        self.assertEqual(msg["content"], ThinkingEngine.ANSWER)
        self.assertEqual(b["choices"][0]["finish_reason"], "stop")

    def test_answer_room_cuts_a_budget_at_or_near_max_tokens(self):
        from serve.service_core import REASONING_WRAP_UP
        self.engine.THOUGHT = ThinkingEngine.THOUGHT * 4
        code, b = self.openai(max_tokens=1024, reasoning_budget_tokens=1000)
        self.assertEqual(code, 200, b)
        msg = b["choices"][0]["message"]
        self.assertEqual(msg["reasoning_content"], self.engine.THOUGHT[:512 - self.svc.wrap_up_cost()] + REASONING_WRAP_UP.split("</think>")[0])
        self.assertEqual(msg["content"], ThinkingEngine.ANSWER)

    def test_the_answer_keeps_its_whole_reserve_after_the_wrap_up(self):
        """#1289: the wrap-up written at the answer room's limit is the thinking's. An answer that needs the whole
        reserve (512 of a 1024 cap, its end token included) is not cut by the wrap-up's tokens."""
        from serve.service_core import REASONING_WRAP_UP
        self.engine.THOUGHT = ThinkingEngine.THOUGHT * 8
        self.engine.ANSWER = "4" * 511
        code, b = self.openai(max_tokens=1024)
        self.assertEqual(code, 200, b)
        msg = b["choices"][0]["message"]
        self.assertTrue(msg["reasoning_content"].endswith(REASONING_WRAP_UP.split("</think>")[0]))
        self.assertEqual((msg["content"], b["choices"][0]["finish_reason"]), (self.engine.ANSWER, "stop"))
        self.assertEqual(b["usage"]["completion_tokens"], 1024)

    def test_a_cap_too_small_for_the_wrap_up_closes_the_thinking_plainly(self):
        """A cap that cannot hold the wrap-up past the answer's reserve: the thinking keeps the rest of the cap and the
        bare close ends it."""
        from serve.service_core import REASONING_CLOSE
        self.engine.THOUGHT = ThinkingEngine.THOUGHT * 4
        cap = 2 * self.svc.wrap_up_cost()                   # the reserve is half: no room for the wrap-up past it
        self.assertFalse(self.svc.wrap_up_fits(cap))
        code, b = self.openai(max_tokens=cap)
        self.assertEqual(code, 200, b)
        msg = b["choices"][0]["message"]
        self.assertEqual(msg["reasoning_content"], self.engine.THOUGHT[:cap // 2] + REASONING_CLOSE.split("</think>")[0])
        self.assertEqual(msg["content"], ThinkingEngine.ANSWER)

    def test_answer_room_zero_reserves_nothing(self):
        self.engine.THOUGHT = ThinkingEngine.THOUGHT * 4
        self.svc.answer_room = 0
        code, b = self.openai(max_tokens=1024)
        self.assertEqual(code, 200, b)
        self.assertEqual(b["choices"][0]["message"]["reasoning_content"], self.engine.THOUGHT)

    def test_answer_room_auto_halves_small_caps_without_a_budget(self):
        from serve.service_core import REASONING_WRAP_UP
        self.engine.THOUGHT = ThinkingEngine.THOUGHT * 4
        for cap in (200, 400, 700):
            with self.subTest(cap=cap):
                code, b = self.openai(max_tokens=cap)
                self.assertEqual(code, 200, b)
                msg = b["choices"][0]["message"]
                self.assertEqual(msg["reasoning_content"], self.engine.THOUGHT[:cap // 2 - self.svc.wrap_up_cost()] + REASONING_WRAP_UP.split("</think>")[0])
                self.assertEqual(msg["content"], ThinkingEngine.ANSWER)

    def test_answer_room_fixed_reserve_lets_the_model_think_more(self):
        self.engine.THOUGHT = ThinkingEngine.THOUGHT * 4
        self.svc.answer_room = 100                                     # auto would keep 512 at this cap
        code, b = self.openai(max_tokens=1024)
        self.assertEqual(code, 200, b)
        self.assertEqual(b["choices"][0]["message"]["reasoning_content"], self.engine.THOUGHT)   # 924 allowed, 736 used

    def test_answer_room_preserves_explicit_opt_outs_and_budget_precedence(self):
        self.engine.THOUGHT = ThinkingEngine.THOUGHT * 4
        self.svc.reasoning_budget_tokens = 20
        for fields in ({"reasoning_budget_tokens": 0, "thinking_budget_tokens": 10},
                       {"thinking_budget_tokens": 0, "thinking": {"budget_tokens": 10}},
                       {"thinking": {"budget_tokens": 0}}):
            with self.subTest(fields=fields):
                code, b = self.openai(max_tokens=1024, **fields)
                self.assertEqual(code, 200, b)
                self.assertEqual(b["choices"][0]["message"]["reasoning_content"], self.engine.THOUGHT)

    def test_answer_room_keeps_smaller_budgets_and_clamps_server_defaults(self):
        from serve.service_core import REASONING_WRAP_UP
        self.engine.THOUGHT = ThinkingEngine.THOUGHT * 4
        for default, fields, expected in ((0, {"reasoning_budget_tokens": 100}, 100),
                                          (100, {}, 100), (1000, {}, 512 - self.svc.wrap_up_cost()),
                                          (1000, {"reasoning_budget_tokens": 100}, 100)):
            with self.subTest(default=default, fields=fields):
                self.svc.reasoning_budget_tokens = default
                code, b = self.openai(max_tokens=1024, **fields)
                self.assertEqual(code, 200, b)
                self.assertEqual(b["choices"][0]["message"]["reasoning_content"],
                                 self.engine.THOUGHT[:expected] + REASONING_WRAP_UP.split("</think>")[0])
                self.assertEqual(b["choices"][0]["message"]["content"], ThinkingEngine.ANSWER)
                self.assertLessEqual(b["usage"]["completion_tokens"], 1024)

    def test_answer_room_uses_the_engine_clipped_cap(self):
        from serve.prompt import PromptText
        from serve.service_core import REASONING_WRAP_UP
        self.engine.THOUGHT = ThinkingEngine.THOUGHT * 4
        self.engine.takes_text = True
        self.svc.fit_max_tokens = True      # the engine cuts the cap of a prompt that asks it to (clip=1) and refuses others
        original = self.engine.generate

        effective_cap = 1024

        def clipped(ids, max_new, sampling, cancel, embeddings=None, session=None):
            if isinstance(ids, PromptText):
                yield None                              # waiting for the engine's prompt count
                ids.set_counted(len(ids.ids()), effective_cap)
                max_new = effective_cap
                yield None                              # the PT heartbeat
                ids = ids.ids()
            yield from original(ids, max_new, sampling, cancel, embeddings)

        self.engine.generate = clipped
        code, b = self.openai(max_tokens=8192)
        self.assertEqual(code, 200, b)
        self.assertEqual(b["choices"][0]["message"]["reasoning_content"],
                         self.engine.THOUGHT[:512 - self.svc.wrap_up_cost()] + REASONING_WRAP_UP.split("</think>")[0])
        self.assertEqual(b["choices"][0]["message"]["content"], ThinkingEngine.ANSWER)
        self.assertLessEqual(b["usage"]["completion_tokens"], 1024)
        effective_cap = 400
        code, b = self.openai(max_tokens=8192)
        self.assertEqual(code, 200, b)
        self.assertEqual(b["choices"][0]["message"]["reasoning_content"],
                         self.engine.THOUGHT[:200 - self.svc.wrap_up_cost()] + REASONING_WRAP_UP.split("</think>")[0])
        self.assertEqual(b["choices"][0]["message"]["content"], ThinkingEngine.ANSWER)

    def _pt_engine(self):
        """A text-prompt engine as the real one answers at PT: the cap it was sent, cut to the context room."""
        from serve.prompt import PromptText
        self.engine.takes_text = True
        original = self.engine.generate

        def pt(ids, max_new, sampling, cancel, embeddings=None, session=None):
            if isinstance(ids, PromptText):
                yield None
                n = len(ids.ids())
                max_new = min(max_new, self.engine.max_context - n - 16)
                ids.set_counted(n, max_new)
                yield None
                ids = ids.ids()
            yield from original(ids, max_new, sampling, cancel, embeddings)

        self.engine.generate = pt

    def test_answer_room_above_text_cap_bounds_the_first_window(self):
        self._pt_engine()
        self.svc.fit_max_tokens = True
        self.svc.answer_room = 16384
        self.engine.ANSWER = "**rowan-pine-yarrow**"
        code, b = self.openai(max_tokens=1200)
        self.assertEqual(code, 200, b)
        self.assertEqual(self.engine.caps[0], 1)
        self.assertEqual(b["choices"][0]["message"]["content"], self.engine.ANSWER)
        self.engine.caps.clear()
        code, b = self.openai(max_tokens=1200, reasoning_budget_tokens=0)
        self.assertEqual(code, 200, b)
        self.assertEqual(self.engine.caps[0], 1200)

    def test_thinking_budget_caps_the_thinking_not_the_reply_on_the_text_path(self):
        # the engine answers PT with the pass's cap (the budget); that must not become the total cap
        self.svc.thinking_loop_tokens = 0
        self.engine.max_context = 16384
        self.engine.THOUGHT = ThinkingEngine.THOUGHT * 40           # far longer than any budget below
        self._pt_engine()
        for field in ({"thinking_budget_tokens": 800}, {"reasoning_budget": 800},
                      {"thinking": {"type": "enabled", "budget_tokens": 800}}):
            with self.subTest(field=field):
                code, b = self.openai(max_tokens=3000, **field)
                self.assertEqual(code, 200, b)
                msg = b["choices"][0]["message"]
                wrap = len(self.svc.dialect.reasoning_wrap_up) - len(self.svc.dialect.reasoning_close)
                self.assertTrue(790 + wrap <= len(msg["reasoning_content"]) <= 802 + wrap, len(msg["reasoning_content"]))   # stopped at the budget
                self.assertEqual(msg["content"], ThinkingEngine.ANSWER)
                self.assertEqual(b["choices"][0]["finish_reason"], "stop")
                self.assertGreater(b["usage"]["completion_tokens"], 800)
                self.assertLessEqual(b["usage"]["completion_tokens"], 3000)
        code, b = self.openai(max_tokens=16000, thinking_budget_tokens=4096)   # a cap that fits beside the prompt
        self.assertEqual(code, 200, b)
        self.assertEqual(b["choices"][0]["finish_reason"], "stop")
        self.assertGreater(b["usage"]["completion_tokens"], 4096)

    def test_thinking_budget_over_max_tokens_is_still_capped_by_max_tokens(self):
        self.svc.thinking_loop_tokens = 0
        self.engine.max_context = 16384
        self.engine.THOUGHT = ThinkingEngine.THOUGHT * 40
        self._pt_engine()
        code, b = self.openai(max_tokens=1000, thinking_budget_tokens=5000)
        self.assertEqual(code, 200, b)
        self.assertLessEqual(b["usage"]["completion_tokens"], 1000)

    def test_thinking_budget_on_the_anthropic_route_keeps_max_tokens(self):
        self.svc.thinking_loop_tokens = 0
        self.engine.max_context = 16384
        self.engine.THOUGHT = ThinkingEngine.THOUGHT * 40
        self._pt_engine()
        for stream in (False, True):
            with self.subTest(stream=stream):
                code, b = self.post("/v1/messages", {"model": self.svc.model, "max_tokens": 3000, "stream": stream,
                                                     "thinking": {"type": "enabled", "budget_tokens": 800},
                                                     "messages": [{"role": "user", "content": "2+2?"}]})
                self.assertEqual(code, 200, b)
                if stream:
                    events = [json.loads(l[6:]) for l in b.splitlines() if l.startswith("data: {")]
                    text = "".join(e["delta"].get("text", "") for e in events if e["type"] == "content_block_delta")
                    self.assertIn(ThinkingEngine.ANSWER, text)
                    out = [e for e in events if e["type"] == "message_delta"][-1]
                    self.assertEqual(out["delta"]["stop_reason"], "end_turn")
                    self.assertGreater(out["usage"]["output_tokens"], 800)
                else:
                    self.assertEqual(b["stop_reason"], "end_turn")
                    self.assertGreater(b["usage"]["output_tokens"], 800)

    def test_answer_room_reserves_a_quarter_of_an_8192_token_cap(self):
        from serve.service_core import REASONING_WRAP_UP
        self.svc.thinking_loop_tokens = 0
        self.engine.max_context = 16384
        self.engine.THOUGHT = ThinkingEngine.THOUGHT * 40
        code, b = self.openai(max_tokens=8192)
        self.assertEqual(code, 200, b)
        self.assertEqual(b["choices"][0]["message"]["reasoning_content"],
                         self.engine.THOUGHT[:6144 - self.svc.wrap_up_cost()] + REASONING_WRAP_UP.split("</think>")[0])
        self.assertEqual(b["choices"][0]["message"]["content"], ThinkingEngine.ANSWER)
        extra = self.tok.encode(REASONING_WRAP_UP, parse_special=True)
        self.assertEqual(b["usage"]["completion_tokens"], 6144 - self.svc.wrap_up_cost() + len(extra) + len(ThinkingEngine.ANSWER) + 1)

    def test_the_automatic_answer_room_is_reported_as_a_budget_wrap_up(self):
        """No budget in the request: the answer room's own limit closes the thinking, and the usage names it."""
        self.svc.thinking_loop_tokens = 0
        self.engine.max_context = 16384
        self.engine.THOUGHT = ThinkingEngine.THOUGHT * 40
        code, b = self.openai(max_tokens=8192)
        self.assertEqual(code, 200, b)
        self.assertEqual(b["usage"]["completion_tokens_details"]["reasoning_wrap_up"], "budget")
        self.assertEqual(b["choices"][0]["message"]["content"], ThinkingEngine.ANSWER)
        self.engine.THOUGHT = ThinkingEngine.THOUGHT
        code, b = self.openai(max_tokens=8192)
        self.assertNotIn("reasoning_wrap_up", b["usage"]["completion_tokens_details"])

    def test_answer_room_on_both_apis_streaming_and_nonstreaming(self):
        self.engine.THOUGHT = ThinkingEngine.THOUGHT * 4
        for path in ("/v1/messages", "/v1/chat/completions"):
            for stream in (False, True):
                with self.subTest(path=path, stream=stream):
                    code, b = self.post(path, {"model": self.svc.model, "max_tokens": 1024, "stream": stream,
                                              "messages": [{"role": "user", "content": "2+2?"}]})
                    self.assertEqual(code, 200, b)
                    if stream:
                        events = [json.loads(line[6:]) for line in b.splitlines()
                                  if line.startswith("data: {")]
                        if path == "/v1/messages":
                            answer = "".join(e["delta"].get("text", "") for e in events
                                             if e["type"] == "content_block_delta")
                        else:
                            answer = "".join(e["choices"][0].get("delta", {}).get("content", "")
                                             for e in events if e.get("choices"))
                    elif path == "/v1/messages":
                        answer = "".join(e.get("text", "") for e in b["content"] if e["type"] == "text")
                    else:
                        answer = b["choices"][0]["message"]["content"]
                    self.assertEqual(answer, ThinkingEngine.ANSWER)

    def test_answer_room_does_not_enable_thinking(self):
        self.engine.THOUGHT = ""
        code, b = self.openai(max_tokens=1024, reasoning_effort="none")
        self.assertEqual(code, 200, b)
        self.assertEqual(len(self.engine.prompts), 1)
        self.assertEqual(b["choices"][0]["message"]["content"], ThinkingEngine.ANSWER)

    def test_anthropic_stream(self):
        from serve.service_core import REASONING_WRAP_UP
        code, raw = self.post("/v1/messages", {"model": "basalt", "max_tokens": 400, "stream": True,
                                               "reasoning_budget_tokens": 30,
                                               "messages": [{"role": "user", "content": "2+2?"}]})
        self.assertEqual(code, 200)
        evs = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: {")]
        thinking = "".join(e["delta"].get("thinking", "") for e in evs if e["type"] == "content_block_delta")
        text = "".join(e["delta"].get("text", "") for e in evs if e["type"] == "content_block_delta")
        self.assertEqual(thinking, ThinkingEngine.THOUGHT[:30] + REASONING_WRAP_UP.split("</think>")[0])
        self.assertEqual(text, ThinkingEngine.ANSWER)
        self.assertEqual(evs[-2]["delta"]["stop_reason"], "end_turn")

    def test_thinking_budget_tokens_is_the_same_budget(self):
        from serve.service_core import REASONING_WRAP_UP
        wrap = REASONING_WRAP_UP.split("</think>")[0]
        code, b = self.openai(thinking_budget_tokens=20)
        self.assertEqual(code, 200, b)
        self.assertEqual(b["choices"][0]["message"]["reasoning_content"], ThinkingEngine.THOUGHT[:20] + wrap)
        code, b = self.openai(reasoning_budget_tokens=10, thinking_budget_tokens=20)    # the existing key wins
        self.assertEqual(b["choices"][0]["message"]["reasoning_content"], ThinkingEngine.THOUGHT[:10] + wrap)

    def test_a_budget_the_thinking_stays_under(self):
        code, b = self.openai(reasoning_budget_tokens=10_000)
        self.assertEqual(b["choices"][0]["message"]["reasoning_content"], ThinkingEngine.THOUGHT)
        self.assert_one_reply()

    def test_the_config_default_and_a_request_that_turns_it_off(self):
        self.svc.reasoning_budget_tokens = 20                          # what --reasoning-budget-tokens sets
        code, b = self.openai()
        self.assertEqual(len(self.engine.prompts), 2)
        self.assertTrue(b["choices"][0]["message"]["reasoning_content"].startswith(ThinkingEngine.THOUGHT[:20] + "\n"))
        code, b = self.openai(reasoning_budget_tokens=0)
        self.assertEqual(b["choices"][0]["message"]["reasoning_content"], ThinkingEngine.THOUGHT)
        self.assertEqual(len(self.engine.prompts), 3)

    def test_the_launch_default_applies_on_the_anthropic_path_too(self):
        self.svc.reasoning_budget_tokens = 20
        code, raw = self.post("/v1/messages", {"model": "basalt", "max_tokens": 400, "stream": True,
                                                "messages": [{"role": "user", "content": "2+2?"}]})
        self.assertEqual(code, 200)
        self.assertEqual(self.anthropic_thinking(raw).startswith(ThinkingEngine.THOUGHT[:20]), True)

    def anthropic_thinking(self, raw):
        evs = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: {")]
        return "".join(e["delta"].get("thinking", "") for e in evs if e["type"] == "content_block_delta")

    def test_anthropics_budget_tokens_is_the_same_budget(self):
        from serve.service_core import REASONING_WRAP_UP
        wrap = REASONING_WRAP_UP.split("</think>")[0]
        body = {"model": "basalt", "max_tokens": 400, "stream": True,
                "messages": [{"role": "user", "content": "2+2?"}]}
        code, raw = self.post("/v1/messages", {**body, "thinking": {"type": "enabled", "budget_tokens": 30}})
        self.assertEqual(code, 200)
        self.assertEqual(self.anthropic_thinking(raw), ThinkingEngine.THOUGHT[:30] + wrap)
        # a budget the request spells out itself wins over Anthropic's
        code, raw = self.post("/v1/messages", {**body, "reasoning_budget_tokens": 10,
                                               "thinking": {"type": "enabled", "budget_tokens": 30}})
        self.assertEqual(self.anthropic_thinking(raw), ThinkingEngine.THOUGHT[:10] + wrap)

    def test_without_thinking_there_is_nothing_to_limit(self):
        self.engine.THOUGHT = ""
        code, b = self.openai(reasoning_budget_tokens=5, reasoning_effort="none")
        self.assertEqual(code, 200, b)
        self.assertEqual(len(self.engine.prompts), 1)

    def test_no_room_left_to_answer(self):
        code, b = self.openai(reasoning_budget_tokens=20, max_tokens=22)    # 20 thought + the close > 22
        self.assertEqual(b["choices"][0]["finish_reason"], "length")
        self.assertEqual(len(self.engine.prompts), 1)
        self.assertEqual(b["choices"][0]["message"]["reasoning_content"], ThinkingEngine.THOUGHT[:20])

    def test_a_reply_cut_while_thinking_is_named_in_the_log(self):
        """Max tokens reached inside the thinking gives an empty answer; the server log says what helps."""
        hint = "max tokens reached while thinking"
        for extra, said in (({"max_tokens": 10}, True), ({}, False)):
            with self.subTest(extra=extra):
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    code, b = self.openai(**extra)
                self.assertEqual(code, 200, b)
                self.assertEqual(b["choices"][0]["finish_reason"], "length" if said else "stop")
                self.assertEqual(hint in out.getvalue(), said, out.getvalue())
                if said:
                    self.assertIn("reasoning_budget_tokens", out.getvalue())

    def test_a_bad_value_is_a_400(self):
        for bad in ("lots", 2.5, True, [1]):
            with self.subTest(value=bad):
                code, b = self.openai(reasoning_budget_tokens=bad)
                self.assertEqual(code, 400)
                self.assertIn("reasoning_budget_tokens", b["error"]["message"])
        self.assertEqual(self.engine.prompts, [])
