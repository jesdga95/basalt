"""CPU unit tests for the looped-Glimmer SFT data pipeline (no network, no GPU, no real pack).

Run from the repo root:
    /home/robert/venvs/muse-glimmer/bin/python -m unittest training.loop_glimmer.test_sft -v
    /home/robert/venvs/muse-glimmer/bin/python -m unittest discover -s training/loop_glimmer
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

if __package__ in (None, ""):  # `unittest discover -s training/loop_glimmer`
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "training.loop_glimmer"

from .sft import build as B
from .sft import dedup as D
from .sft import pools as P
from .sft import sampler as S
from .sft import teacher as T
from .sft import verifiers as V


# ---- helpers ---------------------------------------------------------------


def correct_answer_for(task: P.TaskItem) -> str:
    spec = task.verify
    kind = spec["kind"]
    if kind == "math_exact":
        return f"The answer is {spec['answer']}."
    if kind == "logic_zebra":
        sol = V.solve_zebra(spec["puzzle"], max_solutions=2)[0]
        q = spec["question"]
        idx = sol[q["given_attr"]].index(q["given_value"])
        return f"Answer: {sol[q['ask_attr']][idx]}"
    if kind == "logic_exec":
        ns: dict = {}
        exec(spec["code"], ns, ns)
        return f"final = {ns[spec.get('var', 'final')]}"
    if kind in ("code_bugfix", "code_algorithm", "agent_structural"):
        return task.reference_answer
    return "A short, useful answer."


def make_sampler(answers_by_prompt=None, k=4, default_answer="hello", adapter_path=None):
    calls = []

    def transport(url, payload, timeout):
        calls.append({"url": url, "payload": payload})
        prompt = payload["messages"][0]["content"]
        ans = default_answer
        if answers_by_prompt and prompt in answers_by_prompt:
            ans = answers_by_prompt[prompt]
        n = payload.get("n", 1)
        choices = [
            {"message": {"content": f"<think>reasoning about it</think>\n{ans}"}, "finish_reason": "stop"}
            for _ in range(n)
        ]
        return 200, {"choices": choices, "usage": {"completion_tokens": 12}}

    return S.SamplerClient(k=k, transport=transport, adapter_path=adapter_path), calls


def make_teacher(verdicts):
    """verdicts: list of either dicts or callables(verifier_result, trace) -> dict."""
    calls = []
    queue = list(verdicts)

    def transport(url, payload, timeout):
        calls.append({"url": url, "payload": payload})
        item = queue[min(len(calls) - 1, len(queue) - 1)]
        out = item(payload) if callable(item) else item
        return 200, {"choices": [{"message": {"content": json.dumps(out)}}], "model": "resp-model"}

    client = T.TeacherClient(transport=transport, sleep=lambda s: None)
    return client, calls


# ---- dedup -----------------------------------------------------------------


class DedupTests(unittest.TestCase):
    def test_exact_normalized_hash(self):
        d = D.BenchmarkDedup()
        self.assertTrue(d.add_prompt("What is the capital city of the country of France today?"))
        self.assertTrue(d.is_contaminated("what is the capital CITY of the country of France today"))
        self.assertFalse(d.is_contaminated("Compute the remainder when 7^40 is divided by 97 right now."))

    def test_short_prompt_ignored(self):
        d = D.BenchmarkDedup()
        self.assertFalse(d.add_prompt("short text"))
        self.assertFalse(d.is_contaminated("short text"))
        self.assertTrue(d.is_contaminated(""))

    def test_eight_gram_overlap_threshold(self):
        d = D.BenchmarkDedup()
        bench = (
            "A train leaves the station at noon travelling east at sixty kilometres per hour and another "
            "train leaves the same station an hour later travelling west at ninety kilometres per hour "
            "how far apart are the two trains three hours after the second one departs"
        )
        self.assertTrue(d.add_prompt(bench))
        hits, total = d.overlap(bench)
        self.assertGreaterEqual(hits, 4)
        # A prompt sharing 4+ 8-grams is contaminated even without an exact hash.
        shared = (
            "A train leaves the station at noon travelling east at sixty kilometres per hour and another "
            "train leaves the same station an hour later going north for a while what is the total distance"
        )
        hits2, _ = d.overlap(shared)
        self.assertGreaterEqual(hits2, 4)
        self.assertTrue(d.is_contaminated(shared))

    def test_clean_prompt_not_contaminated(self):
        d = D.BenchmarkDedup()
        d.add_prompt("Find the sum of the first one hundred positive integers using a clever pairing argument.")
        self.assertFalse(d.is_contaminated("Solve for x in the equation 2x + 3y = 17 together with 5x - y = 2."))

    def test_load_benchmark_dir_and_posthoc(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "aime.jsonl").write_text(
                json.dumps({"prompt": "How many positive integers less than one thousand are divisible by three?"}) + "\n",
                encoding="utf-8",
            )
            (p / "gpqa.json").write_text(
                json.dumps([{"question": "Which enzyme catalyses the conversion of pyruvate into acetyl coenzyme A?"}]),
                encoding="utf-8",
            )
            d = D.load_benchmark_dir(p)
            self.assertEqual(d.n_loaded, 2)
            self.assertTrue(d.is_contaminated("How many positive integers less than one thousand are divisible by three"))
            items = [
                {"prompt": "A harmless prompt about gardening in spring.", "answer": "Water it.", "meta": {"prompt_sha256": "a"}},
                {"prompt": "x", "answer": "Which enzyme catalyses the conversion of pyruvate into acetyl coenzyme A?", "meta": {"prompt_sha256": "b"}},
            ]
            report = D.posthoc_check(items, d)
            self.assertEqual(report["n_rejected"], 1)

    def test_missing_dir_is_empty_index(self):
        d = D.load_benchmark_dir("/nonexistent/path/for/benchmarks")
        self.assertEqual(d.n_loaded, 0)
        self.assertFalse(d.is_contaminated("Any long enough prompt that should pass the empty index gate now."))


# ---- verifiers -------------------------------------------------------------


class MathVerifierTests(unittest.TestCase):
    def test_integer_and_boxed(self):
        spec = {"kind": "math_exact", "answer": "42"}
        self.assertTrue(V.verify(spec, "The answer is 42.").ok)
        self.assertTrue(V.verify(spec, "Result: \\boxed{42}").ok)
        self.assertFalse(V.verify(spec, "The answer is 41.").ok)

    def test_rational_and_sympy_equality(self):
        spec = {"kind": "math_exact", "answer": "3/7"}
        self.assertTrue(V.verify(spec, "Answer: 3/7").ok)
        self.assertTrue(V.verify(spec, "So we get \\boxed{6/14}").ok)
        self.assertFalse(V.verify(spec, "So we get 3/8").ok)

    def test_non_numeric_expression(self):
        spec = {"kind": "math_exact", "answer": "5*sqrt(2)"}
        self.assertTrue(V.verify(spec, "\\boxed{5*sqrt(2)}").ok)
        self.assertFalse(V.verify(spec, "the answer is five").

                         ok)

    def test_empty_and_unparseable(self):
        spec = {"kind": "math_exact", "answer": "7"}
        self.assertFalse(V.verify(spec, "").ok)
        self.assertFalse(V.verify(spec, "I am not sure.").ok)

    def test_unknown_kind(self):
        r = V.verify({"kind": "nope"}, "x")
        self.assertFalse(r.ok)
        self.assertIn("unknown verifier", r.detail)


class MathNormalizerTests(unittest.TestCase):
    def test_formatting_only_variants_pass(self):
        spec = {"kind": "math_exact", "answer": "42"}
        variants = [
            "The answer is 42.",
            "**The answer is 42**",
            "**42**",
            "`42`",
            "```\n42\n```",
            "```text\n42\n```",
            "\\boxed{42}",
            "$\\boxed{42}$",
            "$$\n42\n$$",
            "\\(\\boxed{42}\\)",
            "**\\boxed{42}.**",
            "\\boxed{\\text{42}}",
            "The answer is \\boxed{42},",
        ]
        for text in variants:
            self.assertTrue(V.verify(spec, text).ok, text)

    def test_latex_frac_and_spacing(self):
        spec = {"kind": "math_exact", "answer": "3/7"}
        self.assertTrue(V.verify(spec, "So \\boxed{\\frac{6}{14}}").ok)
        self.assertTrue(V.verify(spec, "The answer is **\\frac{3}{7}**.").ok)
        self.assertTrue(V.verify({"kind": "math_exact", "answer": "5*sqrt(2)"}, "\\boxed{5 \\, \\sqrt{2}}").ok)

    def test_formatting_only_normaliser_does_not_match_wrong_values(self):
        spec = {"kind": "math_exact", "answer": "42"}
        for text in [
            "**41**",
            "\\boxed{41}",
            "```\n43\n```",
            "**42** is wrong, it is 41",
            "The answer is forty-two.",
            "The answer is 4.2.",
        ]:
            self.assertFalse(V.verify(spec, text).ok, text)

    def test_normalize_answer_keeps_math_syntax(self):
        self.assertEqual(V.normalize_answer("2**3"), "2**3")  # python power, not markdown
        self.assertEqual(V.normalize_answer("**\\boxed{6/14}**."), "6/14")
        self.assertEqual(V.normalize_answer("  \\boxed{\\frac{1}{2}}  "), "((1)/(2))")
        self.assertEqual(V.normalize_answer(""), "")


class LogicVerifierTests(unittest.TestCase):
    def test_zebra_unique_solver(self):
        puzzle = {
            "houses": 3,
            "attributes": {
                "color": ["red", "blue", "green"],
                "pet": ["cat", "dog", "fish"],
                "drink": ["tea", "milk", "water"],
            },
            "clues": [
                ["pos", "color", "red", 1],
                ["pos", "color", "blue", 2],
                ["pos", "pet", "cat", 1],
                ["pos", "pet", "dog", 2],
                ["pos", "drink", "tea", 1],
                ["eq", "color", "green", "drink", "milk"],
            ],
        }
        sols = V.solve_zebra(puzzle, max_solutions=10)
        self.assertEqual(len(sols), 1)
        sol = sols[0]
        self.assertEqual(sol["pet"][sol["drink"].index("milk")], "fish")
        spec = {
            "kind": "logic_zebra",
            "puzzle": puzzle,
            "question": {"given_attr": "drink", "given_value": "milk", "ask_attr": "pet"},
        }
        self.assertTrue(V.verify(spec, "The answer is fish.").ok)
        self.assertFalse(V.verify(spec, "The answer is cat.").ok)

    def test_zebra_generated_puzzle_has_one_solution(self):
        import random

        prompt, source, spec, expected, bucket = P._gen_logic_zebra(random.Random(7))
        self.assertEqual(bucket, "logic")
        self.assertEqual(len(V.solve_zebra(spec["puzzle"], max_solutions=5)), 1)
        self.assertTrue(V.verify(spec, expected).ok)
        self.assertIn("Clues", prompt)

    def test_exec_trace_recomputes(self):
        code = "def run(a):\n    t = 0\n    for x in a:\n        t += x\n    return t\n\nfinal = run([1, 2, 3])\n"
        spec = {"kind": "logic_exec", "code": code, "var": "final"}
        self.assertTrue(V.verify(spec, "The final value is 6.").ok)
        self.assertFalse(V.verify(spec, "final = 5").ok)
        self.assertFalse(V.verify(spec, "no number here").ok)

    def test_exec_trace_syntax_error(self):
        spec = {"kind": "logic_exec", "code": "def ( broken", "var": "final"}
        r = V.verify(spec, "6")
        self.assertFalse(r.ok)
        self.assertIn("failed", r.detail)


class CodeVerifierTests(unittest.TestCase):
    def test_bugfix_gold_passes_buggy_fails(self):
        buggy, gold, tests = P._bugfix_template("rotate_right")
        spec = {"kind": "code_bugfix", "buggy": buggy, "tests": tests}
        self.assertFalse(V.verify(spec, f"```python\n{buggy}```").ok)
        self.assertTrue(V.verify(spec, f"```python\n{gold}```").ok)

    def test_bugfix_bare_code_and_no_code(self):
        buggy, gold, tests = P._bugfix_template("merge_intervals")
        spec = {"kind": "code_bugfix", "buggy": buggy, "tests": tests}
        self.assertTrue(V.verify(spec, gold).ok)
        r = V.verify(spec, "Just rewrite the loop, no code.")
        self.assertFalse(r.ok)

    def test_bugfix_bad_syntax_rejected(self):
        spec = {"kind": "code_bugfix", "buggy": "def f():\n    pass\n", "tests": "assert False\n"}
        r = V.verify(spec, "```python\ndef f(:\n```")
        self.assertFalse(r.ok)
        self.assertFalse(V.has_valid_python("```python\ndef broken(:\n    return 1\n```"))
        self.assertTrue(V.has_valid_python("```python\ndef f():\n    return 1\n```"))

    def test_algorithm_fast_passes_naive_slow(self):
        naive, fast, tests, bench = P._algo_template("count_pairs")
        spec = {"kind": "code_algorithm", "naive": naive, "tests": tests, "bench": bench, "min_speedup": 2.0}
        self.assertTrue(V.verify(spec, f"```python\n{fast}```").ok)
        # The naive code passes the tests but must fail the speedup check (run it as candidate).
        res = V.verify(spec, f"```python\n{naive}```")
        self.assertFalse(res.ok)
        self.assertIn("speedup", res.detail)

    def test_algorithm_wrong_answer_fails_tests(self):
        naive, fast, tests, bench = P._algo_template("pairwise_abs_sum")
        spec = {"kind": "code_algorithm", "naive": naive, "tests": tests, "bench": bench, "min_speedup": 2.0}
        wrong = fast.replace("total += x * i - prefix", "total += x * i + prefix")
        self.assertFalse(V.verify(spec, f"```python\n{wrong}```").ok)


class AgentVerifierTests(unittest.TestCase):
    def setUp(self):
        self.spec = {
            "kind": "agent_structural",
            "tools": P.TOOL_SCHEMAS,
            "required_calls": [
                {"name": "search_notes", "args": {"query": "passport renewal"}},
                {"name": "get_weather", "args": {"city": "Ottawa"}},
                {"name": "create_reminder", "args": {"title": "pack the car", "due": "Friday"}},
            ],
            "ordered_pairs": [["search_notes", "get_weather"], ["get_weather", "create_reminder"]],
            "must_start_with": "search_notes",
            "min_calls": 3,
            "max_calls": 6,
            "final_required_keys": ["summary"],
            "final_must_mention": ["Ottawa"],
        }
        self.good = {
            "tool_calls": [
                {"name": "search_notes", "arguments": {"query": "passport renewal"}},
                {"name": "get_weather", "arguments": {"city": "Ottawa", "units": "c"}},
                {"name": "create_reminder", "arguments": {"title": "pack the car", "due": "Friday"}},
            ],
            "final": {"summary": "Checked notes and weather in Ottawa; reminder set."},
        }

    def test_valid_trace(self):
        r = V.verify(self.spec, "```json\n" + json.dumps(self.good) + "\n```")
        self.assertTrue(r.ok, r.detail)

    def test_missing_final_key(self):
        bad = json.loads(json.dumps(self.good))
        bad["final"] = {}
        self.assertFalse(V.verify(self.spec, json.dumps(bad)).ok)

    def test_unknown_tool_and_bad_arg_type(self):
        bad = json.loads(json.dumps(self.good))
        bad["tool_calls"][1]["arguments"]["city"] = 5
        self.assertFalse(V.verify(self.spec, json.dumps(bad)).ok)
        bad2 = json.loads(json.dumps(self.good))
        bad2["tool_calls"].append({"name": "delete_everything", "arguments": {}})
        r = V.verify(self.spec, json.dumps(bad2))
        self.assertFalse(r.ok)
        self.assertIn("unknown tool", r.detail)

    def test_order_and_required_call(self):
        bad = json.loads(json.dumps(self.good))
        bad["tool_calls"] = [bad["tool_calls"][1], bad["tool_calls"][0], bad["tool_calls"][2]]
        r = V.verify(self.spec, json.dumps(bad))
        self.assertFalse(r.ok)
        self.assertIn("first call", r.detail)
        missing = json.loads(json.dumps(self.good))
        missing["tool_calls"] = [c for c in missing["tool_calls"] if c["name"] != "create_reminder"]
        self.assertFalse(V.verify(self.spec, json.dumps(missing)).ok)

    def test_not_json(self):
        r = V.verify(self.spec, "I would search the notes first.")
        self.assertFalse(r.ok)
        self.assertIn("JSON", r.detail)

    def test_retention(self):
        self.assertTrue(V.verify({"kind": "retention"}, "Here is a short answer.").ok)
        self.assertFalse(V.verify({"kind": "retention"}, "   ").ok)


# ---- pools -----------------------------------------------------------------


class PoolTests(unittest.TestCase):
    def test_bucket_counts_sum_and_shares(self):
        for n in (1, 3, 10, 40, 100):
            for frac in (0.15, 0.2, 0.25):
                c = P.bucket_counts(n, frac)
                self.assertEqual(sum(c.values()), n)
                self.assertEqual(c["retention"], int(round(n * frac)))
                self.assertIn("math", c)
        with self.assertRaises(ValueError):
            P.bucket_counts(10, 0.5)
        with self.assertRaises(ValueError):
            P.bucket_counts(10, 0.05)

    def test_main_share_order(self):
        c = P.bucket_counts(100, 0.2)
        self.assertEqual(c["retention"], 20)
        self.assertEqual(c["math"], 24)
        self.assertEqual(c["logic"], 16)
        self.assertEqual(c["coding_bugfix"], 20)
        self.assertEqual(c["coding_algorithm"], 12)
        self.assertEqual(c["agent_tool"], 8)

    def test_deterministic_seeded_sampling(self):
        a = P.sample_tasks(12, seed=5)
        b = P.sample_tasks(12, seed=5)
        c = P.sample_tasks(12, seed=6)
        self.assertEqual([i.prompt for i in a], [i.prompt for i in b])
        self.assertNotEqual([i.prompt for i in a], [i.prompt for i in c])
        self.assertEqual(len(a), 12)
        self.assertEqual(len({i.prompt_hash() for i in a}), 12)

    def test_reference_answers_pass_their_verifier(self):
        items = P.sample_tasks(24, seed=11)
        self.assertTrue(items)
        for it in items:
            if it.task == P.RETENTION_BUCKET:
                self.assertTrue(V.verify(it.verify, "A short, useful answer.").ok)
                continue
            r = V.verify(it.verify, it.reference_answer)
            self.assertTrue(r.ok, f"{it.source}: {r.detail}")

    def test_coming_buckets_represented(self):
        items = P.sample_tasks(40, seed=0)
        tasks = {i.task for i in items}
        for b in P.MAIN_BUCKETS:
            self.assertIn(b, tasks)
        self.assertIn(P.RETENTION_BUCKET, tasks)

    def test_external_pools_listed_not_downloaded(self):
        rep = P.pool_report()
        self.assertFalse(rep["downloads_performed"])
        self.assertTrue(rep["downloads_needed"])
        names = {p["name"] for p in rep["external_pools"]}
        self.assertIn("OpenR1-Math-220k", names)
        self.assertIn("SWE-smith", names)
        self.assertIn("AIME 2025", rep["benchmarks_for_dedup"])

    def test_wrong_answers_rejected(self):
        items = P.sample_tasks(24, seed=11)
        for it in items:
            if it.task == "math":
                self.assertFalse(V.verify(it.verify, "The answer is -1234567.").ok)
                break
        for it in items:
            if it.verify["kind"] == "code_bugfix":
                self.assertFalse(V.verify(it.verify, f"```python\n{it.verify['buggy']}```").ok)
                break


# ---- teacher ---------------------------------------------------------------


class TeacherParsingTests(unittest.TestCase):
    def test_accept_plain(self):
        v = T.parse_verdict('{"verdict": "accept", "issues": []}')
        self.assertEqual(v["verdict"], "accept")
        self.assertEqual(v["issues"], [])

    def test_fenced_with_prose(self):
        text = 'Here is my judgement:\n```json\n{"verdict": "fix", "issues": ["sign error"], "corrected_reasoning": "redo", "corrected_answer": "42"}\n```\nDone.'
        v = T.parse_verdict(text)
        self.assertEqual(v["verdict"], "fix")
        self.assertEqual(v["corrected_answer"], "42")
        self.assertEqual(v["corrected_reasoning"], "redo")

    def test_reject_and_string_issues(self):
        v = T.parse_verdict('{"verdict": "REJECT", "issues": "task is ambiguous"}')
        self.assertEqual(v["verdict"], "reject")
        self.assertEqual(v["issues"], ["task is ambiguous"])

    def test_invalid_verdicts_raise(self):
        for bad in (
            '{"verdict": "maybe"}',
            'not json at all',
            '{"issues": []}',
            '{"verdict": "fix", "issues": []}',
            '{"verdict": "accept", "issues": 3}',
            '',
        ):
            with self.assertRaises(ValueError, msg=bad):
                T.parse_verdict(bad)

    def test_messages_include_verifier_and_trace(self):
        msgs = T.build_teacher_messages("math", "What is 1+1?", "1+1=2", {"ok": True, "verifier": "math_exact"})
        self.assertEqual(msgs[0]["role"], "system")
        self.assertIn("What is 1+1?", msgs[1]["content"])
        self.assertIn("1+1=2", msgs[1]["content"])
        self.assertIn("math_exact", msgs[1]["content"])


class TeacherClientTests(unittest.TestCase):
    def test_verdict_call_and_meta(self):
        client, calls = make_teacher([{"verdict": "accept", "issues": []}])
        v = client.verdict("math", "What is 2+2?", "2+2=4", {"ok": True})
        self.assertEqual(v["verdict"], "accept")
        self.assertEqual(v["_meta"]["response_model"], "resp-model")
        self.assertEqual(calls[0]["url"], T.DEFAULT_TEACHER_BASE_URL + "/chat/completions")
        self.assertEqual(calls[0]["payload"]["model"], T.DEFAULT_TEACHER_MODEL)
        self.assertEqual(client.stats["calls"], 1)

    def test_concurrency_cap_is_four(self):
        c = T.TeacherClient(max_concurrency=9)
        self.assertEqual(c.max_concurrency, 4)
        self.assertTrue(c.concurrency_clamped)
        self.assertEqual(T.TeacherClient(max_concurrency=2).max_concurrency, 2)

    def test_retry_then_success(self):
        seq = [(500, {"error": "boom"}), (429, {}), (200, {"choices": [{"message": {"content": '{"verdict": "accept", "issues": []}'}}]})]
        sleeps = []
        calls = []

        def transport(url, payload, timeout):
            calls.append(payload)
            return seq[len(calls) - 1]

        c = T.TeacherClient(transport=transport, sleep=sleeps.append, max_retries=3, backoff=2.0)
        v = c.verdict("math", "p", "t", {"ok": True})
        self.assertEqual(v["verdict"], "accept")
        self.assertEqual(len(calls), 3)
        self.assertEqual(sleeps, [2.0, 4.0])
        self.assertEqual(c.stats["retries"], 2)
        self.assertEqual(v["_meta"]["attempts"], 3)

    def test_non_retryable_status_raises(self):
        c = T.TeacherClient(transport=lambda u, p, t: (400, {"error": "bad"}), sleep=lambda s: None)
        with self.assertRaises(T.TeacherError):
            c.verdict("math", "p", "t", {"ok": True})
        self.assertEqual(c.stats["calls"], 0)

    def test_retries_exhausted_raises(self):
        c = T.TeacherClient(transport=lambda u, p, t: (503, {}), sleep=lambda s: None, max_retries=2)
        with self.assertRaises(T.TeacherError):
            c.verdict("math", "p", "t", {"ok": True})

    def test_invalid_verdict_content_retried_then_raises(self):
        calls = []

        def transport(url, payload, timeout):
            calls.append(payload)
            return 200, {"choices": [{"message": {"content": "I think the trace is fine."}}]}

        c = T.TeacherClient(transport=transport, sleep=lambda s: None, max_retries=1)
        with self.assertRaises(T.TeacherError):
            c.verdict("math", "p", "t", {"ok": True})
        self.assertEqual(len(calls), 2)
        self.assertEqual(c.stats["invalid_verdicts"], 2)

    def test_time_budget(self):
        c = T.TeacherClient(transport=lambda u, p, t: (200, {}), time_budget_s=0)
        with self.assertRaises(T.TeacherBudgetExceeded):
            c.verdict("math", "p", "t", {"ok": True})

    def test_reasoning_effort_recorded_in_payload(self):
        client, calls = make_teacher([{"verdict": "accept", "issues": []}])
        client.reasoning_effort = "low"
        client.verdict("math", "p", "t", {"ok": True})
        self.assertEqual(calls[0]["payload"]["reasoning_effort"], "low")


# ---- sampler ---------------------------------------------------------------


class SamplerTests(unittest.TestCase):
    def test_sample_shape_and_payload(self):
        c, calls = make_sampler(default_answer="42")
        samples = c.sample("What is 6*7?")
        self.assertEqual(len(samples), 4)
        s0 = samples[0]
        self.assertEqual(s0.reasoning, "reasoning about it")
        self.assertEqual(s0.answer, "42")
        payload = calls[0]["payload"]
        self.assertEqual(payload["n"], 4)
        self.assertEqual(payload["temperature"], 0.8)
        self.assertEqual(payload["top_p"], 0.95)
        self.assertEqual(calls[0]["url"], S.DEFAULT_SAMPLER_BASE_URL + "/chat/completions")

    def test_k_range(self):
        with self.assertRaises(ValueError):
            S.SamplerClient(k=3)
        with self.assertRaises(ValueError):
            S.SamplerClient(k=9)

    def test_split_trace(self):
        self.assertEqual(S.split_trace("plain answer"), ("", "plain answer"))
        self.assertEqual(S.split_trace("<think>step 1</think>\n42"), ("step 1", "42"))

    def test_identity_zero_init_and_adapter_hash(self):
        c = S.SamplerClient()
        ident = c.identity()
        self.assertTrue(ident["adapter"]["zero_init"])
        self.assertIsNone(ident["adapter"]["sha256"])
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "adapter.safetensors"
            p.write_bytes(b"fake-weights")
            ident2 = S.SamplerClient(adapter_path=str(p), passes=2).identity()
            self.assertFalse(ident2["adapter"]["zero_init"])
            self.assertEqual(ident2["adapter"]["sha256"], hashlib.sha256(b"fake-weights").hexdigest())
            self.assertEqual(ident2["passes"], 2)
        with self.assertRaises(FileNotFoundError):
            S.adapter_identity("/nonexistent/adapter.safetensors")

    def test_empty_choices_raises(self):
        c = S.SamplerClient(transport=lambda u, p, t: (200, {"choices": []}))
        with self.assertRaises(S.SamplerError):
            c.sample("hi")

    def test_http_error_raises(self):
        c = S.SamplerClient(transport=lambda u, p, t: (503, {"error": "down"}))
        with self.assertRaises(S.SamplerError):
            c.sample("hi")
        self.assertEqual(c.stats["errors"], 1)


    def _n1_only_transport(self):
        """Stub for a server that 400s n>1 like :8011; n=1 requests answer one sample each."""
        calls = []

        def transport(url, payload, timeout):
            calls.append(payload)
            if payload.get("n", 1) != 1:
                return 400, {"error": {"message": "n: only 1 choice per request, not 4"}}
            i = sum(1 for p in calls if p.get("n") == 1)
            return 200, {
                "choices": [{"message": {"content": f"<think>r{i}</think>\nans{i}"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 10 + i},
            }

        return transport, calls

    def test_n_gt1_400_falls_back_to_n1_sequential(self):
        transport, calls = self._n1_only_transport()
        c = S.SamplerClient(k=4, transport=transport, seed=100)
        samples = c.sample("What is 6*7?")
        self.assertEqual([s.index for s in samples], [0, 1, 2, 3])
        self.assertEqual([s.answer for s in samples], ["ans1", "ans2", "ans3", "ans4"])
        self.assertEqual([s.reasoning for s in samples], ["r1", "r2", "r3", "r4"])
        self.assertEqual([s.tokens for s in samples], [11, 12, 13, 14])  # per-request usage
        self.assertEqual([p["n"] for p in calls], [4, 1, 1, 1, 1])
        self.assertEqual([p.get("seed") for p in calls], [100, 100, 101, 102, 103])
        self.assertEqual(c.stats["requests"], 5)  # the rejected n=4 attempt + the 4 n=1 requests
        self.assertEqual(c.stats["samples"], 4)  # one count per logical sample
        self.assertEqual(c.stats["errors"], 0)  # recovered 400 is not an error
        self.assertEqual(c.stats["fallback_n1"], 1)
        self.assertEqual(c.stats["completion_tokens"], 11 + 12 + 13 + 14)

    def test_sequential_fallback_remembered(self):
        transport, calls = self._n1_only_transport()
        c = S.SamplerClient(k=4, transport=transport)
        c.sample("first prompt")
        self.assertEqual([p["n"] for p in calls], [4, 1, 1, 1, 1])
        samples = c.sample("second prompt")
        self.assertEqual([p["n"] for p in calls[5:]], [1, 1, 1, 1])  # no second n=4 probe
        self.assertEqual(len(samples), 4)
        self.assertEqual(samples[0].answer, "ans5")
        self.assertEqual(c.stats["requests"], 9)
        self.assertEqual(c.stats["samples"], 8)
        self.assertEqual(c.stats["fallback_n1"], 1)  # counted once per switch, not per request

    def test_fallback_midway_error_raises(self):
        calls = []

        def transport(url, payload, timeout):
            calls.append(payload)
            if payload.get("n", 1) != 1:
                return 400, {"error": {"message": "n: only 1 choice per request, not 4"}}
            if sum(1 for p in calls if p.get("n") == 1) == 3:
                return 500, {"error": "boom"}
            return 200, {"choices": [{"message": {"content": "ok"}}]}

        c = S.SamplerClient(k=4, transport=transport)
        with self.assertRaises(S.SamplerError):
            c.sample("hi")
        self.assertEqual(c.stats["requests"], 4)
        self.assertEqual(c.stats["samples"], 0)
        self.assertEqual(c.stats["errors"], 1)

    def test_other_400_still_raises(self):
        c = S.SamplerClient(k=4, transport=lambda u, p, t: (400, {"error": "bad request"}))
        with self.assertRaises(S.SamplerError):
            c.sample("hi")
        self.assertEqual(c.stats["errors"], 1)
        self.assertEqual(c.stats["samples"], 0)
        self.assertEqual(c.stats["fallback_n1"], 0)

    def test_reasoning_content_builds_full_teacher_trace(self):
        def transport(url, payload, timeout):
            return 200, {
                "choices": [
                    {"message": {"content": "42", "reasoning_content": "6*7 = 42"}, "finish_reason": "stop"}
                ],
                "usage": {"completion_tokens": 9},
            }

        c = S.SamplerClient(k=4, transport=transport)
        s = c.sample("What is 6*7?")[0]
        self.assertEqual(s.text, "<think>6*7 = 42</think>\n42")
        self.assertEqual(s.reasoning, "6*7 = 42")
        self.assertEqual(s.answer, "42")
        self.assertEqual(s.tokens, 9)

    def test_fallback_wraps_reasoning_content(self):
        seen = []

        def transport(url, payload, timeout):
            if payload.get("n", 1) != 1:
                return 400, {"error": {"message": "n: only 1 choice per request, not 4"}}
            seen.append(payload)
            i = len(seen)
            return 200, {
                "choices": [
                    {"message": {"content": f"ans{i}", "reasoning_content": f"why {i}"}, "finish_reason": "stop"}
                ]
            }

        c = S.SamplerClient(k=4, transport=transport)
        samples = c.sample("q")
        self.assertEqual(len(samples), 4)
        for i, s in enumerate(samples):
            self.assertEqual(s.reasoning, f"why {i + 1}")
            self.assertEqual(s.answer, f"ans{i + 1}")
            self.assertEqual(s.text, f"<think>why {i + 1}</think>\nans{i + 1}")


# ---- build -----------------------------------------------------------------


class BuildTests(unittest.TestCase):
    def _cfg(self, out: Path, n: int = 4, **kw) -> B.BuildConfig:
        base = dict(out=out, n=n, concurrency=2, k=4, seed=0)
        base.update(kw)
        return B.BuildConfig(**base)

    def test_dry_run_touches_no_network(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "dry"
            cfg = self._cfg(out, n=10, dry_run=True)

            def boom(*a, **k):
                raise AssertionError("transport must not be called in dry-run")

            sampler = S.SamplerClient(k=4, transport=boom)
            teacher = T.TeacherClient(transport=boom)
            summary = B.run_build(cfg, sampler=sampler, teacher=teacher)
            self.assertTrue(summary["dry_run"])
            self.assertEqual(summary["items_written"], 0)
            self.assertEqual((out / "items.jsonl").read_text(), "")
            rep = json.loads((out / "dedup_report.json").read_text())
            self.assertTrue(rep["dry_run"])
            self.assertEqual(rep["pool"]["n_tasks"], 10)
            self.assertEqual(sum(rep["pool"]["buckets"].values()), 10)
            self.assertTrue((out / "run.log").read_text().strip())
            self.assertTrue((out / "run_summary.json").exists())

    def test_end_to_end_all_accept(self):
        tasks = P.sample_tasks(4, seed=0)
        answers = {t.prompt: correct_answer_for(t) for t in tasks}
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "run"
            sampler, _ = make_sampler(answers, k=4)
            teacher, tcalls = make_teacher([{"verdict": "accept", "issues": []}])
            summary = B.run_build(self._cfg(out, n=4), sampler=sampler, teacher=teacher)
            self.assertEqual(summary["items_written"], 16)  # 4 tasks x k=4 passing samples
            self.assertEqual(summary["origins"][B.ORIGIN_GLUMMER], 16)
            self.assertEqual(summary["origins"][B.ORIGIN_CORRECTED], 0)
            lines = (out / "items.jsonl").read_text().strip().splitlines()
            self.assertEqual(len(lines), 16)
            for line in lines:
                item = json.loads(line)
                self.assertEqual(set(item), {"task", "prompt", "reasoning", "answer", "source", "meta"})
                meta = item["meta"]
                self.assertEqual(meta["prompt_sha256"], hashlib.sha256(item["prompt"].encode()).hexdigest())
                self.assertIn("sampler", meta)
                self.assertIn("adapter", meta)
                self.assertTrue(meta["adapter"]["zero_init"])
                self.assertEqual(meta["teacher"]["model"], T.DEFAULT_TEACHER_MODEL)
                self.assertEqual(meta["teacher"]["verdict"]["verdict"], "accept")
                self.assertTrue(meta["verifier"]["ok"])
                self.assertEqual(item["reasoning"], "reasoning about it")
            rep = json.loads((out / "dedup_report.json").read_text())
            self.assertEqual(rep["posthoc"]["n_items"], 16)
            self.assertEqual(rep["posthoc"]["n_rejected"], 0)
            self.assertTrue(tcalls)
            self.assertTrue((out / "run.log").read_text().strip())

    def test_teacher_fix_reverified_and_tagged(self):
        tasks = P.sample_tasks(4, seed=0)
        math_task = next(t for t in tasks if t.verify["kind"] == "math_exact")
        right = math_task.verify["answer"]
        answers = {t.prompt: correct_answer_for(t) for t in tasks}
        answers[math_task.prompt] = "The answer is 999999."
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "fix"
            sampler, _ = make_sampler(answers, k=4)
            def judge(payload):
                if "999999" in payload["messages"][1]["content"]:
                    return {
                        "verdict": "fix",
                        "issues": ["wrong arithmetic"],
                        "corrected_reasoning": "redo the sum",
                        "corrected_answer": f"The answer is {right}.",
                    }
                return {"verdict": "accept", "issues": []}

            teacher, _ = make_teacher([judge])
            summary = B.run_build(self._cfg(out, n=4), sampler=sampler, teacher=teacher)
            self.assertEqual(summary["origins"][B.ORIGIN_CORRECTED], 4)
            self.assertEqual(summary["origins"][B.ORIGIN_GLUMMER], 12)
            item = next(
                json.loads(l) for l in (out / "items.jsonl").read_text().splitlines()
                if json.loads(l)["meta"]["origin"] == B.ORIGIN_CORRECTED
            )
            self.assertEqual(item["answer"], f"The answer is {right}.")
            self.assertEqual(item["reasoning"], "redo the sum")
            self.assertEqual(item["meta"]["origin"], B.ORIGIN_CORRECTED)
            self.assertTrue(item["meta"]["verifier"]["ok"])

    def test_teacher_fix_failing_reverify_is_dropped(self):
        tasks = P.sample_tasks(4, seed=0)
        math_task = next(t for t in tasks if t.verify["kind"] == "math_exact")
        answers = {t.prompt: correct_answer_for(t) for t in tasks}
        answers[math_task.prompt] = "The answer is 999999."
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "badfix"
            sampler, _ = make_sampler(answers, k=4)
            def judge(payload):
                if "999999" in payload["messages"][1]["content"]:
                    return {"verdict": "fix", "issues": ["x"], "corrected_answer": "The answer is 8888888."}
                return {"verdict": "accept", "issues": []}

            teacher, _ = make_teacher([judge])
            summary = B.run_build(self._cfg(out, n=4), sampler=sampler, teacher=teacher)
            self.assertEqual(summary["origins"][B.ORIGIN_CORRECTED], 0)
            self.assertGreaterEqual(summary["dropped"], 4)
            self.assertEqual(summary["items_written"], 12)

    def test_teacher_accept_with_failed_verifier_dropped(self):
        tasks = P.sample_tasks(4, seed=0)
        math_task = next(t for t in tasks if t.verify["kind"] == "math_exact")
        answers = {t.prompt: correct_answer_for(t) for t in tasks}
        answers[math_task.prompt] = "The answer is 999999."
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "contra"
            sampler, _ = make_sampler(answers, k=4)
            teacher, _ = make_teacher([{"verdict": "accept", "issues": []}])
            summary = B.run_build(self._cfg(out, n=4), sampler=sampler, teacher=teacher)
            self.assertEqual(summary["items_written"], 12)  # the 4 math samples are dropped
            self.assertGreaterEqual(summary["dropped"], 4)

    def test_teacher_reject_dropped(self):
        tasks = P.sample_tasks(4, seed=0)
        answers = {t.prompt: correct_answer_for(t) for t in tasks}
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "rej"
            sampler, _ = make_sampler(answers, k=4)
            teacher, _ = make_teacher([{"verdict": "reject", "issues": ["broken task"]}])
            summary = B.run_build(self._cfg(out, n=4), sampler=sampler, teacher=teacher)
            self.assertEqual(summary["items_written"], 0)
            self.assertEqual(summary["teacher_calls"], 16)

    def test_dedup_pre_gate_drops_contaminated_task(self):
        tasks = P.sample_tasks(4, seed=0)
        answers = {t.prompt: correct_answer_for(t) for t in tasks}
        with tempfile.TemporaryDirectory() as td:
            bdir = Path(td) / "bench"
            bdir.mkdir()
            (bdir / "bench.jsonl").write_text(json.dumps({"prompt": tasks[0].prompt}) + "\n", encoding="utf-8")
            out = Path(td) / "dedup"
            sampler, _ = make_sampler(answers, k=4)
            teacher, _ = make_teacher([{"verdict": "accept", "issues": []}])
            cfg = self._cfg(out, n=4, benchmark_dir=bdir)
            summary = B.run_build(cfg, sampler=sampler, teacher=teacher)
            self.assertEqual(summary["items_written"], 12)  # 3 remaining tasks x k=4
            prompts = [json.loads(l)["prompt"] for l in (out / "items.jsonl").read_text().splitlines()]
            self.assertNotIn(tasks[0].prompt, prompts)
            rep = json.loads((out / "dedup_report.json").read_text())
            self.assertEqual(rep["pre_gate"]["n_rejected"], 1)

    def test_budget_exceeded_aborts(self):
        tasks = P.sample_tasks(2, seed=0)
        answers = {t.prompt: correct_answer_for(t) for t in tasks}
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "budget"
            sampler, _ = make_sampler(answers, k=4)
            teacher = T.TeacherClient(transport=lambda u, p, t: (200, {}), time_budget_s=0)
            summary = B.run_build(self._cfg(out, n=2), sampler=sampler, teacher=teacher)
            self.assertIsNotNone(summary["aborted"])
            self.assertEqual(summary["items_written"], 0)
            self.assertTrue((out / "run_summary.json").exists())

    def test_verifier_stats_count_raw_samples(self):
        tasks = P.sample_tasks(4, seed=0)
        math_task = next(t for t in tasks if t.verify["kind"] == "math_exact")
        answers = {t.prompt: correct_answer_for(t) for t in tasks}
        answers[math_task.prompt] = "The answer is 999999."
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "stats"
            sampler, _ = make_sampler(answers, k=4)
            teacher, _ = make_teacher([{"verdict": "accept", "issues": []}])
            summary = B.run_build(self._cfg(out, n=4), sampler=sampler, teacher=teacher)
            vs = summary["verifier_stats"]
            self.assertEqual(vs["raw_samples"], 16)  # 4 tasks x k=4 raw samples, one count per verify() call
            self.assertEqual(vs["raw_passed"], 12)
            self.assertEqual(vs["raw_failed"], 4)
            self.assertAlmostEqual(vs["raw_pass_rate"], 0.75)
            self.assertEqual(vs["by_verifier"]["math_exact"], {"n": 4, "passed": 0})
            self.assertEqual(sum(v["n"] for v in vs["by_verifier"].values()), 16)
            self.assertEqual(sum(v["passed"] for v in vs["by_verifier"].values()), 12)
            on_disk = json.loads((out / "run_summary.json").read_text())
            self.assertEqual(on_disk["verifier_stats"], vs)
            self.assertEqual(on_disk["sampler_stats"]["samples"], 16)

    def test_verifier_stats_exclude_teacher_fix_reverify(self):
        tasks = P.sample_tasks(4, seed=0)
        math_task = next(t for t in tasks if t.verify["kind"] == "math_exact")
        right = math_task.verify["answer"]
        answers = {t.prompt: correct_answer_for(t) for t in tasks}
        answers[math_task.prompt] = "The answer is 999999."

        def judge(payload):
            if "999999" in payload["messages"][1]["content"]:
                return {
                    "verdict": "fix",
                    "issues": ["wrong arithmetic"],
                    "corrected_reasoning": "redo the sum",
                    "corrected_answer": f"The answer is {right}.",
                }
            return {"verdict": "accept", "issues": []}

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "fixstats"
            sampler, _ = make_sampler(answers, k=4)
            teacher, _ = make_teacher([judge])
            summary = B.run_build(self._cfg(out, n=4), sampler=sampler, teacher=teacher)
            vs = summary["verifier_stats"]
            self.assertEqual(vs["raw_samples"], 16)
            self.assertEqual(vs["raw_passed"], 12)
            self.assertEqual(vs["raw_failed"], 4)
            self.assertEqual(summary["origins"][B.ORIGIN_CORRECTED], 4)

    def test_cli_dry_run(self):
        import contextlib
        import io

        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "cli"
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                rc = B.main(["--out", str(out), "--n", "6", "--concurrency", "4", "--dry-run"])
            self.assertEqual(rc, 0)
            rep = json.loads((out / "dedup_report.json").read_text())
            self.assertTrue(rep["dry_run"])
            self.assertTrue((out / "run.log").exists())
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            self.assertEqual(B.main(["--out", td, "--n", "2", "--concurrency", "9", "--dry-run"]), 2)


if __name__ == "__main__":
    unittest.main()
