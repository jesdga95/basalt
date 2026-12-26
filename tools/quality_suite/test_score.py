"""Tests for tools/quality_suite: the scorer's KLD, top-1 and PPL on a toy reference with known values, the Basalt rows
reader, the role masks (Gemma 4, Qwen4, MiniCPM5) and the smoke slice. CPU only; vLLM is not needed."""
import json
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.numpy import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import score  # noqa: E402

# Two conversations: BOS plus assistant tokens (roles 0 1 1 1 and 0 1 1). Rows exist where the next token has a role.
TOKENS = np.array([2, 10, 11, 12, 2, 10, 13], dtype=np.int32)
ROLES = np.array([0, 1, 1, 1, 0, 1, 1], dtype=np.uint8)
CONV_OFF = np.array([0, 4, 7], dtype=np.int64)
ROWS = [0, 1, 2, 4, 5]          # global positions of the rows (distribution over token i+1)
REF_P = (0.6, 0.3)              # stored probabilities of ids 10 and 11; leftover 0.1
REF_ID = (10, 11)


def write_reference(path):
    n = len(TOKENS)
    row_off = np.zeros(n + 1, dtype=np.int64)
    for i in range(n):
        row_off[i + 1] = row_off[i] + (2 if i in ROWS else 0)
    topk_ids = np.array(REF_ID * len(ROWS), dtype=np.int32)
    topk_lp = np.log(np.array(REF_P * len(ROWS))).astype(np.float32)
    leftover = np.zeros(n, dtype=np.float32)
    leftover[ROWS] = 0.1
    save_file(dict(tokens=TOKENS, roles=ROLES, conv_off=CONV_OFF, row_off=row_off, topk_ids=topk_ids, topk_lp=topk_lp,
                   leftover=leftover), str(path))


def write_test_bin(path, test_p, test_left, top1):
    """llama_project's output: per row k float log-probs, the leftover, the argmax (int32)."""
    out = bytearray()
    for p, left, t in zip(test_p, test_left, top1):
        out += np.log(np.array(p, dtype=np.float64)).astype(np.float32).tobytes()
        out += np.float32(left).tobytes() + np.int32(t).tobytes()
    Path(path).write_bytes(bytes(out))


def kld(p, left_p, q, left_q):
    p, q = np.array(p), np.array(q)
    return float((p * np.log(p / q)).sum() + left_p * np.log(left_p / left_q))


class ScorerTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.ref = Path(self.dir.name) / "ref.safetensors"
        write_reference(self.ref)

    def tearDown(self):
        self.dir.cleanup()

    def stats(self, d, boot=50):
        pr = score.per_row(d)
        out, info = score.summarize(d, pr, d["role"] == 1, boot)
        return pr, out, info

    def test_slim_uses_target_roles_and_includes_the_cutoff(self):
        ref = load_file(self.ref)
        ref["roles"][[2, 5]] = 2
        ref["topk_lp"][4:6] = np.log([0.5, 0.4])
        save_file(ref, self.ref, metadata={"model": "test"})
        path = self.ref.with_name("slim.safetensors")
        tau = 1 - np.exp(np.float64(ref["topk_lp"][0]))
        for cap, lens, indices in [(2, [1, 0, 2, 0, 0, 1, 0], [0, 4, 5, 8]), (1, [1, 0, 1, 0, 0, 1, 0], [0, 4, 8])]:
            subprocess.run([sys.executable, Path(score.__file__).with_name("slim_ref.py"), self.ref, path,
                            "--tau", str(tau), "--cap", str(cap)], check=True)
            out = load_file(path)
            np.testing.assert_array_equal(np.diff(out["row_off"]), lens)
            for key in ("topk_ids", "topk_lp"):
                np.testing.assert_array_equal(out[key], ref[key][indices])
            left = 1 - np.exp(ref["topk_lp"][4:4 + cap].astype(np.float64)).sum()
            np.testing.assert_array_equal(out["leftover"], np.array([tau, 0, left, 0, 0, tau, 0], np.float32))
            with safe_open(path, "np") as f:
                self.assertEqual(f.metadata()["model"], "test")
                self.assertEqual(json.loads(f.metadata()["slimmed"]), {"roles": [1], "tau": tau, "cap": cap})

    def test_basalt_refuses_a_later_target_mismatch_for_text_and_binary(self):
        for binary in (0, 16):
            with self.subTest(binary=binary):
                path = Path(self.dir.name) / "conv.out"
                if binary:
                    lp = np.zeros(binary, dtype=np.float32).tobytes()
                    path.write_bytes(b"".join(np.int64(i).tobytes() + np.int32(t).tobytes() + lp
                                              for i, t in enumerate((10, 99, 12))))
                else:
                    path.write_text("0 10 0 0 10:-1\n1 99 0 0 10:-1\n2 12 0 0 10:-1\n")
                with self.assertRaisesRegex(ValueError, r"conversation 0.*position 1 has target 99, expected 11"):
                    score.load_basalt(self.ref, [path], binary=binary, sel=[0])

    def test_basalt_refuses_incomplete_binary_and_duplicate_positions(self):
        path = Path(self.dir.name) / "conv.out"
        path.write_bytes(b"partial")
        with self.assertRaisesRegex(ValueError, "incomplete binary record"):
            score.load_basalt(self.ref, [path], binary=16, sel=[0])
        path.write_text("0 10 0 0 10:-1\n0 10 0 0 10:-1\n")
        with self.assertRaisesRegex(ValueError, "duplicate position 0"):
            score.load_basalt(self.ref, [path], sel=[0])

    def test_basalt_detects_target_indices(self):
        path = Path(self.dir.name) / "conv.out"
        path.write_text("1 10 0 0 10:-1\n2 11 0 0 10:-1\n3 12 0 0 10:-1\n")
        data = score.load_basalt(self.ref, [path], sel=[0])
        self.assertEqual(data["rows"].tolist(), [0, 1, 2])

    def test_basalt_requires_an_explicit_position_when_both_match(self):
        ref = load_file(str(self.ref))
        ref["tokens"][:4] = 10
        save_file(ref, str(self.ref))
        path = Path(self.dir.name) / "conv.out"
        path.write_text("".join(f"{i} 10 0 0 10:-1 11:-2\n" for i in range(4)))
        with self.assertRaisesRegex(ValueError, "ambiguous positions"):
            score.load_basalt(self.ref, [path], sel=[0])
        for position in ("source", "target"):
            with self.subTest(position=position):
                data = score.load_basalt(self.ref, [path], sel=[0], position=position)
                self.assertEqual(data["rows"].tolist(), [0, 1, 2])

    def test_identical_model_has_zero_kld_and_full_top1(self):
        test = Path(self.dir.name) / "same.bin"
        write_test_bin(test, [REF_P] * 5, [0.1] * 5, [10] * 5)
        pr, out, info = self.stats(score.load(str(self.ref), str(test)))
        self.assertEqual(info["n_rows"], 5)
        self.assertEqual(info["n_convs"], 2)
        self.assertAlmostEqual(out["KLD"][0], 0.0, places=6)
        self.assertAlmostEqual(out["top1"][0], 1.0)
        self.assertAlmostEqual(out["ppl_ratio"][0], 1.0, places=6)

    def test_known_kld_top1_and_ppl_ratio(self):
        q = [(0.5, 0.3)] * 3 + [(0.6, 0.25)] * 2   # leftovers 0.2 and 0.15
        left = [0.2] * 3 + [0.15] * 2
        top1 = [10, 10, 11, 10, 10]                 # reference top is id 10: 4 of 5 agree
        test = Path(self.dir.name) / "q.bin"
        write_test_bin(test, q, left, top1)
        pr, out, info = self.stats(score.load(str(self.ref), str(test)))
        want = [kld(REF_P, 0.1, a, b) for a, b in zip(q, left)]
        np.testing.assert_allclose(pr["kld"], want, rtol=1e-5)
        self.assertAlmostEqual(out["KLD"][0], float(np.mean(want)), places=6)
        self.assertAlmostEqual(out["top1"][0], 0.8)
        # targets are 10, 11, 12, 10, 13: rows 0 and 3 (id 10) and row 1 (id 11) are inside the stored ids
        self.assertEqual(list(pr["has"]), [True, True, False, True, False])
        want_ln = (np.log(0.6 / 0.5) + np.log(0.3 / 0.3) + np.log(0.6 / 0.6)) / 3
        self.assertAlmostEqual(out["ln_ppl_ratio"][0], float(want_ln), places=6)
        self.assertAlmostEqual(out["ppl_ratio"][0], float(np.exp(want_ln)), places=6)
        self.assertAlmostEqual(pr["dp"][0], 0.5 - 0.6, places=6)

    def test_paired_difference_is_exact(self):
        a, b = Path(self.dir.name) / "a.bin", Path(self.dir.name) / "b.bin"
        write_test_bin(a, [(0.5, 0.3)] * 5, [0.2] * 5, [10] * 5)
        write_test_bin(b, [(0.55, 0.3)] * 5, [0.15] * 5, [10, 10, 10, 11, 11])
        dA, dB = score.load(str(self.ref), str(a)), score.load(str(self.ref), str(b))
        mask = dA["role"] == 1
        res = score.paired(dA, score.per_row(dA), dB, score.per_row(dB), mask, 50)
        self.assertAlmostEqual(res["KLD"]["diff"], res["KLD"]["A"] - res["KLD"]["B"], places=9)
        self.assertAlmostEqual(res["top1"]["A"], 1.0)
        self.assertAlmostEqual(res["top1"]["B"], 0.6)

    def test_paired_mode_reads_both_builds_as_basalt_rows(self):
        def write(name, q):   # per row ((id, p), (id, p)), the likeliest first; one file per conversation
            files = []
            for c, rows in enumerate([[0, 1, 2], [3, 4]]):
                f = Path(self.dir.name) / f"{name}_{c}.txt"
                f.write_text("".join(f"{ROWS[r] - int(CONV_OFF[c])} {int(TOKENS[ROWS[r] + 1])} 0.0 0.0 "
                                     + " ".join(f"{i}:{np.log(p):.9f}" for i, p in q[r]) + "\n" for r in rows))
                files.append(str(f))
            return files
        a = write("a", [((10, 0.5), (11, 0.3))] * 5)
        b = write("b", [((10, 0.55), (11, 0.3))] * 3 + [((11, 0.5), (10, 0.35))] * 2)   # B's top is id 11 in conversation 1
        ka, kb0, kb1 = kld(REF_P, 0.1, (0.5, 0.3), 0.2), kld(REF_P, 0.1, (0.55, 0.3), 0.15), kld(REF_P, 0.1, (0.35, 0.5), 0.15)
        out = Path(self.dir.name) / "out.json"
        for extra, n, kb, top1_b in (([], 2, (3 * kb0 + 2 * kb1) / 5, 0.6), (["--smoke"], 1, kb0, 1.0)):   # smoke: conversation 0
            with self.subTest(extra=extra):
                r = subprocess.run([sys.executable, str(Path(score.__file__)), str(self.ref), "--basalt", *a[:n], "--basalt2", *b[:n],
                                    "--boot", "50", "--json", str(out), *extra], capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                res = json.loads(out.read_text())["paired"]
                self.assertAlmostEqual(res["KLD"]["A"], ka, places=6)
                self.assertAlmostEqual(res["KLD"]["B"], kb, places=6)
                self.assertAlmostEqual(res["KLD"]["diff"], ka - kb, places=6)
                self.assertAlmostEqual(res["top1"]["A"], 1.0)
                self.assertAlmostEqual(res["top1"]["B"], top1_b)

    def test_basalt_target_below_test_topk(self):
        path = Path(self.dir.name) / "conv_0.txt"
        lines = [f"{i} {target} {np.log(prob):.9f} 0 99:{np.log(0.4):.9f} 11:{np.log(0.35):.9f}"
                 for i, (target, prob) in enumerate([(10, 0.01), (11, 0.35), (12, 0.01)])]
        path.write_text("\n".join(lines) + "\n")
        d = score.load_basalt(str(self.ref), [path], sel=[0])
        pr = score.per_row(d)
        self.assertAlmostEqual(pr["kld"][0], kld(REF_P, 0.1, (0.01, 0.35), 0.64), places=6)
        self.assertAlmostEqual(pr["nllq"][0], -np.log(0.01), places=6)
        np.testing.assert_allclose(np.exp(d["tlp"][::2]), [0.01, 0.35, 0.35], rtol=1e-6)
        self.assertEqual(d["ttop1"].tolist(), [99] * 3)
        self.assertEqual(pr["has"].tolist(), [True, True, False])

    def test_basalt_rows_match_the_binary_path(self):
        q = [(0.5, 0.3)] * 3 + [(0.6, 0.25)] * 2
        left = [0.2] * 3 + [0.15] * 2
        test = Path(self.dir.name) / "q.bin"
        write_test_bin(test, q, left, [10] * 5)
        want = score.per_row(score.load(str(self.ref), str(test)))["kld"]
        files = []
        for c, rows in enumerate([[0, 1, 2], [3, 4]]):
            f = Path(self.dir.name) / f"conv_{c}.txt"
            lines = []
            for r in rows:
                pos = ROWS[r] - int(CONV_OFF[c])
                target = int(TOKENS[ROWS[r] + 1])
                lp = np.log(np.array(q[r]))
                # pos target lp_target lse id:lp ... (the likeliest first)
                lines.append(f"{pos} {target} 0.0 0.0 10:{lp[0]:.9f} 11:{lp[1]:.9f} 99:-9.0")
            f.write_text("\n".join(lines) + "\n")
            files.append(str(f))
        d = score.load_basalt(str(self.ref), files)
        got = score.per_row(d)
        # a Basalt row's leftover is 1 - sum p over the reference ids, so it equals the test's leftover above
        np.testing.assert_allclose(got["kld"], want, rtol=1e-5)
        self.assertEqual(list(d["ttop1"]), [10] * 5)

    def named(self, d, convs):
        """basalt_score.py's files for `convs` in d: conv_N.txt, the reference's own probabilities on every row."""
        d.mkdir(exist_ok=True)
        files = []
        for c in convs:
            f = d / f"conv_{c:04d}.txt"
            f.write_text("".join(f"{r - int(CONV_OFF[c])} {int(TOKENS[r + 1])} 0.0 0.0 10:{np.log(0.6):.9f} 11:{np.log(0.3):.9f}\n"
                                 for r in ROWS if CONV_OFF[c] <= r < CONV_OFF[c + 1]))
            files.append(str(f))
        return files

    def test_named_files_select_their_conversations_in_any_order(self):
        # basalt_score.py skipped conversation 0 (too long): conv_0001.txt alone scores conversation 1
        one = self.named(Path(self.dir.name) / "a", [1])
        self.assertEqual(score.load_basalt(str(self.ref), one)["rows"].tolist(), [4, 5])
        both = self.named(Path(self.dir.name) / "b", [1, 0])
        d = score.load_basalt(str(self.ref), both)
        self.assertEqual(d["rows"].tolist(), ROWS)
        self.assertAlmostEqual(self.stats(d)[1]["KLD"][0], 0.0, places=6)

    def test_named_files_must_cover_the_selection(self):
        one = self.named(Path(self.dir.name) / "a", [1])
        with self.assertRaisesRegex(ValueError, r"missing \[0\], not selected \[1\]"):
            score.load_basalt(str(self.ref), one, sel=[0])
        twice = one + [str(Path(self.dir.name) / "conv_1.txt")]
        Path(twice[1]).write_text(Path(one[0]).read_text())
        with self.assertRaisesRegex(ValueError, "conversation 1 has more than one file"):
            score.load_basalt(str(self.ref), twice)

    def test_paired_runs_of_different_conversations_are_refused(self):
        a, b = self.named(Path(self.dir.name) / "a", [0, 1]), self.named(Path(self.dir.name) / "b", [1])
        r = subprocess.run([sys.executable, str(Path(score.__file__)), str(self.ref), "--basalt", *a, "--basalt2", *b, "--boot", "50"],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("A and B cover different conversations (2 and 1)", r.stderr)
        r = subprocess.run([sys.executable, str(Path(score.__file__)), str(self.ref), "--basalt", *b, "--basalt2", *b, "--boot", "50"],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("rows=2 conversations=1", r.stdout)
        self.assertIn("note: scoring the 1 of 2 conversations the files name", r.stderr)

    def test_request_positions_are_local_and_skip_empty_rows(self):
        ref = load_file(self.ref)
        ref["row_off"][:] = [0, 2, 2, 3, 3, 3, 5, 5]
        ref["topk_ids"] = np.array([10, 11, 12, 13, 10], np.int32)
        ref["topk_lp"] = np.log([0.6, 0.3, 0.9, 0.6, 0.3]).astype(np.float32)
        ref["leftover"][[1, 4]] = 0
        save_file(ref, self.ref)
        path = self.ref.with_suffix(".bin")
        first = [4, 2, 10, 11, 12, 2, 0, 2, 10, 11, 2, 1, 12]
        second = [3, 2, 10, 13, 1, 1, 2, 13, 10]
        for flags, words in [([], [2] + first + second), (["--smoke"], [1] + first)]:
            subprocess.run([sys.executable, Path(score.__file__).with_name("make_req.py"), self.ref, path, *flags], check=True)
            self.assertEqual(path.read_bytes(), np.array(words, "<i4").tobytes())

    def test_request_cannot_truncate_its_mapped_input(self):
        original = self.ref.read_bytes()
        r = subprocess.run([sys.executable, Path(score.__file__).with_name("make_req.py"), self.ref, self.ref],
                           capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertEqual(self.ref.read_bytes(), original)

    def test_smoke_paired_reads_test2_on_the_slice(self):
        # the smoke slice of the toy reference is conversation 0 (rows 0, 1, 2); both files cover only those rows
        a, b, out = Path(self.dir.name) / "a.bin", Path(self.dir.name) / "b.bin", Path(self.dir.name) / "out.json"
        write_test_bin(a, [(0.5, 0.3)] * 3, [0.2] * 3, [10] * 3)
        write_test_bin(b, [(0.55, 0.3)] * 3, [0.15] * 3, [10, 10, 11])
        r = subprocess.run([sys.executable, str(Path(score.__file__)), str(self.ref), str(a), "--test2", str(b), "--smoke",
                            "--boot", "50", "--json", str(out)], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        res = json.loads(out.read_text())
        self.assertEqual(res["single"]["info"]["n_rows"], 3)
        self.assertAlmostEqual(res["paired"]["top1"]["A"], 1.0)
        self.assertAlmostEqual(res["paired"]["top1"]["B"], 2 / 3)


class RolesTest(unittest.TestCase):
    S = {"<|turn>": 1, "<turn|>": 2, "<|channel>": 3, "<channel|>": 4, "<|tool_response>": 5, "<tool_response|>": 6, "<bos>": 7}
    MODEL = 50

    def test_assistant_span_and_tool_response(self):
        S = self.S
        # bos, user turn, model turn with the empty thought header, text, tool stop token, injected response, text, end of turn
        ids = [S["<bos>"], S["<|turn>"], 40, 41, 42, S["<turn|>"], 43, S["<|turn>"], self.MODEL, 43, S["<|channel>"], 44, S["<channel|>"],
               60, 61, S["<|tool_response>"], 70, 71, S["<tool_response|>"], 62, S["<turn|>"]]
        roles = common.token_roles(ids, S, self.MODEL).tolist()
        self.assertEqual(roles[0], 0)
        self.assertTrue(all(r == 2 for r in roles[1:13]))   # user turn, template and the empty thought header
        self.assertEqual(roles[13:16], [1, 1, 1])             # text and the generated tool-response stop token
        self.assertEqual(roles[16:19], [2, 2, 2])             # the injected response
        self.assertEqual(roles[19:], [1, 1])                  # text and the end of turn

    def test_qwen4_assistant_spans_tool_call_and_tool_turn(self):
        Q = {"<|im_start|>": 1, "<|im_end|>": 2, "<think>": 3, "</think>": 4, "<tool_call>": 5, "<|endoftext|>": 6}
        A, NL, TC_CLOSE = 50, 9, 8
        # system and user turns, assistant turn with the prefilled empty think block, text, a tool call and its <|im_end|>,
        # the tool turn, a second assistant turn
        ids = [1, 40, NL, 41, 2, NL, 1, 42, NL, 43, 2, NL, 1, A, NL, 3, 4, 60, Q["<tool_call>"], 61, TC_CLOSE, 2, NL,
               1, 44, NL, 70, NL, 2, NL, 1, A, NL, 3, 4, 62, 2, NL]
        roles = common.qwen4_roles(ids, Q, A).tolist()
        self.assertTrue(all(r == 2 for r in roles[:17]))       # system, user, the assistant header and the empty think block
        self.assertEqual(roles[17:22], [1] * 5)                # text, the tool call and the <|im_end|> that hands over
        self.assertTrue(all(r == 2 for r in roles[22:35]))     # newline, the tool turn, the next header and think block
        self.assertEqual(roles[35:37], [1, 1])                 # text and the end of turn
        self.assertEqual(roles[37], 2)                         # the newline after <|im_end|>

    def test_minicpm5_prompt_tool_result_and_stops(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "config.json").write_text('{"model_type":"minicpm5_moe"}')
            self.assertEqual(common.chat_family(d), "minicpm5")
        header = [130072, 130071, 220, 8, 130063, 9, 130063]
        hello = [0, 130072, 8448, 220, 36417, 130073, 220] + header
        result = [130072, 8448, 220, 10, 220, 42, 220, 11, 130073, 220] + header
        tok = Mock(bos_token_id=0, eos_token_id=1)
        tok.convert_tokens_to_ids.side_effect = {"<|im_end|>": 130073, "<function": 18}.__getitem__
        tok.apply_chat_template.side_effect = ["hello", "result"]
        tokens = {"<|im_start|>assistant\n<think>\n\n</think>\n\n": header, "hello": hello,
                  "result": [0] + result, "\n": [220]}
        tok.encode.side_effect = lambda text, *, add_special_tokens: ([0] if add_special_tokens else []) + tokens[text]
        chat = common.MiniCPM5Chat(tok)
        messages = [{"role": "user", "content": "Hello"}]
        self.assertEqual(chat.prompt_ids(messages), hello)
        tok.apply_chat_template.assert_called_once_with(messages, tools=None, tokenize=False,
                                                       add_generation_prompt=True, enable_thinking=False)
        turn = chat.next_turn("tool", "42")
        self.assertEqual(turn, [220] + result)
        call = [18, 50, 19, 130073]
        roles = common.chat_roles("minicpm5", tok)
        for reply in ([60, 1], [60, 130073], [60]):
            ids = hello + call + turn + reply
            self.assertEqual(roles(np.asarray(ids)).tolist(), roles(ids).tolist())
            self.assertEqual(roles(ids).tolist(), [0] + [2] * (len(hello) - 1) + [1] * len(call)
                             + [2] * len(turn) + [1] * len(reply))

    def test_minicpm5_continuation(self):
        tok = Mock(eos_token_id=1)
        tok.convert_tokens_to_ids.return_value = 130073
        chat = common.MiniCPM5Chat(tok)
        for stop in chat.stops:
            for text, role in [('mention <function', 'user'), ('<function name="run">', 'user'),
                               ('<function name="other"></function>', 'user'),
                               ('<function name="run"></function>', 'tool')]:
                tok.decode.return_value = text
                c = dict(ids=[], users=['first', 'second'], nuser=1, tools=[{'function': {'name': 'run'}}],
                         tool_resp='42', done=False)
                append = Mock(return_value=[7])
                common.chatml_next(c, [18, stop], chat.stops, chat.has_call, append)
                append.assert_called_once_with(role, '42' if role == 'tool' else 'second')
                self.assertFalse(c['done'])
                if role == 'tool':
                    common.chatml_next(c, [18, stop], chat.stops, chat.has_call, append)
                    self.assertTrue(c['done'])
                    append.assert_called_once()

    def test_smoke_slice(self):
        off = np.cumsum([0] + [100] * 41 + [6000])             # 42 conversations, the last one long
        self.assertEqual(common.smoke_convs(off), [0, 20, 40])
        self.assertEqual(common.smoke_convs(off, stride=20, max_len=50), [])


if __name__ == "__main__":
    unittest.main()
