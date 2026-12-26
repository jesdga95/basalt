from __future__ import annotations

import contextlib
import io
import unittest

from serve.config import (
    CONFIG_VERSION,
    build_parser,
    check_engine_flags,
    model_settings,
    parse_settings,
    sampling_defaults_from_config,
    sampling_items,
    start_items,
)
from serve.engine.flags import flag_value
from serve.tests.test_config import conf, parse


class SamplingOptions(unittest.TestCase):
    """The sampling keys are server options: consumed here, never passed to the engine."""

    def test_unfiltered_penalty(self):
        from serve.config import unfiltered_penalty
        defaults = {"temperature": 1, "repetition_penalty": 1.1, "penalty_last_n": 128, "top_k": -1}
        self.assertTrue(unfiltered_penalty(defaults))
        for change in (dict(top_k=40), dict(top_p=.95), dict(min_p=.1), dict(temperature=0),
                       dict(repetition_penalty=1), dict(penalty_last_n=0)):
            self.assertFalse(unfiltered_penalty({**defaults, **change}))

    def test_command_line_values(self):
        a, _, _, cli_words = parse(["--temperature", "0.8", "--top-k", "20", "--top-p=0.95", "--min-p", "0.05",
                                    "--presence-penalty", "0.5", "--frequency-penalty", "0.1",
                                    "--repetition-penalty", "1.1", "--penalty-last-n", "128", "--seed", "7"])
        self.assertEqual(a.sampling_launch, {"temperature": 0.8, "top_k": 20, "top_p": 0.95, "min_p": 0.05,
                                             "presence_penalty": 0.5, "frequency_penalty": 0.1,
                                             "repetition_penalty": 1.1, "penalty_last_n": 128, "seed": 7})
        self.assertIsInstance(a.sampling_launch["top_k"], int)
        self.assertEqual(cli_words, [])

    def test_none_given_sets_nothing(self):
        self.assertEqual(parse([])[0].sampling_launch, {})

    def test_config_server_section_and_command_line_wins(self):
        cfg = {"server": {"temperature": 0.3, "top-k": 10, "min_p": 0.1}}
        a, _, file_words, cli_words = parse([], cfg)
        self.assertEqual(a.sampling_launch, {"temperature": 0.3, "top_k": 10, "min_p": 0.1})
        self.assertEqual((file_words, cli_words), ([], []))
        a = parse(["--temperature", "0.9"], cfg)[0]
        self.assertEqual(a.sampling_launch, {"temperature": 0.9, "top_k": 10, "min_p": 0.1})
        self.assertEqual(a.sampling_cli, {"temperature"})

    def test_under_engine_in_the_config_applies_to_every_model(self):
        self.assertEqual(parse([], {"engine": {"temperature": 0.5}})[0].temperature, 0.5)

    def test_bad_values(self):
        for flag, bad in (("--temperature", "-1"), ("--temperature", "hot"), ("--temperature", "nan"),
                          ("--top-p", "0"), ("--top-p", "1.5"), ("--min-p", "2"), ("--top-k", "-2"),
                          ("--top-k", "2.5"), ("--presence-penalty", "inf"), ("--repetition-penalty", "0"),
                          ("--penalty-last-n", "-1"), ("--penalty-last-n", "4097"), ("--seed", "1.5")):
            with self.assertRaises(SystemExit, msg=(flag, bad)):
                parse([flag, bad])
        with self.assertRaises(SystemExit):
            parse([], {"server": {"top_k": -5}})

    def test_top_k_minus_one_is_off_and_the_message_says_so(self):
        self.assertEqual(parse(["--top-k", "-1"])[0].sampling_launch, {"top_k": -1})
        with self.assertRaisesRegex(SystemExit, r"sampling\.top_k=-2: expected an integer >= -1 \(0 or -1 = off"):
            sampling_defaults_from_config({"sampling": {"top_k": -2}})

    def test_values_the_engine_honours(self):
        a = parse(["--top-k", "0", "--seed", "0", "--presence-penalty", "-0.5", "--penalty-last-n", "4096"])[0]
        self.assertEqual(a.sampling_launch, {"top_k": 0, "seed": 0, "presence_penalty": -0.5, "penalty_last_n": 4096})
        self.assertEqual(parse(["--top-k", "1000"])[0].sampling_launch, {"top_k": 1000})

    def test_seed_keeps_full_64bit_precision(self):
        from serve.config import checked_sampling
        for exact in (2 ** 53 + 1, 2 ** 64 - 1, -(2 ** 63)):
            a = parse(["--seed", str(exact)])[0]
            self.assertEqual(a.seed, exact)
            self.assertIsInstance(a.seed, int)
            checked_sampling({"seed": exact})
        for huge in (2 ** 64, -(2 ** 63) - 1, 10 ** 400):
            with self.assertRaises(SystemExit, msg=str(huge)):
                parse(["--seed", str(huge)])
            with self.assertRaises(ValueError, msg=str(huge)):
                checked_sampling({"seed": huge})

    def test_the_model_file_check_is_the_same(self):
        with self.assertRaisesRegex(SystemExit, "sampling.top_k=-5"):
            sampling_defaults_from_config({"sampling": {"top_k": -5}})
        self.assertEqual(sampling_defaults_from_config({"sampling": {"top_k": 100}}), {"top_k": 100})

    def test_top_k_zero_in_the_model_file_means_no_cut(self):
        self.assertEqual(sampling_defaults_from_config({"sampling": {"top_k": 0, "temperature": 1.0}}), {"temperature": 1.0})

    def test_startup_items_leave_out_what_changes_nothing(self):
        self.assertEqual(sampling_items({"temperature": 0.8, "top_k": 20, "top_p": 0.9, "min_p": 0.0,
                                         "presence_penalty": 0.0, "repetition_penalty": 1.0}),
                         ["temp=0.8", "top_k=20", "top_p=0.9"])
        self.assertEqual(sampling_items({"top_k": 0, "presence_penalty": 1.5}), ["pres=1.5"])


class ThinkingBudget(unittest.TestCase):
    """reasoning-budget-tokens is the launch default for the request field of the same name; the field itself and
    what a budget does to a reply are covered in test_server's ThinkingBudget (Service level)."""

    def test_left_out_the_request_decides(self):
        self.assertIsNone(parse([])[0].reasoning_budget_tokens)

    def test_a_bad_budget_is_refused(self):
        for bad in ("-1", "-3072", "lots", "1.5", ""):
            with self.subTest(value=bad), self.assertRaises(SystemExit):
                parse(["--reasoning-budget-tokens", bad])

    def test_reasoning_wrap_up_defaults_to_model_and_command_line_wins(self):
        self.assertEqual(parse([])[0].reasoning_wrap_up, "model")
        path = conf({"version": CONFIG_VERSION, "engine": {"reasoning-wrap-up": "bare"}, "models": [
            {"model": "a.basalt"}, {"model": "b.basalt", "reasoning-wrap-up": "model"},
        ]})
        cli = ["--config", path]
        self.assertEqual([a.reasoning_wrap_up for a, *_ in model_settings(build_parser(), cli)], ["bare", "model"])
        self.assertEqual([a.reasoning_wrap_up for a, *_ in model_settings(build_parser(), cli + ["--reasoning-wrap-up", "model"])],
                         ["model", "model"])
        with self.assertRaises(SystemExit):
            parse(["--reasoning-wrap-up", "unknown"])


class SlotContext(unittest.TestCase):
    """Every slot reaches the whole --max-context."""

    def context(self, cli, cfg=None):
        _, _, file_words, cli_words = parse(cli, cfg)
        return flag_value(file_words + cli_words, "--max-context")

    def test_every_slot_reaches_the_whole_context(self):
        self.assertEqual(self.context(["--max-running", "4", "--max-context", "262144"]), "262144")
        self.assertEqual(self.context(["--max-context", "262144"]), "262144")
        self.assertEqual(self.context(["--max-running", "4"], {"engine": {"max-context": 8192}}), "8192")
        self.assertIsNone(self.context(["--max-running", "4"]))                    # the engine's own default

    def test_max_running_takes_up_to_64(self):
        a, *_ = parse(["--max-running", "64", "--max-context", "262144"])
        self.assertEqual(a.max_running, 64)
        for bad in ("0", "65"):
            with self.subTest(value=bad), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse(["--max-running", bad])

    def test_the_slot_line_shows_each_slots_reach(self):
        from serve.config import slots_text
        self.assertEqual(slots_text(8, 262144, True), "slots 8 \u00d7 up to 262144 ctx")

    def test_parallel_is_not_a_setting(self):
        """Not a server option: an engine word, which the engine refuses."""
        (_, _, file_words, _), = model_settings(build_parser(), ["--config", conf({"models": [{"model": "a.basalt", "parallel": 2}]})])
        with self.assertRaisesRegex(ValueError, "--parallel is not an engine flag"):
            check_engine_flags(file_words, {"--max-running", "--max-context"}, "config")

    def test_engine_line_shows_the_context_as_given(self):
        ap = build_parser()
        _, _, file_words, cli_words = parse_settings(ap, ["--max-running", "4", "--max-context", "65536"])
        self.assertIn("ctx=65536", start_items(file_words, cli_words))

    def test_slot_full_context_is_gone(self):
        """No longer a server option: an engine word, which the engine refuses."""
        _, _, file_words, cli_words = parse(["--max-running", "4", "--slot-full-context"])
        self.assertIn("--slot-full-context", cli_words)
        with self.assertRaisesRegex(ValueError, "--slot-full-context is not an engine flag"):
            check_engine_flags(cli_words, {"--max-running", "--max-context"}, "command line")
        (_, _, file_words, _), = model_settings(build_parser(), ["--config", conf({"models": [{"model": "a.basalt", "slot-full-context": True}]})])
        self.assertIn("--slot-full-context", file_words)

    def test_kv_pool_setting(self):
        """On by default (no engine word); full and a count of tokens (300000, 300k, 1M) go through as given and are validated
        here."""
        _, _, file_words, cli_words = parse(["--max-running", "4", "--max-context", "65536"])
        self.assertNotIn("--kv-pool", file_words + cli_words)
        for given in ("full", "300000", "300k", "1M"):
            a, _, _, cli_words = parse(["--kv-pool", given])
            self.assertEqual(a.kv_pool, given)
            self.assertEqual(flag_value(cli_words, "--kv-pool"), given)
        a, _, file_words, cli_words = parse(["--kv-pool", "on"])
        self.assertNotIn("--kv-pool", file_words + cli_words)
        for bad in ("0", "-5", "12x", "fulll", "1.5M", "", "off"):
            err = io.StringIO()
            with self.assertRaises(SystemExit):
                with contextlib.redirect_stderr(err):
                    parse(["--kv-pool", bad])
            self.assertIn(f"argument --kv-pool: expected on, full or a count of tokens (300000, 300k, 1M; k is x1000, M is "
                          f"x1000000), not {bad!r}", err.getvalue())
        for given, word in ((True, "on"), ("full", "full"), (300000, "300000"), ("300k", "300k"), ("1M", "1M")):
            (a, _, file_words, _), = model_settings(build_parser(), ["--config", conf({"models": [{"model": "a.basalt", "max-running": 2, "kv-pool": given}]})])
            self.assertEqual(a.kv_pool, word)
            self.assertEqual(flag_value(file_words, "--kv-pool"), None if word == "on" else word)
        for bad in ("fulll", "off", 0, -3, 1.5, [1], None):
            with self.assertRaises(ValueError):
                model_settings(build_parser(), ["--config", conf({"models": [{"model": "a.basalt", "kv-pool": bad}]})])
        with self.assertRaisesRegex(ValueError, r'^models\[0\]\.kv-pool: true, "full" or a count of tokens \(300000, "300k", '
                                    r'"1M"\), not False$'):
            model_settings(build_parser(), ["--config", conf({"models": [{"model": "a.basalt", "kv-pool": False}]})])
        # --no-kv-pool is no server option: an engine word, which the engine refuses
        _, _, _, cli_words = parse(["--no-kv-pool"])
        self.assertIn("--no-kv-pool", cli_words)
        with self.assertRaisesRegex(ValueError, "--no-kv-pool is not an engine flag"):
            check_engine_flags(cli_words, {"--kv-pool"}, "command line")
        # the command line wins over the file: on beats the entry's full
        (a, _, file_words, cli_words), = model_settings(build_parser(), ["--config", conf({"models": [{"model": "a.basalt", "kv-pool": "full"}]}), "--kv-pool", "on"])
        self.assertEqual(a.kv_pool, "on")
        self.assertNotIn("--kv-pool", file_words + cli_words)
        from serve.config import slots_text
        self.assertEqual(slots_text(4, 65536, "on"), "slots 4 \u00d7 up to 65536 ctx")
        self.assertEqual(slots_text(4, 65536, "300000"), "slots 4 \u00d7 up to 65536 ctx")
        self.assertEqual(slots_text(4, 65536, "full"), "slots 4 \u00d7 65536 ctx")

    def test_answer_room_setting(self):
        """auto by default; auto or a whole number of tokens by the command line or the config; anything else is refused."""
        self.assertEqual(parse([])[0].answer_room, "auto")
        self.assertEqual(parse(["--answer-room", "auto"])[0].answer_room, "auto")
        self.assertEqual(parse(["--answer-room", "1024"])[0].answer_room, 1024)
        self.assertEqual(parse(["--answer-room", "0"])[0].answer_room, 0)
        self.assertEqual(parse([], {"server": {"answer-room": 4096}})[0].answer_room, 4096)
        self.assertEqual(parse([], {"server": {"answer-room": "auto"}})[0].answer_room, "auto")
        self.assertEqual(parse([], {"server": {}, "engine": {"answer-room": 0}})[0].answer_room, 0)
        self.assertEqual(parse([], {"server": {"answer-room": "100"}})[0].answer_room, 100)
        for bad in (False, True, -1, "-1", "off", "1.5", 1.5, None, [1], ""):
            with self.subTest(config=bad), self.assertRaisesRegex(ValueError, "answer-room.*auto"):
                parse([], {"engine": {"answer-room": bad}})
        for bad in ("-1", "x", "1.5", "false"):
            with self.subTest(cli=bad), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse(["--answer-room", bad])
        a, _, _, cli_words = parse(["--no-answer-room"])      # no longer a server flag: it goes to the engine, which refuses it
        self.assertEqual(a.answer_room, "auto")
        self.assertIn("--no-answer-room", cli_words)


if __name__ == "__main__":
    unittest.main()
