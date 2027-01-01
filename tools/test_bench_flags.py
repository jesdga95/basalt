"""Every flag the engine lists in its help reaches the engine through basalt-bench.

    BASALT_BIN=bin/basalt BASALT_BENCH_BIN=bin/basalt-bench python3 -m unittest tools.test_bench_flags
"""
import json
import os
import re
import subprocess
import tempfile
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENGINE = Path(os.environ.get("BASALT_BIN", ROOT / "bin" / "basalt"))
BENCH = Path(os.environ.get("BASALT_BENCH_BIN", ROOT / "bin" / "basalt-bench"))
TABLE = tomllib.loads((ROOT / "data/flags.toml").read_text(encoding="utf-8"))
# bench's own options that share an engine flag's name
BENCH_OWNED = {"--" + key for key in TABLE["bench"] if key in TABLE["engine"]}


def engine_flags() -> list[str]:
    out = subprocess.run([str(ENGINE), "--help"], capture_output=True, text=True).stderr
    return sorted(set(re.findall(r"^\s+(--[a-z0-9][a-z0-9-]*)", out, re.M)))


@unittest.skipUnless(ENGINE.is_file() and BENCH.is_file(), "build bin/basalt and bin/basalt-bench first")
class BenchFlags(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        for n in ("conv", "struct", "prose"):
            (d / f"{n}.ids").write_text("1,2,3\n")
        (d / "prefill.ids").write_text("1,2\n3,4,5\n6\n")
        self.fixtures = d

    def tearDown(self):
        self.tmp.cleanup()

    def command(self, *extra: str) -> list[str]:
        r = subprocess.run([str(BENCH), "--engine", str(ENGINE), "--model", "m.basalt", "--fixtures", str(self.fixtures),
                            "--print-command", *extra], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        return r.stdout.split()

    def test_the_flag_list_is_found(self):
        # Every flag the help lists is one the engine's table declares (data/flags.toml: the parser reads its rows);
        # an empty or cut-short list would make the per-flag test vacuous.
        flags = engine_flags()
        parsed = {"--" + key for key in TABLE["engine"]}
        self.assertTrue(parsed)
        self.assertEqual(sorted(set(flags) - parsed), [])
        for known in ("--spec", "--kv", "--max-context", "--gpu", "--gpu-mode", "--gpu-share"):
            self.assertIn(known, flags)

    def test_the_benchs_own_options_are_the_tables(self):
        # the words bench_options.cpp compares an argument with are the [bench] entries, and each has its line of help
        source = (ROOT / "src/program/bench_options.cpp").read_text(encoding="utf-8")
        words = set(re.findall(r'\ba == "(-[^"]+)"', source.split("bool parse_args(")[1])) - {"--"}
        table = {key if key.startswith("-") else "--" + key for key in TABLE["bench"]} | {"-h"}
        self.assertEqual(sorted(words ^ table), [])
        self.assertEqual(BENCH_OWNED, {"--help", "--model", "--spec", "--seed", "--gpu", "--gpu-mode", "--gpu-share"})
        help_text = subprocess.run([str(BENCH), "--help"], capture_output=True, text=True).stdout
        for key, entry in TABLE["bench"].items():
            if "help" in entry:
                self.assertRegex(help_text, rf"(?m)^  {re.escape(key if key.startswith('-') else '--' + key)}\b", key)

    def test_every_engine_flag_reaches_the_engine(self):
        for flag in engine_flags():
            if flag in BENCH_OWNED:
                continue
            with self.subTest(flag=flag):
                cmd = self.command(flag, "1")
                self.assertIn(flag, cmd)

    def test_a_flag_replaces_the_built_in(self):
        cmd = self.command("--max-context", "999999", "--kv", "int8")
        self.assertEqual(cmd[cmd.index("--max-context") + 1], "999999")
        self.assertEqual(cmd[cmd.index("--kv") + 1], "int8")
        self.assertEqual(cmd.count("--max-context"), 1)

    def test_config_supplies_the_model_and_engine_defaults(self):
        path = self.fixtures / "bench settings.json"
        path.write_text('// single model\n' + json.dumps({
            "server": {"port": 9080}, "engine": {"gpu": [0], "max_context": 65536, "spec": 6},
            "models": [{"model": "my pack.basalt", "kv": "int8", "alias": "demo", "temperature": 0.2}]}))
        r = subprocess.run([str(BENCH), "--engine", str(ENGINE), "--fixtures", str(self.fixtures),
                            "--print-command", "--config", str(path)], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("--model " + str(self.fixtures / "my pack.basalt"), r.stdout)
        for pair in ("--max-context 65536", "--gpu 0", "--spec 6", "--kv int8"):
            self.assertIn(pair, r.stdout)
        for flag in ("--config", "--port", "--alias", "--temperature"):
            self.assertNotIn(flag, r.stdout)

    def test_command_line_overrides_config_regardless_of_order(self):
        path = self.fixtures / "config.json"
        path.write_text(json.dumps({"models": [{"model": "other.basalt", "gpu": "invalid", "kv": "int8",
                                                "spec": 6, "max-context": 65536, "prompt-cache": 3}]}))
        r = subprocess.run([str(BENCH), "--engine", str(ENGINE), "--fixtures", str(self.fixtures), "--print-command",
                            "--spec", "0", "--gpu", "0", "--config=" + str(path), "--kv", "fp16",
                            "--set", "--prompt-cache 0", "--", "--max-context", "32768"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        cmd = r.stdout.split()
        for flag, value in (("--spec", "0"), ("--gpu", "0"), ("--kv", "fp16"),
                            ("--prompt-cache", "0"), ("--max-context", "32768")):
            self.assertEqual(cmd.count(flag), 1)
            self.assertEqual(cmd[cmd.index(flag) + 1], value)

    def test_config_errors_stop_before_a_command_is_printed(self):
        path = self.fixtures / "config.json"
        for content, error in (("{", "not valid JSON"), ('{"models":[]}', "at least one"),
                               ('{"models":[{"model":"a"},{"model":"b"}]}', "exactly one model"),
                               ('{"models":[{"model":"a","typo":1}]}', "not an engine flag")):
            with self.subTest(content=content):
                path.write_text(content)
                r = subprocess.run([str(BENCH), "--engine", str(ENGINE), "--config", str(path), "--print-command"],
                                   capture_output=True, text=True)
                self.assertEqual(r.returncode, 2)
                self.assertIn(error, r.stderr)
                self.assertFalse(r.stdout)

    def test_config_owns_the_model(self):
        for args in (["--model", "other"], ["--set", "--model other"], ["--", "--model", "other"]):
            with self.subTest(args=args):
                r = subprocess.run([str(BENCH), "--engine", str(ENGINE), "--config", "x", "--print-command", *args],
                                   capture_output=True, text=True)
                self.assertEqual(r.returncode, 2)
                self.assertIn("--model", r.stderr)

    def test_a_flag_the_engine_keeps_every_value_of_is_passed_each_time(self):
        cmd = self.command("--exp", "a=1", "--exp", "b=2", "--kv", "int8", "--kv", "f16")
        self.assertEqual([cmd[i + 1] for i, w in enumerate(cmd) if w == "--exp"], ["a=1", "b=2"])
        self.assertEqual(cmd.count("--kv"), 1)
        self.assertEqual(cmd[cmd.index("--kv") + 1], "f16")

    def test_a_switch_does_not_take_the_next_option(self):
        cmd = self.command("--peer-exclusive", "-p", "16384", "-t", "prose", "--vram-reserve-mib", "-1")
        self.assertIn("--peer-exclusive", cmd)
        self.assertNotIn("-p", cmd)
        self.assertEqual(cmd[cmd.index("--vram-reserve-mib") + 1], "-1")

    def test_seed_is_the_benchs_and_is_not_passed_to_the_engine(self):
        for seed in ("1", str(2**64 - 1)):
            self.assertNotIn("--seed", self.command("--seed", seed))
        for bad in ("0", "-3", "x", "7x", str(2**64)):
            r = subprocess.run([str(BENCH), "--engine", str(ENGINE), "--model", "m.basalt", "--fixtures", str(self.fixtures),
                                "--print-command", "--seed", bad], capture_output=True, text=True)
            self.assertEqual(r.returncode, 2)
            self.assertIn("--seed", r.stderr)

    def test_concurrent_decode_without_prefix_needs_only_the_decode_fixture(self):
        (self.fixtures / "prefill.ids").unlink()
        args = self.command("-t", "conv", "--concurrency", "2")
        self.assertEqual(args[args.index("--max-running") + 1], "2")

    def test_concurrency_validation_and_serial_compatibility(self):
        for args in (["--concurrency"], ["--concurrency", "0"], ["--concurrency", "-1"],
                     ["--concurrency", "x"], ["--concurrency", "2x"],
                     ["--concurrency", "999999999999999999999999999999"]):
            with self.subTest(args=args):
                r = subprocess.run([str(BENCH), "--model", "m.basalt", *args], capture_output=True, text=True)
                self.assertEqual(r.returncode, 2)
                self.assertIn("--concurrency", r.stderr)
        serial = ("-t", "conv,prose", "-p", "16384", "-r", "2")
        self.assertEqual(self.command(*serial), self.command(*serial, "--concurrency", "1"))
        self.assertNotIn("--concurrency", self.command("--concurrency", "2"))

        base = [str(BENCH), "--model", "m.basalt", "--fixtures", str(self.fixtures), "--print-command",
                "--community", "--submitter", "test"]
        default = subprocess.run(base, capture_output=True, text=True)
        explicit = subprocess.run([*base, "--concurrency", "1"], capture_output=True, text=True)
        self.assertEqual(default.returncode, 0, default.stderr)
        self.assertEqual(explicit.returncode, 0, explicit.stderr)
        self.assertEqual(default.stdout, explicit.stdout)
        rejected = subprocess.run([*base, "--concurrency", "2"], capture_output=True, text=True)
        self.assertEqual(rejected.returncode, 2)
        self.assertIn("incomparable", rejected.stderr)

    def test_built_ins_are_minimal(self):
        cmd = self.command()
        self.assertNotIn("--spec", cmd)
        self.assertNotIn("--kv", cmd)
        self.assertNotIn("--resident-experts", cmd)
        self.assertNotIn("--grammar", cmd)

    def test_empty_workload_selectors_are_rejected(self):
        for flag, valid in (("-p", "16k"), ("-t", "prose")):
            for args in ((flag, ","), (flag, valid, flag, "")):
                with self.subTest(args=args):
                    r = subprocess.run([str(BENCH), "--engine", str(ENGINE), "--fixtures", str(self.fixtures),
                                        "--print-command", *args, "--", "test"], capture_output=True, text=True)
                    self.assertEqual(r.returncode, 2)
                    self.assertIn(f"{flag} needs at least one", r.stderr)

    def test_grammar_fixture_enables_grammar_and_stays_opt_in(self):
        self.assertNotIn("--grammar", self.command("-t", "conv,struct,prose"))
        cmd = self.command("-t", "grammar")
        self.assertEqual(cmd[cmd.index("--grammar") + 1], "on")
        cmd_off = self.command("-t", "grammar", "--grammar", "off")
        self.assertEqual(cmd_off.count("--grammar"), 1)
        self.assertEqual(cmd_off[cmd_off.index("--grammar") + 1], "off")
        r = subprocess.run([str(BENCH), "--model", "m.basalt", "--community", "-t", "grammar"],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 2)
        self.assertIn("incomparable", r.stderr)

    def test_spec_zero_is_passed_when_given(self):
        cmd = self.command("--spec", "0")
        self.assertEqual(cmd[cmd.index("--spec") + 1], "0")

    def test_community_keeps_the_engine_defaults(self):
        cmd = self.command_community()
        self.assertNotIn("--spec", cmd)

    def command_community(self) -> list[str]:
        r = subprocess.run([str(BENCH), "--model", "m.basalt", "--fixtures", str(self.fixtures), "--print-command",
                            "--community", "--submitter", "test"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        return r.stdout.split()

    def test_community_refuses_anything_that_changes_the_workload(self):
        for extra in (["--spec", "0"], ["--kv", "int8"], ["-t", "conv"], ["-p", "16384"], ["-r", "2"],
                      ["--quality", "ref.safetensors"], ["--kld"], ["--smoke"], ["--quality-top", "64"],
                      ["--quality-role", "all"], ["--quality-max-context", "4096"], ["--quality-boot", "100"],
                      ["--kld-base", "base.kld"], ["--kld-t", "5"], ["--seed", "7"],
                      ["--set", "--kv int8"], ["-o", "json"], ["--engine", "x"], ["--config", "x"], ["--", "--spec", "3"]):
            with self.subTest(extra=extra):
                r = subprocess.run([str(BENCH), "--model", "m.basalt", "--community", *extra],
                                   capture_output=True, text=True)
                self.assertEqual(r.returncode, 2)
                self.assertIn("incomparable", r.stderr)

    def test_community_refuses_a_submitter_the_table_checker_rejects(self):
        for name in ("two words", "x" * 41, "tab\tname"):
            with self.subTest(name=name):
                r = subprocess.run([str(BENCH), "--model", "m.basalt", "--community", "--submitter", name],
                                   capture_output=True, text=True)
                self.assertEqual(r.returncode, 2)
                self.assertIn("--submitter", r.stderr)

    def test_community_takes_the_users_cards_and_mode(self):
        base = [str(BENCH), "--model", "m.basalt", "--fixtures", str(self.fixtures), "--print-command", "--community", "--submitter", "test"]
        r = subprocess.run([*base, "--gpu", "0"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        cmd = r.stdout.split()
        self.assertEqual(cmd[cmd.index("--gpu") + 1], "0")
        self.assertNotIn("--gpu-mode", cmd)
        # the engine's plan is asked for the cards as the run has them: a mode with one card is refused the engine's way
        r = subprocess.run([*base, "--gpu", "0", "--gpu-mode", "peer"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 2)
        self.assertIn('gpu-mode peer: gpu names one card (gpu "0"); a mode needs two or more', r.stderr)
        r = subprocess.run([*base, "--gpu", "auto"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 2)
        self.assertIn('gpu "auto": expected a card number like 0, a list like 0,1 (the first is the main card), or all; see docs/configuration/gpus.md', r.stderr)

    def test_a_card_list_needs_a_mode(self):
        r = subprocess.run([str(BENCH), "--model", "m.basalt", "--print-command", "--gpu", "0,1"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 2)
        self.assertIn("gpu 0,1 names 2 cards: set gpu-mode to peer, split or tensor; see docs/configuration/gpus.md" if "names 2" in r.stderr else "gpu 1: ", r.stderr)

    def test_help_lists_the_engine_flags(self):
        r = subprocess.run([str(BENCH), "--help", "--engine", str(ENGINE)], capture_output=True, text=True)
        self.assertIn("Engine flags (passed to basalt):", r.stdout)
        self.assertIn("--max-context", r.stdout)
        self.assertIn("--quality FILE", r.stdout)
        self.assertIn("--smoke", r.stdout)
        self.assertIn("--quality-top", r.stdout)
        self.assertIn("--quality-role", r.stdout)
        self.assertIn("--quality-max-context", r.stdout)
        self.assertIn("--quality-boot", r.stdout)
        self.assertIn("--kld [N]", r.stdout)
        self.assertIn("--kld-base FILE", r.stdout)
        self.assertIn("--kld-t T", r.stdout)
        self.assertNotIn("--quality-t ", r.stdout)

    def test_scaled_prefill_depth_must_fit_the_prompt(self):
        (self.fixtures / "prefill.ids").write_text("1\n" + "2," * 16384 + "2\n3\n")

        def run(depth: str, *args: str):
            return subprocess.run([str(BENCH), "--engine", str(ENGINE), "--fixtures", str(self.fixtures),
                                   "--print-command", "-p", depth, *args, "--", "test"], capture_output=True, text=True)

        valid = run("16k")
        self.assertEqual(valid.returncode, 0, valid.stderr)
        self.assertIn("--max-context 16435", valid.stdout)   # 16385 body tokens, two ends, 32 decode and 16 spare
        for args in ([], ["--max-context", "8192"]):
            with self.subTest(args=args):
                r = run(str(2**63 - 1), *args)
                self.assertEqual(r.returncode, 2)
                self.assertIn("-p: bad depth", r.stderr)
                self.assertFalse(r.stdout)

    def test_integer_options_reject_trailing_text_and_overflow(self):
        # no --model: the arguments are parsed and printed without choosing a GPU, so this runs on a box with none
        def run(*extra: str):
            return subprocess.run([str(BENCH), "--engine", str(ENGINE), "--fixtures", str(self.fixtures),
                                   "--print-command", "--kld-base", "base.kld", *extra, "--", "test"],
                                  capture_output=True, text=True)

        r = run("-r", "2", "--quality", "ref.safetensors", "--quality-boot", "0")
        self.assertEqual(r.returncode, 0, r.stderr)
        for flag, value in (("-r", "2x"), ("-r", str(2**31)), ("--quality-top", "12x"),
                            ("--quality-max-context", "16k"), ("--quality-boot", "abc"),
                            ("--kld-t", "3x"), ("--kld", str(2**32 + 1))):
            with self.subTest(flag=flag, value=value):
                r = run(flag, value)
                self.assertEqual(r.returncode, 2)
                self.assertIn(f"{flag} needs an integer", r.stderr)

    def test_quality_and_kld_flag_validation(self):
        # --quality requires a reference file path and defaults --max-context to 5120
        cmd = self.command("--quality", "ref.safetensors")
        self.assertEqual(cmd[cmd.index("--max-context") + 1], "5120")
        self.assertEqual(cmd[cmd.index("--prompt-cache") + 1], "0")
        cmd = self.command("--quality", "ref.safetensors", "--", "--prompt-cache", "2")
        self.assertEqual(cmd[cmd.index("--prompt-cache") + 1], "2")
        cmd = self.command("--quality", "ref.safetensors", "--quality-max-context", "8192")
        self.assertEqual(cmd[cmd.index("--max-context") + 1], "8192")
        cmd = self.command("--quality", "ref.safetensors", "--", "--max-context", "16384")
        self.assertEqual(cmd[cmd.index("--max-context") + 1], "16384")
        for bad in (["--quality"], ["--quality", "ref.safetensors", "--quality-role", "bogus"],
                    ["--quality", "ref.safetensors", "--quality-top", "0"],
                    ["--quality", "ref.safetensors", "--quality-top", "257"],
                    ["--quality", "ref.safetensors", "--quality-boot", "-1"],
                    ["--kld", "--kld-t", "0"]):
            with self.subTest(bad=bad):
                r = subprocess.run([str(BENCH), "--engine", str(ENGINE), "--model", "m.basalt", *bad],
                                   capture_output=True, text=True)
                self.assertEqual(r.returncode, 2)
        # --kld without --kld-base is refused
        r = subprocess.run([str(BENCH), "--engine", str(ENGINE), "--model", "m.basalt", "--kld"],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 2)
        self.assertIn("--kld-base", r.stderr)


if __name__ == "__main__":
    unittest.main()
