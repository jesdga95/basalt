"""The --config file: parsing, precedence, server options and engine flags, switches, API key sources."""
from __future__ import annotations

import argparse
import contextlib
import io
import itertools
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.config import (  # noqa: E402
    CONFIG_VERSION,
    ENTRY_OPTIONS,
    MODEL_OPTIONS,
    SAMPLING_KEYS,
    bench_args,
    budget_count,
    build_parser,
    cost_rate,
    check_engine_flags,
    engine_flags_of,
    load_config_file,
    model_settings,
    running_count,
    parse_settings,
    sampling_defaults_from_config,
    sampling_items,
    start_items,
    model_line,
    server_options,
    split_engine_extras,
    vision_setting,
    video_tokens,
)
from serve import flag_table  # noqa: E402
from serve.engine.flags import flag_value  # noqa: E402
from serve.security import exposed_without_key  # noqa: E402
from serve.tests.support import free_port  # noqa: E402
from tools.flags.table import built_in_models  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
TMP = tempfile.TemporaryDirectory()
posix_only = unittest.skipUnless(os.name == "posix", "POSIX paths and symlinks")


def write(text: str, name: str | None = None) -> str:
    f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, dir=TMP.name) if name is None else \
        open(Path(TMP.name) / name, "w")
    f.write(text)
    f.close()
    return f.name


def conf(obj) -> str:
    return write(json.dumps(obj))


def shell_words(command: str) -> list[str]:
    """The words after `python3` as the system's own shell passes them on; on Windows cmd and PowerShell must agree."""
    program, rest = command.split(" ", 1)
    assert program == "python3", command
    echo = f'"{sys.executable}" -c "import json,sys; print(json.dumps(sys.argv[1:]))" {rest}'
    runs = [subprocess.run(echo, shell=True, capture_output=True, text=True, timeout=60)]
    if os.name == "nt":
        runs.append(subprocess.run(["powershell", "-NoProfile", "-Command", f"& {echo}"], capture_output=True, text=True,
                                   timeout=60))
    for run in runs:
        assert run.returncode == 0 and run.stdout == runs[0].stdout, (command, runs)
    return json.loads(runs[0].stdout)


def v2(cfg: dict) -> dict:
    """`cfg`'s settings as one model entry and the blocks they belong in: {"server": ..., "engine": ...} by kind."""
    server, entry, shared = {}, {"model": "m.basalt"}, dict(cfg.get("engine", {}))
    for key, value in cfg.get("server", {}).items():
        name = key.replace("_", "-").removeprefix("--")
        if name in ENTRY_OPTIONS or name in MODEL_OPTIONS:
            entry[key] = value
        else:
            server[key] = value
    return {"version": CONFIG_VERSION, "models": [entry], "server": server, "engine": shared}


def parse(cli: list[str], cfg=None):
    if cfg is None:
        return parse_settings(build_parser(), cli)
    return model_settings(build_parser(), ["--config", conf(v2(cfg))] + cli)[0]


def engine_parser_flags() -> dict:
    """{flag: takes a value} for every flag the engine's table (data/flags.toml) declares."""
    return {flag_table.spelling(key): flag_table.takes_value(entry) for key, entry in flag_table.load()["engine"].items()}


def engine_flags_for_models(models: set[str]) -> set[str]:
    """The long flags `basalt --list-flags` emits when built with `models`."""
    out = set()
    for key, entry in flag_table.load()["engine"].items():
        facts = flag_table.facts(entry)
        if facts.get("command"):
            accepts = True
        elif "models" in facts:
            accepts = bool(models & set(facts["models"]))
        else:
            accepts = bool(models - set(facts.get("except", [])))
        if accepts:
            out.add(flag_table.spelling(key))
    return out


def built_flag_mismatch(listed: set[str]) -> tuple[set[str], set[str]] | None:
    """None when `listed` matches a non-empty subset of built-in models; else (missing, extra) for the closest subset."""
    models = built_in_models(ROOT)
    best: tuple[int, set[str], set[str]] | None = None
    for size in range(1, len(models) + 1):
        for subset in itertools.combinations(models, size):
            expected = engine_flags_for_models(set(subset))
            if listed == expected:
                return None
            missing, extra = expected - listed, listed - expected
            score = len(missing) + len(extra)
            if best is None or score < best[0]:
                best = (score, missing, extra)
    declared = set(engine_parser_flags())
    return (best[1], best[2]) if best else (declared - listed, listed - declared)


class ConfigFile(unittest.TestCase):
    def test_vision_cache_budget(self):
        self.assertEqual(parse([])[0].vision_cache_mib, 1024)
        self.assertEqual(parse(["--vision-cache-mib", "0"])[0].vision_cache_mib, 0)
        with self.assertRaises(SystemExit):
            parse(["--vision-cache-mib", "-1"])
        settings = {"models": [{"model": "m.basalt", "vision-cache-mib": 4096}]}
        self.assertEqual(model_settings(build_parser(), ["--config", conf(settings)])[0][0].vision_cache_mib, 4096)

    def test_bench_takes_only_engine_settings_and_gpu_selection(self):
        path = conf({"server": {"port": 9000, "open": True},
                     "engine": {"gpu": [0, 1], "gpu-mode": "split", "gpu-share": [3, 1], "kv": "int8",
                                "resident-experts": True, "peer-reserve-mib": [300, 900]},
                     "models": [{"model": "my pack.basalt", "alias": "demo", "seed": 7, "vision": "cpu",
                                 "max-running": 2, "kv-pool": "full", "resident-experts": False, "kv": "fp16"}]})
        flags = {"--peer-reserve-mib", "--kv", "--max-running", "--kv-pool"}
        with mock.patch("serve.config.engine_flags_of", return_value=flags):
            self.assertEqual(bench_args(path, "basalt"),
                             ["--model", str(Path(path).parent / "my pack.basalt"), "--gpu", "0,1", "--gpu-mode",
                              "split", "--gpu-share", "3,1", "--peer-reserve-mib", "300,900",
                              "--kv", "fp16", "--max-running", "2", "--kv-pool", "full"])

    def test_bench_requires_a_working_flag_check(self):
        path = conf({"models": [{"model": "m.basalt", "typo": 42}]})
        with mock.patch("serve.config.engine_flags_of", return_value=None):
            with self.assertRaisesRegex(ValueError, "--list-flags"):
                bench_args(path, "basalt")
        with mock.patch("serve.config.engine_flags_of", return_value={"--spec"}):
            with self.assertRaisesRegex(ValueError, "--typo is not an engine flag"):
                bench_args(path, "basalt")

    def test_line_comments_in_the_config(self):
        alias = 'https://example.test/a"//b\\'
        entry = json.dumps({"model": "m.basalt", "alias": alias})
        path = write('// whole line\n{"models": [\n  ' + entry + ' // "unfinished\n]} // end')
        (a, _, _, _), = model_settings(build_parser(), ["--config", path])
        self.assertEqual(a.alias, alias)

    def test_utf8_bom_in_the_config(self):
        cases = (
            ("bom-plain.json", b'\xef\xbb\xbf{"version": 2, "models": [{"model": "m.basalt", "alias": "a"}]}', "a"),
            ("bom-comment.json", b'\xef\xbb\xbf// header\n{"version": 2, "models": [{"model": "m.basalt", "alias": "b"}]}', "b"),
        )
        for name, raw, expected in cases:
            with self.subTest(name=name):
                path = Path(TMP.name) / name
                path.write_bytes(raw)
                (a, _, _, _), = model_settings(build_parser(), ["--config", str(path)])
                self.assertEqual(a.alias, expected)
        bad = '{"models": [// models\n@]}'
        plain_path = Path(TMP.name) / "plain-bad.json"
        bom_path = Path(TMP.name) / "bom-bad.json"
        plain_path.write_bytes(bad.encode("utf-8"))
        bom_path.write_bytes(b"\xef\xbb\xbf" + bad.encode("utf-8"))
        with self.assertRaises(ValueError) as plain_err:
            load_config_file(str(plain_path), build_parser())
        with self.assertRaises(ValueError) as bom_err:
            load_config_file(str(bom_path), build_parser())
        self.assertEqual(str(bom_err.exception), str(plain_err.exception))

    def test_error_positions_after_comments(self):
        prefix, comment = '{"models": [', '// models'
        for invalid in ('@]}', '{"model":"unterminated // value', '{"model":"m"},]}', '/* model */]}'):
            with self.subTest(invalid=invalid):
                with self.assertRaises(json.JSONDecodeError) as expected:
                    json.loads(prefix + " " * len(comment) + "\n" + invalid)
                with self.assertRaises(ValueError) as actual:
                    load_config_file(write(prefix + comment + "\n" + invalid), build_parser())
                self.assertEqual(str(actual.exception), f"not valid JSON: {expected.exception}")

    def test_blocks(self):
        cfg = load_config_file(conf({"version": 2, "server": {"port": 9000, "lazy": False, "allowed-host": ["a", "b"]},
                                     "engine": {"--kv": "int8", "resident-experts": True, "vision": 2},
                                     "models": [{"model": "m.basalt", "max-context": 32768, "--gpu": "0,1"}]}), build_parser())
        self.assertEqual(cfg.server_argv, ["--port", "9000", "--allowed-host", "a", "--allowed-host", "b"])
        entry = cfg.models[0]
        self.assertEqual(entry.argv[:2], ["--vision", "2"])
        self.assertEqual(entry.argv[-2:], ["--gpu", "0,1"])
        self.assertEqual(entry.shared_words, ["--kv", "int8", "--resident-experts"])
        self.assertEqual(entry.own_words, ["--max-context", "32768"])

    def test_paths_are_relative_to_the_file(self):
        p = conf({"server": {"tokenizer": "tok"}, "models": [{"model": "m/x.basalt"}]})
        cfg = load_config_file(p, build_parser())
        here = Path(os.path.abspath(p)).parent
        self.assertEqual(cfg.server_argv, ["--tokenizer", str(here / "tok")])
        self.assertEqual(cfg.models[0].argv, ["--model", str(here / "m" / "x.basalt")])
        self.assertEqual(cfg.models[0].path, str(here / "m" / "x.basalt"))

    @posix_only
    def test_paths_are_relative_to_the_name_not_a_symlink_target(self):
        # a config reached through a symlink (a Hugging Face cache snapshot, say): its relative paths resolve beside
        # the name, where its files are, not beside the symlink's target
        real, named = Path(TMP.name) / "real-link", Path(TMP.name) / "named-link"
        real.mkdir(exist_ok=True)
        named.mkdir(exist_ok=True)
        (real / "config.json").write_text(json.dumps({"version": 2, "models": [{"model": "m.basalt"}]}))
        (named / "config.json").symlink_to(real / "config.json")
        cfg = load_config_file(str(named / "config.json"), build_parser())
        self.assertEqual(cfg.models[0].path, str(named / "m.basalt"))

    def test_the_exact_shape(self):
        p = conf({"engine": {"conversation-cache-disk-mib": 32768, "idle-sleep": 300, "pool-workers": 8, "vram-reserve-mib": 500},
                  "models": [{"alias": "Qwen 3.8 FN", "gpu": "all", "gpu-mode": "peer", "kv": "int8", "max-context": 262144,
                              "model": "a.basalt", "max-running": 4, "vision": "dynamic"},
                             {"alias": "DeepSeek V4.1 Flash", "gpu": [0, 1], "gpu-mode": "peer", "gpu-share": [3, 1], "max-context": 1048576,
                              "model": "b.basalt", "vision": "dynamic"}],
                  "server": {"host": "0.0.0.0", "port": 8080}})
        (qwen, _, qfile, _), (ds, _, dfile, _) = model_settings(build_parser(), ["--config", p])
        self.assertEqual((qwen.alias, qwen.max_running, qwen.gpu, qwen.gpu_mode, qwen.gpu_share, qwen.vision, qwen.idle_sleep, qwen.host, qwen.port),
                         ("Qwen 3.8 FN", 4, "all", "peer", None, "dynamic", 300, "0.0.0.0", 8080))
        self.assertEqual((ds.alias, ds.max_running, ds.gpu, ds.gpu_mode, ds.gpu_share, ds.vision, ds.idle_sleep, ds.host, ds.port),
                         ("DeepSeek V4.1 Flash", None, "0,1", "peer", "3,1", "dynamic", 300, "0.0.0.0", 8080))
        for words in (qfile, dfile):
            self.assertEqual(flag_value(words, "--pool-workers"), "8")
            self.assertEqual(flag_value(words, "--vram-reserve-mib"), "500")
            self.assertEqual(flag_value(words, "--conversation-cache-disk-mib"), "32768")
        self.assertEqual(flag_value(qfile, "--kv"), "int8")
        self.assertIsNone(flag_value(dfile, "--kv"))
        self.assertEqual(flag_value(qfile, "--max-running"), "4")
        self.assertEqual(flag_value(qfile, "--max-context"), "262144")     # every slot reaches the whole context
        self.assertEqual(flag_value(dfile, "--max-context"), "1048576")

    def test_disk_write_queue_is_independent_of_disk_budget(self):
        p = conf({"engine": {"conversation-cache-disk-mib": 32768, "conversation-cache-disk-queue-mib": 16384},
                  "models": [{"model": "a.basalt"}, {"model": "b.basalt", "conversation-cache-disk-queue-mib": 0}]})
        (_, _, inherited, _), (_, _, overridden, _) = model_settings(build_parser(), ["--config", p])
        for words in (inherited, overridden):
            self.assertEqual(flag_value(words, "--conversation-cache-disk-mib"), "32768")
        self.assertEqual(flag_value(inherited, "--conversation-cache-disk-queue-mib"), "16384")
        self.assertEqual(flag_value(overridden, "--conversation-cache-disk-queue-mib"), "0")

    def test_pool_max_running_per_card(self):
        # "16,8": one slot count per pool card; the rest of the server sees the largest, the replicas each their own
        p = conf({"models": [{"model": "a.basalt", "gpu": "1,0", "gpu-mode": "pool", "max-running": "16,8"}]})
        ((a, _, words, _),) = model_settings(build_parser(), ["--config", p])
        self.assertEqual((a.max_running, a.max_running_cards), (16, [16, 8]))
        self.assertEqual(flag_value(words, "--max-running"), "16")
        # one number is unchanged: an int, no per-card list
        p = conf({"models": [{"model": "a.basalt", "max-running": 4}]})
        ((a, _, _, _),) = model_settings(build_parser(), ["--config", p])
        self.assertEqual((a.max_running, a.max_running_cards), (4, None))

    def test_pool_weights_per_card(self):
        # "9,4": one routing weight per pool card, kept aside; engine slots stay max-running's
        p = conf({"models": [{"model": "a.basalt", "gpu": "1,0", "gpu-mode": "pool", "pool-weights": "9,4"}]})
        ((a, _, _, _),) = model_settings(build_parser(), ["--config", p])
        self.assertEqual(a.pool_weights_cards, [9, 4])
        # a bare number is one count, not one per card: kept as a list so the shape rules reject it by name
        p = conf({"models": [{"model": "a.basalt", "pool-weights": 6}]})
        ((a, _, _, _),) = model_settings(build_parser(), ["--config", p])
        self.assertEqual(a.pool_weights_cards, [6])
        # absent: no weights, the router fills by slots
        p = conf({"models": [{"model": "a.basalt", "gpu": "1,0", "gpu-mode": "pool"}]})
        ((a, _, _, _),) = model_settings(build_parser(), ["--config", p])
        self.assertIsNone(a.pool_weights_cards)

    def test_pool_weights_out_of_range(self):
        # the running-count bounds apply: 0, negative, fractional and over-64 weights are refused at parse
        for bad in ("0,4", "-1,4", "1.5,2", "65,4"):
            p = conf({"models": [{"model": "a.basalt", "gpu": "1,0", "gpu-mode": "pool", "pool-weights": bad}]})
            with self.assertRaises(SystemExit):
                model_settings(build_parser(), ["--config", p])

    def test_pool_replicas_take_their_own_max_running(self):
        from serve.server import replica_configs
        plans = [{"devices": "1", "cards": [{"smi": 1, "visible": 1}]}, {"devices": "0", "cards": [{"smi": 0, "visible": 0}]}]
        cfg = {"args": ["--kv", "int8", "--max-running", "16"], "log": "engine.log", "items": [],
               "pool_plans": plans, "max_running_cards": [16, 8]}
        first, second = replica_configs(cfg)
        self.assertEqual(flag_value(first["args"], "--max-running"), "16")
        self.assertEqual(flag_value(second["args"], "--max-running"), "8")
        self.assertEqual(cfg["args"], ["--kv", "int8", "--max-running", "16"])   # the shared words are left as they were

    def test_model_entry_boolean_false_overrides_engine_true(self):
        p = conf({
            "version": 2,
            "engine": {
                "fit-max-tokens": True,
                "grammar": True,
                "resident-experts": True,
                "route-tail-skip": 7,
            },
            "models": [
                {"model": "a.basalt", "max-running": 2, "max-context": 8192},
                {"model": "b.basalt", "max-running": 2, "max-context": 8192,
                 "fit-max-tokens": False, "grammar": False,
                 "resident-experts": False, "route-tail-skip": False},
            ],
        })
        (a, _, afile, _), (b, _, bfile, _) = model_settings(build_parser(), ["--config", p])
        self.assertTrue((a.fit_max_tokens, a.grammar) == (True, True))
        self.assertEqual(flag_value(afile, "--max-context"), "8192")
        self.assertIn("--resident-experts", afile)
        self.assertEqual(flag_value(afile, "--route-tail-skip"), "7")
        self.assertEqual((b.fit_max_tokens, b.grammar), (False, False))
        self.assertEqual(flag_value(bfile, "--max-context"), "8192")
        self.assertNotIn("--resident-experts", bfile)
        self.assertNotIn("--route-tail-skip", bfile)

    def test_the_ram_reserve(self):
        p = conf({"engine": {"ram-reserve-mib": 4096}, "models": [{"model": "a.basalt"}, {"model": "b.basalt"}]})
        for _, _, words, _ in model_settings(build_parser(), ["--config", p]):
            self.assertEqual(flag_value(words, "--ram-reserve-mib"), "4096")

    def test_version(self):
        ap = build_parser()
        entry = [{"model": "m.basalt"}]
        load_config_file(conf({"models": entry}), ap)                   # no key: this format
        load_config_file(conf({"version": 2, "models": entry}), ap)
        for old in ({"server": {"model": "m.basalt"}, "engine": {"kv": "int8"}}, {"v": 1, "models": entry},
                    {"version": 1, "models": entry}, {}):
            with self.assertRaisesRegex(ValueError, "Basalt requires v2 config, please upgrade", msg=str(old)):
                load_config_file(conf(old), ap)
        p = conf({"server": {"model": "m.basalt"}})
        with self.assertRaises(ValueError) as cm:
            load_config_file(p, ap)
        script, old, flag, new = shell_words(str(cm.exception).split("upgrade: ", 1)[1])       # a command that runs as printed
        self.assertEqual((old, flag), (str(Path(os.path.abspath(p))), "-o"))
        self.assertTrue(Path(script).is_file())
        self.assertTrue(new.endswith(".v2.json"))
        with self.assertRaisesRegex(ValueError, "this is a v3 config; this Basalt reads v2"):
            load_config_file(conf({"version": 3, "models": entry}), ap)
        for bad in ("2", True, 2.5):
            with self.assertRaisesRegex(ValueError, "whole number"):
                load_config_file(conf({"version": bad, "models": entry}), ap)

    def upgrade_command(self, root: Path, config: Path, text: str | None = None) -> str:
        with mock.patch("serve.config.ROOT", root), self.assertRaises(ValueError) as cm:
            load_config_file(str(config), build_parser(), text=text)
        return str(cm.exception).split("upgrade: ", 1)[1]

    def test_upgrade_command_quotes_the_paths_that_need_it(self):
        for root_name, configs_name in (("my basalt", "my configs"), ("R&D-basalt", "R&D-configs")):
            with self.subTest(root=root_name), tempfile.TemporaryDirectory() as tmp:
                root, configs = Path(tmp) / root_name, Path(tmp) / configs_name
                script = root / "tools/migrations/config_v1_to_v2.py"
                script.parent.mkdir(parents=True)
                script.touch()
                configs.mkdir()
                old = configs / "basalt_config.json"
                old.write_text("{}")
                self.assertEqual(shell_words(self.upgrade_command(root, old)),
                                 [str(script), str(old), "-o", str(configs / "basalt_config.v2.json")])

    def test_upgrade_command_quotes_each_shell_character(self):
        q = '"' if os.name == "nt" else "'"
        for char in "|<>*?#~\u2018\u2019\u201a\u201b":
            with self.subTest(char=char):
                root = Path(os.path.abspath(f"/srv/a{char}b"))      # not created: Windows allows no file some of these names
                script, old, new = root / "tools/migrations/config_v1_to_v2.py", root / "old.json", root / "old.v2.json"
                command = self.upgrade_command(root, old, "{}")
                self.assertEqual(command, f"python3 {q}{script}{q} {q}{old}{q} -o {q}{new}{q}")
                self.assertEqual(shell_words(command), [str(script), str(old), "-o", str(new)])

    def test_upgrade_command_leaves_plain_paths_bare(self):
        root = Path(os.path.abspath("/srv/basalt"))
        script, old, new = root / "tools/migrations/config_v1_to_v2.py", root / "old.json", root / "old.v2.json"
        self.assertEqual(self.upgrade_command(root, old, "{}"), f"python3 {script} {old} -o {new}")

    def test_top_level_settings_a_model_lacks_are_left_out_for_it(self):
        p = conf({"engine": {"kv": "int8", "spec": 7, "pool-workers": 8},
                  "models": [{"model": "a.basalt"}, {"model": "b.basalt", "route-prior": 1}]})

        def refused(path, group):
            return path.endswith("b.basalt") and group[0] in ("--spec", "--route-prior")
        (a, _, afile, _), (b, _, bfile, _) = model_settings(build_parser(), ["--config", p], refused)
        self.assertEqual(afile, ["--kv", "int8", "--spec", "7", "--pool-workers", "8"])
        self.assertEqual(a.skipped, [])
        # an entry's own flag is not asked here: the engine's check refuses it at start
        self.assertEqual(bfile, ["--kv", "int8", "--pool-workers", "8", "--route-prior", "1"])
        self.assertEqual(b.skipped, ["--spec"])

    def test_model_and_alias_do_not_go_with_a_config(self):
        p = conf({"models": [{"model": "a.basalt"}]})
        for extra, text in ((["--model", "b.basalt"], "^--model is not supported when using a config file$"),
                            (["--alias", "x"], "^--alias is not supported when using a config file$"),
                            (["--model", "b.basalt", "--alias", "x"],
                             "^--model and --alias are not supported when using a config file$")):
            with self.assertRaisesRegex(ValueError, text):
                model_settings(build_parser(), ["--config", p, *extra])

    def test_the_command_line_applies_to_every_model(self):
        p = conf({"models": [{"model": "a.basalt", "max-running": 2, "max-context": 8192}, {"model": "b.basalt"}]})
        (a, _, afile, acli), (b, _, _, bcli) = model_settings(build_parser(), ["--config", p, "--vision", "cpu", "--kv", "int8"])
        self.assertEqual((a.vision, b.vision), ("cpu", "cpu"))
        self.assertEqual(acli, ["--kv", "int8"])
        self.assertEqual(bcli, ["--kv", "int8"])
        self.assertEqual(flag_value(afile, "--max-context"), "8192")

    def test_errors(self):
        ap = build_parser()
        entry = {"model": "m.basalt"}
        for obj, msg in (({"spec": 7, "models": [entry]}, "unexpected key"),
                         ({"models": []}, "at least one"),
                         ({"models": [1]}, "at least one"),
                         ({"models": {}}, "at least one"),
                         ({"models": [{"alias": "x"}]}, 'models\\[0\\]: "model" names'),
                         ({"models": [{"model": 3}]}, 'models\\[0\\]: "model" names'),
                         ({"models": [entry, {"model": "b", "port": 1}]}, "models\\[1\\].port: a server option"),
                         ({"models": [{"model": "b", "vision": True}]}, "vision: use one of"),
                         ({"models": [{"model": "b", "max-running": [1]}]}, "one value"),
                         ({"models": [{"model": "b", "fit-max-tokens": 1}]}, "true or false"),
                         ({"models": [entry], "server": {"nope": 1}}, "not a server option"),
                         ({"models": [entry], "server": {"spec": 7}}, "not a server option \\(engine flags go under"),
                         ({"models": [entry], "server": {"engine-bin": "/x/basalt"}}, "engine-bin is set by basalt serve"),
                         ({"models": [entry], "server": {"max-running": 2}}, "a model setting"),
                         ({"models": [entry], "server": {"model": "m"}}, "a model setting"),
                         ({"models": [entry], "server": {"port": [1]}}, "one value"),
                         ({"models": [entry], "server": {"config": "x"}}, "not a server option"),
                         ({"models": [entry], "server": {"grammar": False}}, 'server.grammar: a model setting, set it under "engine"'),
                         ({"models": [entry], "server": {"no-grammar": True}}, '^server.no-grammar: not a server option \\(engine flags go under "engine"\\)$'),
                         ({"models": [entry], "server": {"no-kv-pool": True}}, '^server.no-kv-pool: not a server option \\(engine flags go under "engine"\\)$'),
                         ({"models": [entry], "engine": {"port": 1}}, "a server option"),
                         ({"models": [entry], "engine": {"model": "x"}}, "in a model entry"),
                         ({"models": [entry], "engine": {"spec": None}}, "expected a string or number"),
                         ({"models": [entry], "engine": {"spec": ""}}, "expected a string or number"),
                         ({"models": [entry], "engine": {"kv": ["int8", "x"]}}, 'kv takes one value, got \\["int8", "x"\\]'),
                         ({"models": [entry], "engine": {"kv": {"a": 1}}}, "expected a string or number"),
                         ({"models": [entry], "engine": []}, "must be an object")):
            with self.assertRaisesRegex(ValueError, msg, msg=str(obj)):
                load_config_file(conf(obj), ap)
        for text in ("[1]", "{"):
            with self.assertRaises(ValueError):
                load_config_file(write(text), ap)
        with self.assertRaises(ValueError):
            load_config_file("/nonexistent/config.json", ap)

    def test_unknown_engine_key(self):
        known = {"--spec", "--kv"}
        engine = load_config_file(conf({"engine": {"spc": 1}, "models": [{"model": "m"}]}), build_parser()).models[0].shared_words
        with self.assertRaisesRegex(ValueError, "--spc is not an engine flag"):
            check_engine_flags(engine, known, "--config c.json")
        check_engine_flags(["--kv", "int8"], known, "x")
        check_engine_flags(["--spec", "-1", "--kv", "int8"], known, "x")      # value words are not names
        check_engine_flags(["--anything", "1"], None, "x")      # no readable binary: unchecked
        with self.assertRaisesRegex(ValueError, "command line: --kvv is not an engine flag"):
            check_engine_flags(["--kv", "int8", "--kvv", "1"], known, "command line")
        # a flag of a model the binary was built without (BASALT_MODELS) is named as such, not as unknown
        with self.assertRaisesRegex(ValueError, "x: --kv-resident is for qwen4exp, qwen35, qwen35moe, mistral5, museglimmer, which this engine "
                                                "build left out"):
            check_engine_flags(["--kv-resident", "40960"], known, "x")

    def test_values_become_words(self):
        engine = load_config_file(conf({"models": [{"model": "m"}], "engine": {
            "kv": "int8", "resident_experts": True, "no-x": False, "rate": 0.5}}), build_parser()).models[0].shared_words
        self.assertEqual(engine, ["--kv", "int8", "--resident-experts", "--rate", "0.5"])


class Precedence(unittest.TestCase):
    def test_server_options(self):
        a, *_ = parse([], {"server": {"port": 9000, "alias": "cfg"}})
        self.assertEqual((a.port, a.alias), (9000, "cfg"))
        a, *_ = parse(["--port", "9100"], {"server": {"port": 9000, "alias": "cfg"}})
        self.assertEqual((a.port, a.alias), (9100, "cfg"))
        a, *_ = parse([], None)
        self.assertEqual(a.port, 8080)

    def test_repeatable_options_replace(self):
        a, *_ = parse([], {"server": {"cors-origin": ["http://a"]}})
        self.assertEqual(a.cors_origin, ["http://a"])
        a, *_ = parse(["--cors-origin", "http://b"], {"server": {"cors-origin": ["http://a"]}})
        self.assertEqual(a.cors_origin, ["http://b"])

    def test_switch_true_and_false(self):
        self.assertTrue(parse([], {"server": {"lazy": True}})[0].lazy)
        self.assertFalse(parse([], {"server": {"lazy": False}})[0].lazy)
        self.assertTrue(parse(["--lazy"], {"server": {"lazy": False}})[0].lazy)

    def test_engine_flags(self):
        _, _, file_words, cli_words = parse(["--spec", "5", "--kv", "fp16", "--resident-experts"],
                                            {"engine": {"spec": 7, "max-context": 32768, "kv": "int8"}})
        self.assertEqual(file_words, ["--spec", "7", "--max-context", "32768", "--kv", "int8"])
        self.assertEqual(cli_words, ["--spec", "5", "--kv", "fp16", "--resident-experts"])

    def test_late_edit_checkpoint_per_model(self):
        path = conf({"engine": {"late-edit-checkpoint": True},
                     "models": [{"model": "a.basalt"}, {"model": "b.basalt", "late-edit-checkpoint": False}]})
        settings = model_settings(build_parser(), ["--config", path])
        self.assertEqual([file_words for _, _, file_words, _ in settings], [["--late-edit-checkpoint"], []])

    def test_late_edit_checkpoint_with_host_kv(self):
        path = conf({"models": [{"model": "a.basalt", "kv-resident": "host", "late-edit-checkpoint": True},
                                {"model": "b.basalt", "kv-resident": "host"}]})
        settings = model_settings(build_parser(), ["--config", path])
        self.assertEqual([file_words for _, _, file_words, _ in settings],
                         [["--kv-resident", "host", "--late-edit-checkpoint"], ["--kv-resident", "host"]])

    def test_route_tail_skip_config_words(self):
        # the optional-value flag: a number is its value, true is the bare flag, false leaves it off
        for value, words in ((7, ["--route-tail-skip", "7"]), (True, ["--route-tail-skip"]), (False, [])):
            _, _, file_words, _ = parse([], {"engine": {"route-tail-skip": value}})
            self.assertEqual(file_words, words)
        _, _, _, cli_words = parse(["--route-tail-skip", "--resident-experts"])
        self.assertEqual(cli_words, ["--route-tail-skip", "--resident-experts"])

    def test_route_prior_config_words(self):
        _, _, file_words, _ = parse([], {"engine": {"route-prior": 1.5}})
        self.assertEqual(file_words, ["--route-prior", "1.5"])

    def test_the_command_line_wins_over_the_file(self):
        # the engine reads its words in order and a later flag wins
        _, _, file_words, cli_words = parse(["--kv", "fp16"], {"engine": {"kv": "int8"}})
        words = file_words + cli_words
        self.assertEqual(words, ["--kv", "int8", "--kv", "fp16"])
        self.assertEqual(flag_value(words, "--kv"), "fp16")

    def test_switches(self):
        _, _, file_words, cli_words = parse(["--resident-experts"], {"engine": {"on": True, "off": False}})
        self.assertEqual(file_words, ["--on"])
        self.assertEqual(cli_words, ["--resident-experts"])

    def test_negative_value_words(self):
        _, _, _, cli_words = parse(["--vram-reserve-mib", "-1", "--x=-2"])
        self.assertEqual(cli_words, ["--vram-reserve-mib", "-1", "--x", "-2"])
        check_engine_flags(cli_words, {"--vram-reserve-mib", "--x"}, "cli")

    def test_gpu_is_a_server_setting(self):
        with self.assertRaisesRegex(ValueError, "cli: --peer-device is not an engine flag"):
            check_engine_flags(["--peer-device", "1"], {"--gpu"}, "cli")
        with self.assertRaisesRegex(ValueError, "gpu is a server setting"):
            check_engine_flags(["--gpu", "0,1"], {"--gpu"}, "--config c.json")
        for flag in ("--gpu-mode", "--gpu-share"):
            with self.assertRaisesRegex(ValueError, f"{flag[2:]} is a server setting"):
                check_engine_flags([flag, "peer"], {flag}, "--config c.json")

    def test_extras(self):
        self.assertEqual(split_engine_extras(["--kv", "int8", "--resident-experts", "--seed=3", "--x", "-1"]),
                         ["--kv", "int8", "--resident-experts", "--seed", "3", "--x", "-1"])
        self.assertEqual(split_engine_extras([]), [])
        for bad in (["stray"], ["-1", "--x"], ["--"]):
            with self.assertRaises(ValueError):
                split_engine_extras(bad)

    def test_former_server_options_are_engine_flags(self):
        for name in ("spec", "mtp-max-t", "max-context", "peer-exclusive"):
            self.assertNotIn(name, server_options(build_parser()))
        _, _, _, cli_words = parse(["--spec", "5", "--peer-exclusive", "--max-context=8192"])
        self.assertEqual(cli_words, ["--spec", "5", "--peer-exclusive", "--max-context", "8192"])

    def test_server_read_flags_are_found_last_wins(self):
        self.assertEqual(flag_value(["--spec", "3", "--kv", "x", "--spec", "5"], "--spec"), "5")
        self.assertIsNone(flag_value(["--spec"], "--spec"))
        self.assertIsNone(flag_value([], "--spec"))

    def test_startup_items(self):
        self.assertEqual(start_items(["--max-context", "32768", "--resident-experts", "--kv", "int8",
                                      "--pool-workers", "8",
                                      "--vram-reserve-mib", "500", "--conversation-cache-disk-mib", "32768"],
                                     ["--spec", "7", "--pool-workers", "12"]),
                         ["ctx=32768", "resident-experts", "kv=int8", "reserve=500MiB",
                          "disk-cache=32768MiB", "spec=7", "pool=12"])
        self.assertEqual(start_items([], [], grammar=(False, "cli")), ["grammar=off"])
        self.assertEqual(start_items([], []), [])
        self.assertEqual(start_items(["--conversation-cache-dir", "/x"], []), [])
        self.assertEqual(start_items(["--conversation-cache-dir", "/x"], [], debug=True), ["conversation-cache-dir=/x"])

    def test_model_line_pads_the_name(self):
        self.assertEqual(model_line("Qwen", 12, ["kv=int8", "ctx=8192"]), "[server] Qwen         kv=int8 ctx=8192")
        self.assertEqual(model_line("Qwen", 4, []), "[server] Qwen")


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


class EveryOption(unittest.TestCase):
    def sample(self, act):
        if act.nargs == 0:
            return True
        if act.choices:
            return [c for c in act.choices][-1]
        if act.type is int or act.type is running_count or act.type is budget_count:
            return 7
        if act.dest == "answer_room":
            return 7
        if act.type is vision_setting:                      # --vision: a GPU number is a valid sample
            return "1"
        if act.type is video_tokens:
            return 1024
        if act.type is float or act.type is cost_rate:   # --cost-*: a price per million tokens
            return 0.25
        if act.dest in SAMPLING_KEYS:                      # the model file's checks apply
            return 0.5 if SAMPLING_KEYS[act.dest][0] is float else 7
        # a path the config file resolves against its own directory: absolute in this platform's own form, so the
        # resolution leaves it as it is
        return str(Path(TMP.name) / "x") if act.dest in ("model", "tokenizer", "image_dir") else "x"

    def test_every_server_option_by_both_paths(self):
        ap = build_parser()
        for name, act in server_options(ap).items():
            # grammar and kv-pool are on by default: their no- forms differ (test_grammar, test_kv_pool_setting)
            if name in ("api-key", "api-key-file", "engine-bin", "grammar", "kv-pool"):
                continue
            v = "localhost" if name == "host" else self.sample(act)
            if isinstance(act, argparse._AppendAction):
                cli, cfgv = ["--" + name, str(v)], [v]
            elif v is True:
                cli, cfgv = ["--" + name], True
            else:
                cli, cfgv = ["--" + name, str(v)], v
            by_cli = parse(cli)[0]
            by_cfg = parse([], {"server": {name: cfgv}})[0]
            dest = act.dest
            self.assertEqual(getattr(by_cfg, dest), getattr(by_cli, dest), name)
            self.assertNotEqual(getattr(by_cli, dest), ap.get_default(dest), name)

    def test_every_engine_flag_by_both_paths(self):
        flags = engine_parser_flags()
        server = set(server_options(build_parser()))
        # A parse that came back empty or cut short would make the loop below vacuous.
        self.assertIn("--help", flags)
        self.assertTrue(any(f[2:] not in server for f in flags), "no engine-only flags parsed")
        with mock.patch("serve.config.subprocess.run", return_value=subprocess.CompletedProcess([], 0, "\n".join(flags) + "\n", "")):
            known = engine_flags_of("/e/basalt")
        self.assertEqual(known, set(flags))
        for flag, takes_value in flags.items():
            if flag == "--help":                           # the server answers its own help
                continue
            if flag[2:] in server:                         # the server's own: --model, --vision, ...
                with self.assertRaises(ValueError, msg=flag):
                    load_config_file(conf({"engine": {flag: 1}}), build_parser())
                continue
            if flag == "--adapter":   # a form of its own (test_adapters.py)
                continue
            cli = [flag, "5"] if takes_value else [flag]
            cfgv = 5 if takes_value else True
            _, _, _, cli_words = parse(cli)
            _, _, file_words, _ = parse([], {"engine": {flag: cfgv}})
            self.assertEqual(cli_words[:1], [flag], flag)
            self.assertEqual(cli_words[1:], ["5"] * takes_value, flag)
            self.assertEqual(file_words, [flag, "5"] if takes_value else [flag], flag)
            check_engine_flags(cli_words, known, "cli")
            check_engine_flags(file_words, known, "config")

    def test_the_built_engine_accepts_every_flag(self):
        engine_bin = ROOT / "bin/basalt"
        if not engine_bin.exists():
            self.skipTest("no built bin/basalt")
        listed = engine_flags_of(str(engine_bin)) or set()
        self.assertIsNone(built_flag_mismatch(listed))

    def test_built_flag_mismatch_supports_partial_model_builds(self):
        all_models = set(built_in_models(ROOT))
        qwen4 = engine_flags_for_models({"qwen4exp"})
        ernie = engine_flags_for_models({"ernie55"})
        self.assertIsNone(built_flag_mismatch(engine_flags_for_models(all_models)))
        self.assertIsNone(built_flag_mismatch(qwen4))
        self.assertIsNone(built_flag_mismatch(ernie))
        self.assertNotIn("--max-running", ernie)
        self.assertEqual(built_flag_mismatch(qwen4 - {"--kv"}), ({"--kv"}, set()))
        self.assertEqual(built_flag_mismatch(qwen4 | {"--no-such-flag"}), (set(), {"--no-such-flag"}))


class ApiKey(unittest.TestCase):
    def test_the_config_cannot_hold_a_key(self):
        hint = r"api-key can't be set in a config file; pass --api-key or --api-key-file on the command line"
        for obj in ({"server": {"api-key": "k"}}, {"server": {"--api_key": "k"}}, {"server": {"API-KEY": "k"}},
                    {"server": {"api-key-file": "k.txt"}}, {"engine": {"api-key": "k"}}):
            with self.assertRaisesRegex(ValueError, hint):
                load_config_file(conf({**obj, "models": [{"model": "m"}]}), build_parser())
        for key in ("api-key", "api-key-file"):
            with self.assertRaisesRegex(ValueError, hint):
                load_config_file(conf({"models": [{"model": "m", key: "k"}]}), build_parser())

    def test_a_network_host_from_the_config_starts_without_a_key(self):
        cfg = {"server": {"host": "0.0.0.0"}}
        self.assertEqual(parse([], cfg)[0].host, "0.0.0.0")
        a = parse(["--api-key", "k"], cfg)[0]
        self.assertEqual((a.host, a.api_key), ("0.0.0.0", "k"))
        self.assertEqual(parse([], {"server": {"host": "127.0.0.1"}})[0].host, "127.0.0.1")

    def test_exposed_without_key(self):
        self.assertTrue(exposed_without_key("0.0.0.0", ""))
        self.assertFalse(exposed_without_key("0.0.0.0", "k"))
        self.assertFalse(exposed_without_key("127.0.0.1", ""))


class Startup(unittest.TestCase):
    """The server process itself: the checks of main() apply to values from the file."""

    def run_server(self, cfg, *argv):
        own_port = [] if "port" in cfg.get("server", {}) or "--port" in argv else ["--port", str(free_port())]
        r = subprocess.run([sys.executable, "-m", "serve.server", "--config", conf(cfg), *own_port, *argv], cwd=ROOT,
                           capture_output=True, text=True, timeout=60, env=os.environ)
        return r.returncode, r.stderr

    def test_requirements_apply_to_the_file(self):
        entry = {"model": "m.basalt"}
        code, err = self.run_server({})
        self.assertEqual(code, 2)
        self.assertIn("Basalt requires v2 config", err)
        code, err = self.run_server({"models": [entry]})
        self.assertIn("the server needs --model and the engine binary", err)
        code, err = self.run_server({"models": [{**entry, "gpu": "a,b"}], "server": {"mock-engine": True}})
        self.assertIn('gpu "a,b": expected a card number like 0, a list like 0,1 (the first is the main card), or all; see docs/configuration/gpus.md', err)
        code, err = self.run_server({"models": [{**entry, "gpu": "0,1"}], "server": {"mock-engine": True}})
        self.assertIn("gpu 0,1 names 2 cards: set gpu-mode to peer, split or tensor; see docs/configuration/gpus.md", err)
        code, err = self.run_server({"models": [{**entry, "gpu": 0, "gpu-mode": "peer"}], "server": {"mock-engine": True}})
        self.assertIn('gpu-mode peer: gpu names one card (gpu "0"); a mode needs two or more', err)
        code, err = self.run_server({"models": [entry]}, "--mock-engine", "--api-key", "")
        self.assertEqual(code, 2)
        self.assertIn("--api-key is empty", err)
        for key, value in (("api-key", "k"), ("api-key-file", "k.txt")):
            code, err = self.run_server({"models": [entry], "server": {key: value}})
            self.assertEqual(code, 2)
            self.assertIn("api-key can't be set in a config file; pass --api-key or --api-key-file on the command line", err)
        key_file = Path(TMP.name) / "key.txt"
        key_file.write_text("s3cret\n", encoding="utf-8")
        code, err = self.run_server({"models": [entry]}, "--mock-engine", "--api-key", "k", "--api-key-file", str(key_file))
        self.assertEqual(code, 2)
        self.assertIn("give --api-key or --api-key-file, not both", err)
        code, err = self.run_server({"models": [entry]}, "--mock-engine", "--api-key-file", str(key_file) + ".missing")
        self.assertEqual(code, 2)
        self.assertIn("--api-key-file", err)
        code, err = self.run_server({"models": [entry], "server": {"nope": 1}})
        self.assertIn("not a server option", err)
        code, err = self.run_server({"models": [entry], "server": {"port": "abc"}})
        self.assertEqual(code, 2)

    def test_model_files_are_checked_before_anything_loads(self):
        d = Path(TMP.name)
        fake_engine = d / "engine"
        fake_engine.write_text("")
        gone, gone2, folder = d / "gone.basalt", d / "gone2.basalt", d / "folder.basalt"
        folder.mkdir(exist_ok=True)
        eng = ["--engine-bin", str(fake_engine)]
        code, err = self.run_server({"models": [{"model": str(gone), "alias": "Big One"}]}, *eng)
        self.assertEqual(code, 2)
        self.assertIn(f"[server] error: model 'Big One': file not found: {gone} (the \"model\" key in ", err)
        self.assertNotIn("Errno", err)
        code, err = self.run_server({"models": [{"model": str(gone)}, {"model": str(folder)}, {"model": str(gone2)}]}, *eng)
        self.assertEqual(code, 2)
        lines = [x for x in err.splitlines() if x.startswith("[server] error:")]
        self.assertEqual(len(lines), 3)
        self.assertIn(f"models[0]: file not found: {gone} ", lines[0])
        self.assertIn(f"models[1]: {folder} is a directory", lines[1])
        self.assertIn(f"models[2]: file not found: {gone2} ", lines[2])
        self.assertNotIn("Errno", err)

    def test_model_file_of_the_command_line(self):
        gone = Path(TMP.name) / "gone.basalt"
        r = subprocess.run([sys.executable, "-m", "serve.server", "--model", str(gone), "--engine-bin", sys.executable,
                            "--port", str(free_port())], cwd=ROOT, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 2)
        self.assertIn(f"[server] error: model: file not found: {gone} (--model)", r.stderr)
        self.assertNotIn("Errno", r.stderr)

    def test_script_filter(self):
        from serve.config import checked_sampling
        from serve.engine.process import ProcessEngine
        for mode in ("off", "auto", "ban-cjk", "ban-latin"):
            checked_sampling({"script_filter": mode})
            self.assertIn(f"script_filter={mode}", ProcessEngine.sampling_keys({"script_filter": mode}))
        checked_sampling({"script_filter": None})
        self.assertNotIn("script_filter=", ProcessEngine.sampling_keys({}))
        with self.assertRaisesRegex(ValueError, "script_filter"):
            checked_sampling({"script_filter": "invalid"})

    def test_peer_reserve_mib_list_and_scalar(self):
        from serve.config import engine_words
        self.assertEqual(engine_words("peer-reserve-mib", 450), ["--peer-reserve-mib", "450"])
        self.assertEqual(engine_words("peer-reserve-mib", [450]), ["--peer-reserve-mib", "450"])
        self.assertEqual(engine_words("peer-reserve-mib", [0, 0]), ["--peer-reserve-mib", "0,0"])
        self.assertEqual(engine_words("peer-reserve-mib", "450,2600"), ["--peer-reserve-mib", "450,2600"])
        self.assertEqual(engine_words("peer-reserve-mib", [450, 2600]), ["--peer-reserve-mib", "450,2600"])
        for bad in ([], [-1, 450], [True, 450], ["450", 2600], [450.5, 2600]):
            with self.assertRaises(ValueError):
                engine_words("peer-reserve-mib", bad)


if __name__ == "__main__":
    unittest.main()
