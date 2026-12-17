"""data/flags.toml: the table is valid, what is written from it is on disk, and a broken entry is named."""
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from serve.flag_table import facts, load  # noqa: E402
from tools.flags import docs_out, gen  # noqa: E402
from tools.flags.help_text import block_lines  # noqa: E402
from tools.flags.table import built_in_models, problems  # noqa: E402


class FlagTable(unittest.TestCase):
    def test_the_table_is_valid_and_its_files_are_written(self):
        table = load()
        self.assertEqual(problems(table, built_in_models()), [])
        self.assertEqual(gen.stale(table, ROOT), [])

    def test_the_launchers_words_are_the_tables(self):
        # `basalt serve` reads three words itself before the server gets the rest (cli/serve.cpp)
        launcher = load()["launcher"]
        source = (ROOT / "src/program/cli/serve.cpp").read_text(encoding="utf-8").split("int serve_subcommand(")[0]
        self.assertEqual(set(re.findall(r'a == "--([a-z-]+)"', source)), set(launcher))
        self.assertEqual(set(re.findall(r'joined\("--([a-z-]+)"\)', source)),
                         {key for key, entry in launcher.items() if facts(entry).get("eq")})

    def test_a_broken_entry_is_named(self):
        models = ["one", "two"]
        cases = {
            "a flag with a value needs a type": {"engine": {"x": {"flag": {"value": "N"}}}},
            "type str is not one of": {"engine": {"x": {"flag": {"value": "N", "type": "str"}}}},
            "models names three": {"engine": {"x": {"flag": {"models": ["three"]}}}},
            "a choice names its choices": {"engine": {"x": {"flag": {"value": "M", "type": "choice"}}}},
            "the help says {default}": {"engine": {"x": {"flag": {"value": "N", "type": "int"}, "help": "n (default {default})"}}},
            "help_in names y": {"engine": {"x": {"help_in": "y"}}},
            "forward, and the engine has no --x": {"server": {"x": {"flag": {"forward": True}}}},
            "not a program": {"cli": {}},
        }
        for text, table in cases.items():
            self.assertTrue(any(text in line for line in problems(table, models)), text)

    def test_the_rows_of_a_marked_docs_table_are_the_tables(self):
        table = {"server": {"port": {"doc": {"type": "integer", "default": "`8080`", "text": "TCP port."}},
                            "seed": {"flag": {"scope": "entry"}, "doc": {"type": "integer", "text": "Seed."}},
                            "top-k": {"doc_in": "seed"}},
                 "engine": {"kv": {"flag": {"value": "F"}, "doc": {"type": "name", "default": "", "text": "KV."}}}}
        page = "\n".join(["<!-- flag rows: server engine -->", "| Setting | Where | Type, values | Default | What it does |",
                          "|---|---|---|---|---|", "| `port` | edited | by | hand | here |", "| `seed`, `top-k` | | | | |",
                          "| `kv` | | | | |", "| `ppl=K` | request key | | | left as it stands |", "", "| `port` | not | a | marked | table |"])
        used = []
        self.assertEqual(docs_out.written(table, page, used).split("\n")[3:], [
            "| `port` | server | integer | `8080` | TCP port. |", "| `seed`, `top-k` | entry or engine | integer | | Seed. |",
            "| `kv` | entry or engine | name | | KV. |", "| `ppl=K` | request key | | | left as it stands |", "",
            "| `port` | not | a | marked | table |"])
        self.assertEqual(used, [("server", "port"), ("server", "seed"), ("engine", "kv")])
        with self.assertRaisesRegex(ValueError, "top-k has no doc"):
            docs_out.written(table, page.replace("`seed`, `top-k`", "`top-k`"))

    def test_help_text_starts_at_the_column(self):
        flag = {"default": 16}
        self.assertEqual(block_lines({"usage": "--max-new N", "text": "tokens (default {default})\nmore"}, flag, 23),
                         ["  --max-new N          tokens (default 16)", " " * 23 + "more"])
        self.assertEqual(block_lines({"usage": "--prompt-cache-every N", "text": "long usage"}, flag, 23),
                         ["  --prompt-cache-every N  long usage"])
        self.assertEqual(block_lines({"usage": "--kv q4_0", "text": "odd", "pad": 11}, flag, 23), ["  --kv q4_0" + " " * 11 + "odd"])
        self.assertEqual(block_lines({"usage": "--top-k N --top-p F", "text": ""}, flag, 23), ["  --top-k N --top-p F"])


if __name__ == "__main__":
    unittest.main()
