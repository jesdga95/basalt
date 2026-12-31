"""Config inheritance, per-model overrides, and JSON schema checks for conversation-cache-untiered."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from serve.config import build_parser, model_settings
from serve.engine.flags import flag_value
from serve.tests.test_config_schema import SCHEMA, at, errors


class ConversationCacheUntieredConfigTests(unittest.TestCase):
    def _write_conf(self, data: dict) -> str:
        f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8")
        json.dump({"version": 2, **data}, f)
        f.close()
        self.addCleanup(lambda p=f.name: Path(p).unlink(missing_ok=True))
        return f.name

    def test_inherits_from_engine_and_model_entry_overrides_both_directions(self):
        p = self._write_conf({
            "engine": {"conversation-cache-untiered": "off"},
            "models": [{"model": "a.basalt"}, {"model": "b.basalt", "conversation-cache-untiered": "on"}],
        })
        (_, _, inherited, _), (_, _, overridden, _) = model_settings(build_parser(), ["--config", p])
        self.assertEqual(flag_value(inherited, "--conversation-cache-untiered"), "off")
        self.assertEqual(flag_value(overridden, "--conversation-cache-untiered"), "on")

        p = self._write_conf({
            "engine": {"conversation-cache-untiered": "on"},
            "models": [{"model": "a.basalt"}, {"model": "b.basalt", "conversation-cache-untiered": "off"}],
        })
        (_, _, inherited, _), (_, _, overridden, _) = model_settings(build_parser(), ["--config", p])
        self.assertEqual(flag_value(inherited, "--conversation-cache-untiered"), "on")
        self.assertEqual(flag_value(overridden, "--conversation-cache-untiered"), "off")

    def test_command_line_overrides_inherited_and_per_model_values(self):
        flag = "--conversation-cache-untiered"
        for config, cli in (("on", "off"), ("off", "on")):
            with self.subTest(cli=cli):
                path = self._write_conf({
                    "engine": {"conversation-cache-untiered": config},
                    "models": [{"model": "a.basalt"}, {"model": "b.basalt", "conversation-cache-untiered": config}],
                })
                settings = model_settings(build_parser(), ["--config", path, flag, cli])
                self.assertEqual([flag_value(words, flag) for _, _, words, _ in settings], [config, config])
                for _, _, words, overrides in settings:
                    self.assertEqual(flag_value(words + overrides, flag), cli)

    def test_omitted_emits_no_flag(self):
        p = self._write_conf({"models": [{"model": "a.basalt"}]})
        ((_, _, words, _),) = model_settings(build_parser(), ["--config", p])
        self.assertIsNone(flag_value(words, "--conversation-cache-untiered"))

    def test_schema_accepts_on_and_off_and_rejects_bad_values(self):
        for place in ("engine", "entry"):
            for good in ("on", "off"):
                self.assertEqual(errors(SCHEMA, at(place, "conversation-cache-untiered", good)), [], (place, good))
            for bad in (True, False, 0, 1, "maybe", "OFF", "ON", "", None):
                self.assertTrue(errors(SCHEMA, at(place, "conversation-cache-untiered", bad)), (place, bad))
        self.assertTrue(errors(SCHEMA, at("server", "conversation-cache-untiered", "off")))


if __name__ == "__main__":
    unittest.main()
