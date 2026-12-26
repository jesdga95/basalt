"""docs/configuration/basalt_config.schema.json against the server's own reading of a config file.

The schema is written from the flag table; the server reads the table too. For every option and engine flag, at each
place of the file and with each kind of JSON value: a file the server takes is one the schema takes, and a key at a
place that is not its own is refused by both.
"""
from __future__ import annotations

import contextlib
import io
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from serve import flag_table  # noqa: E402
from serve.config import build_parser, check_engine_flags, model_settings  # noqa: E402

SCHEMA = json.loads((ROOT / "docs/configuration/basalt_config.schema.json").read_text(encoding="utf-8"))
TYPES = {"object": dict, "array": list, "string": str, "boolean": bool, "number": (int, float), "integer": int, "null": type(None)}
VALUES = [True, False, 1, 0, 1.5, 200, "1", "x", "on", "off", "full", "auto", "LOW", "503", [1], ["a", "b"], [1, 2], {}, None]


def errors(schema: dict, value, seen: set | None = None) -> list[str]:
    """What `value` breaks of `schema` (the keywords the config schema uses). `seen` collects the keys it knows."""
    seen = set() if seen is None else seen
    if "$ref" in schema:
        return errors(SCHEMA["$defs"][schema["$ref"].rsplit("/", 1)[1]], value, seen)
    out = []
    if "const" in schema and value != schema["const"]:
        out.append(f"not {schema['const']!r}")
    if "enum" in schema and (isinstance(value, bool) or value not in schema["enum"]):
        out.append("not one of the values")
    if "type" in schema:
        names = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(isinstance(value, TYPES[n]) and (n == "boolean" or not isinstance(value, bool)) for n in names):
            out.append(f"not {' or '.join(names)}")
    if "anyOf" in schema and all(errors(s, value) for s in schema["anyOf"]):
        out.append("none of the forms")
    if "if" in schema:
        out += errors(schema["else" if errors(schema["if"], value) else "then"], value)
    for part in schema.get("allOf", []):
        out += errors(part, value, seen)
    if isinstance(value, list):
        if not schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", len(value)):
            out.append("a list of another length")
        for item in value:
            out += errors(schema.get("items", {}), item)
    if isinstance(value, dict):
        out += [f"{k} is missing" for k in schema.get("required", []) if k not in value]
        for k, v in value.items():
            if k in schema.get("properties", {}):
                seen.add(k)
                out += errors(schema["properties"][k], v)
        if schema.get("additionalProperties") is False or schema.get("unevaluatedProperties") is False:
            out += [f"{k} is not a key here" for k in value if k not in seen]
    return out


def server_takes(config: dict) -> bool:
    """Whether the server starts from this file, as far as it can tell without an engine."""
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(config, f)
    engine_names = {"--" + key for key in flag_table.load()["engine"]}
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            for _, _, file_words, _ in model_settings(build_parser(), ["--config", f.name]):
                check_engine_flags(file_words, engine_names, "config")
        return True
    except (ValueError, SystemExit):
        return False
    finally:
        Path(f.name).unlink()


def at(place: str, key: str, value) -> dict:
    """A config with one setting at `server`, `engine` or in the model entry."""
    config = {"version": 2, "models": [{"model": "m.basalt"}]}
    if place == "entry":
        config["models"][0][key] = value
    else:
        config[place] = {key: value}
    return config


class ConfigSchema(unittest.TestCase):
    def settings(self):
        """(key, its places, the JSON values to try). The server hands an engine flag's value on unread, so an engine
        switch is tried with true and false only, a flag that takes a value without them and a choice with its own
        words: the engine refuses the rest."""
        table = flag_table.load()
        for key, entry in table["server"].items():
            flag = flag_table.facts(entry)
            scope = flag.get("scope", "server")
            if flag.get("hidden") or scope == "command-line":
                continue
            yield key, {"server": ["server"], "entry": ["engine", "entry"], "model-entry": ["entry"]}[scope], VALUES
        for key, entry in table["engine"].items():
            if key in table["server"] or key == "help" or flag_table.facts(entry).get("command"):
                continue
            optional = flag_table.facts(entry).get("form") == "optional"
            switch = not flag_table.takes_value(entry)
            values = flag_table.facts(entry).get("choices") or [v for v in VALUES if optional or isinstance(v, bool) == switch]
            yield key, ["entry"] if key == "adapter" else ["engine", "entry"], values

    def test_a_file_the_server_takes_is_one_the_schema_takes(self):
        self.assertEqual(errors(SCHEMA, at("server", "port", 8080)), [])
        checked = 0
        for key, places, values in self.settings():
            for place in places:
                for value in values:
                    if key == "model":   # the entry's own, there already
                        continue
                    config = at(place, key, value)
                    if server_takes(config):
                        checked += 1
                        self.assertEqual(errors(SCHEMA, config), [], f"{place}.{key} = {value!r}")
        self.assertGreater(checked, 400)

    def test_adapter_entries(self):
        base = {"model": "m.basalt", "alias": "m"}

        def both(entry, first=base):
            config = {"version": 2, "models": [first, entry]}
            return server_takes(config), errors(SCHEMA, config) == []
        one = {"alias": "a", "base": "m", "adapter": "v.gguf"}
        for entry in (one, {**one, "adapter": {"file": "v.gguf", "scale": 0.8, "layers": [4, 44], "mode": "project", "decode-only": True}},
                      {**one, "adapter": {"file": "v.gguf", "decode-only": False}},
                      {**one, "adapter": ["a", {"file": "b", "scale": -1}]}, {**one, "temperature": 0.3, "reasoning-effort": "low"}):
            self.assertEqual(both(entry), (True, True), entry)
        self.assertEqual(both(one, {**base, "adapter": {"file": "x"}}), (True, True))
        for entry in ({"base": "m", "adapter": "v"}, {"alias": "a", "base": "m"}, {**one, "model": "m.basalt"}, {**one, "kv": "int8"},
                      {**one, "gpu": 1}, {**one, "adapter": []}, {**one, "adapter": {"scale": 1}}, {**one, "adapter": {"file": "v", "size": 1}},
                      {**one, "adapter": {"file": "v", "layers": [4]}}, {**one, "adapter": {"file": "v", "mode": "mul"}},
                      {**one, "adapter": {"file": "v", "decode-only": 1}}, {**one, "adapter": {"file": "v", "decode-only": "yes"}},
                      {**one, "adapter": 3},
                      {"alias": "a", "adapter": "v"}):
            self.assertEqual(both(entry), (False, False), entry)

    def test_a_key_out_of_its_place_is_refused_by_both(self):
        for key, places, _ in self.settings():
            for place in {"server", "engine", "entry"} - set(places):
                for value in (True, "1"):
                    config = at(place, key, value)
                    self.assertFalse(server_takes(config), f"{place}.{key}")
                    self.assertNotEqual(errors(SCHEMA, config), [], f"{place}.{key}")
        for place in ("server", "engine", "entry"):
            self.assertNotEqual(errors(SCHEMA, at(place, "no-such-setting", 1)), [])
        self.assertNotEqual(errors(SCHEMA, {"version": 2, "models": []}), [])
        self.assertNotEqual(errors(SCHEMA, {"version": 2, "models": [{"alias": "a"}]}), [])
        self.assertNotEqual(errors(SCHEMA, {"version": 3, "models": [{"model": "m"}]}), [])


if __name__ == "__main__":
    unittest.main()
