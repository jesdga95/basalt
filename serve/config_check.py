"""Checks a --config file without starting the server: every setting the server would refuse, as its message and the place in
the file it is about.

    python -m serve.config_check FILE [--engine-bin BINARY] [--json]

The file is read by the server's own reader (serve/config.py), so what this accepts is what `basalt serve --config` accepts,
apart from what only a start finds out (the model files, the port, the GPUs). With --engine-bin the engine flags under
"engine" and in the model entries are checked against the flags that binary lists. Exit code 0 when the file is fine, 1 when
it has errors, 2 when this module was not asked a question it can answer.

--json writes {"file": PATH, "ok": BOOL, "errors": [{"path": "server.port" | null, "message": TEXT}]} to standard output;
without it each error is one line `FILE: PATH: MESSAGE` on standard error.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import stat
import struct
import sys

from serve import flag_table
from serve.config import (ENGINE_FLAGS, ModelEntry, build_parser, check_engine_flags, check_engine_values, engine_flags_of,
                          engine_groups, load_config_file, model_settings)
from serve.tls import tls_mode
from tools.model_file import ModelFile

# a message that starts with the setting it is about: server.port, engine.kv, models[1].gpu, models[0]
# or an option the command-line parser refused: argument --port: invalid int value: 'abc'
WHERE = re.compile(r"((?:server|engine|models\[\d+\])(?:\.[^\s:]+)?): |argument (--[\w-]+): ")


def raising_parser() -> argparse.ArgumentParser:
    """The server's parser, whose own exit on a bad value is a ValueError with the message."""
    ap = build_parser()

    def error(message: str) -> None:
        raise ValueError(message)
    ap.error = error                        # type: ignore[method-assign]
    return ap


def draft_vocab_file_problems(models: list[ModelEntry]) -> list[str]:
    """Check the effective path for engines that always open the explicit draft vocabulary."""
    errors = []
    file_check_models = flag_table.facts(ENGINE_FLAGS["draft-vocab"]).get("file_check_models", ())
    # A regular file could be replaced with a FIFO between stat and open.
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    for entry in models:
        if entry.draft_vocab is None:
            continue
        try:
            if not os.path.isfile(entry.path):
                continue
            model = ModelFile(entry.path)
            part, offset, size = model.at("meta")
            if offset + size > os.path.getsize(part):
                continue
            meta = json.loads(model.read("meta"))
            arch = meta["gguf_kv"]["general.architecture"]
        except (OSError, ValueError, KeyError, TypeError, OverflowError, struct.error):
            continue  # model-file errors belong to the engine start

        if arch not in file_check_models:
            continue
        setting, value = entry.draft_vocab
        path = os.path.join(os.getcwd(), value)  # only for display; launch and check use the original spelling
        try:
            if not stat.S_ISREG(os.stat(value).st_mode):
                errors.append(f"{setting}: not a regular file: {path}")
                continue
            fd = os.open(value, flags)
            try:
                if not stat.S_ISREG(os.fstat(fd).st_mode):
                    errors.append(f"{setting}: not a regular file: {path}")
            finally:
                os.close(fd)
        except FileNotFoundError:
            errors.append(f"{setting}: file not found: {path}")
        except OSError as e:
            errors.append(f"{setting}: cannot read {path}: {e.strerror or e}")
    return errors


def problems(path: str, engine_bin: str | None = None, text: str | None = None) -> list[dict]:
    """The errors of the config file at `path`, each {"path", "message"}; empty when it is fine. `text` stands for what
    the file holds."""
    messages: list[str] = []
    ap = raising_parser()
    try:
        cfg = load_config_file(path, ap, messages, text)
        uses_models = True
        if not messages:
            try:
                settings = model_settings(ap, ["--config", path], text=text)
            except ValueError as e:
                messages.append(str(e))
            else:
                a = settings[0][0]
                uses_models = not a.mock_engine
                try:
                    tls_mode(a.tls, a.tls_cert, a.tls_key)
                except ValueError as e:
                    messages.append(f"server.tls: {e}")
        known = engine_flags_of(engine_bin) if engine_bin else None
        # the "engine" flags are the same in every entry: say each unknown one once
        shared = list(dict.fromkeys(tuple(g) for entry in cfg.models for g in engine_groups(entry.shared_words)))
        own = [(f"models[{entry.index}]", g) for entry in cfg.models for g in engine_groups(entry.own_words)]
        for where, group in [("engine", list(g)) for g in shared] + own:
            try:
                check_engine_flags(group, known, where)
                check_engine_values(group, where)
            except ValueError as e:
                messages.append(str(e))
        # Edited text is also checked by the web editor. Look on disk only for a local file check.
        if text is None and uses_models and (known is None or "--draft-vocab" in known):
            messages.extend(draft_vocab_file_problems(cfg.models))
    except ValueError as e:
        messages.append(str(e))
    out = []
    for text in dict.fromkeys(messages):
        m = WHERE.match(text)
        out.append({"path": (m[1] or m[2]) if m else None, "message": text[m.end():] if m else text})
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="python -m serve.config_check", description=__doc__.split("\n")[0])
    ap.add_argument("file")
    ap.add_argument("--engine-bin")
    ap.add_argument("--json", action="store_true")
    try:
        a = ap.parse_args(argv)
    except SystemExit:
        return 2
    errors = problems(a.file, a.engine_bin)
    if a.json:
        print(json.dumps({"file": a.file, "ok": not errors, "errors": errors}, indent=2))
    else:
        for e in errors:
            print(f"{a.file}: {e['path'] + ': ' if e['path'] else ''}{e['message']}", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
