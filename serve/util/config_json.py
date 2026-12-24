"""The JSON reader for server configuration files."""
import json


def load_config_json(path: str):
    with open(path, encoding="utf-8-sig") as f:
        return json.loads(without_comments(f.read()))


def without_comments(text: str) -> str:
    """`text` with each `//` comment blanked, so every position in it is still the original file's."""
    if "//" not in text:
        return text
    parts = []
    start = i = 0
    quoted = False
    while i < len(text):
        if quoted and text[i] == "\\":
            i += 2
            continue
        if text[i] == '"':
            quoted = not quoted
        elif not quoted and text.startswith("//", i):
            end = text.find("\n", i)
            if end < 0:
                end = len(text)
            parts.extend((text[start:i], " " * (end - i)))
            start = i = end
            continue
        i += 1
    parts.append(text[start:])
    return "".join(parts)
