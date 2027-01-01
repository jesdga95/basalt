#!/usr/bin/env python3
"""Regenerates serve/tests/fixtures/agnes_golden.json from the Agnes-3.1-Flash reference encoder.

    python3 -I tools/agnes_golden.py REFERENCE_DIR [OUT.json]

REFERENCE_DIR holds the model repository's encoding_agnes_moe.py (no weights). The render cases are Qwen4's (tools/
qwen4_golden.py) plus Agnes's own (the default effort xhigh, the medium tier, the identity turn), each sent through the
reference encoder; the reply parser is Qwen4's, so the parse cases are the same.
"""
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwen4_golden as Q  # noqa: E402

# (name, request, reference kwargs, generation prompt); the reference encoder takes the request's own effort names
AGNES_EXTRA = [
    ("identity turn, default effort xhigh", {"messages": [Q.USER]}, {}, True),
    ("identity turn with a client system message", {"messages": [{"role": "system", "content": "Be brief."}, Q.USER]}, {}, True),
    ("identity turn with tools", {"messages": [Q.USER], "tools": [Q.WEATHER, Q.TIME]}, {}, True),
    ("identity turn with tools and system", {"messages": [{"role": "system", "content": "Be brief."}, Q.USER],
                                             "tools": [Q.WEATHER, Q.TIME]}, {}, True),
    ("identity turn with thinking off", {"messages": [Q.USER], "enable_thinking": False}, {"enable_thinking": False}, True),
    ("identity turn with tool turns", {"messages": Q.TOOL_TURN, "tools": [Q.WEATHER, Q.TIME]}, {}, True),
    ("identity turn without a generation prompt", {"messages": [{"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi"}]}, {}, False),
    ("effort xhigh is the default", {"messages": [Q.USER], "reasoning_effort": "xhigh"}, {"reasoning_effort": "xhigh"}, True),
    ("effort high", {"messages": [Q.USER], "reasoning_effort": "high"}, {"reasoning_effort": "high"}, True),
    ("effort medium is instructed as high", {"messages": [Q.USER], "reasoning_effort": "medium"},
     {"reasoning_effort": "medium"}, True),
    ("effort low", {"messages": [Q.USER], "reasoning_effort": "low"}, {"reasoning_effort": "low"}, True),
    ("effort none", {"messages": [Q.USER], "reasoning_effort": "none"}, {"reasoning_effort": "off"}, True),
    ("effort max", {"messages": [Q.USER], "reasoning_effort": "max"}, {"reasoning_effort": "xhigh"}, True),
]


def agnes_kwargs(name, kwargs):
    """Qwen4's reference kwargs as Agnes's encoder takes them: only the medium tier differs (Qwen4 has none)."""
    if name == "effort medium":
        return {**kwargs, "reasoning_effort": "medium"}
    return kwargs


def load(ref_dir):
    spec = importlib.util.spec_from_file_location("encoding_agnes_moe", Path(ref_dir) / "encoding_agnes_moe.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["encoding_agnes_moe"] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    ref = load(sys.argv[1])
    out_path = Path(sys.argv[2] if len(sys.argv) > 2 else Path(__file__).resolve().parents[1] / "serve/tests/fixtures/agnes_golden.json")
    render, seen = [], set()
    cases = [(name, req, agnes_kwargs(name, kw), gen) for name, req, kw, gen in Q.RENDER]
    cases += [c for c in AGNES_EXTRA if c[0] not in {x[0] for x in cases}]
    for name, req, kwargs, gen in cases:
        if name in seen:
            continue
        seen.add(name)
        segments = ref.AgnesMoeChatEncoder(Q.Tok()).encode(req["messages"], req.get("tools"), add_generation_prompt=gen, **kwargs)
        render.append({"name": name, "request": req, "reference_kwargs": kwargs, "generation_prompt": gen,
                       "segments": [[s.text, s.allow_special] for s in segments]})
    parse = []
    for name, text, thinking in Q.PARSE:
        try:
            r = ref.parse_assistant_response_ids(Q.ids_of(("<think>" if thinking else "") + text), Q.Tok())
            parsed = {"reasoning_content": r["reasoning_content"], "content": r["content"], "tool_calls": r["tool_calls"]}
        except ValueError as e:
            parsed = {"error": str(e)}
        parse.append({"name": name, "text": text, "thinking": thinking, "tools": Q.PARSE_TOOLS, "reference": parsed})
    out = {"generated_by": "Agnes-3.1-Flash encoding_agnes_moe.py (AgnesMoeChatEncoder.encode, parse_assistant_response_ids), tools/agnes_golden.py",
           "render": render, "parse": parse}
    out_path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(render)} render cases, {len(parse)} parse cases -> {out_path}")


if __name__ == "__main__":
    main()
