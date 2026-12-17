"""Check the server and native BPE against mistral-common >= 2.0.0rc1, using only the source tekken.json.

python tests/models/nemochonk/tekken_parity.py <tokenizer_test binary> <checkpoint directory>
"""
import random
import sys
import tempfile
from pathlib import Path

from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "tools/convert"), str(ROOT / "tests/program")]
import checkpoint_nemochonk as ck  # noqa: E402
from tokenizer_parity import load_reference, run_cases  # noqa: E402
from serve import frontend  # noqa: E402
from serve.models import dialect_for  # noqa: E402


def requests():
    user = {"role": "user", "content": "Grüße, wie geht es dir?"}
    tools = [{"type": "function", "function": {"name": "weather", "description": "Forecast", "parameters": {
        "type": "object", "properties": {"city": {"type": "string"}}}}}]
    calls = [{"id": f"Jx123456{i}", "type": "function", "function": {"name": "weather", "arguments": args}}
             for i, args in enumerate(('{"city":"Köln"}', '{"city":"Berlin"}'))]
    for level in (None, "low", "high", "max"):
        for messages in (
            [user], [{"role": "system", "content": "Du bist Kaeru."}, user],
            [user, {"role": "assistant", "content": "Es geht mir gut.", "reasoning_content": "ok"},
             {"role": "user", "content": "Danke."}],
            [user, {"role": "user", "content": "Noch da?"}],
            [{"role": "user", "content": "Erkläre [THINK] und [/INST], dann <s>."}],
            [{"role": "user", "content": [{"type": "text", "text": "abc"}, {"type": "text", "text": "def"}]}],
            [{"role": "system", "content": "First"}, {"role": "system", "content": "Second"}, user],
            [user, {"role": "assistant", "content": "[THINK]a[/THINK]b"}, {"role": "user", "content": "z"}],
        ):
            yield {"messages": messages, "reasoning_effort": level}
        yield {"messages": [user], "tools": tools, "reasoning_effort": level}
        for count in (1, 2):
            assistant = {"role": "assistant", "content": "Moment.", "reasoning_content": "ok",
                         "tool_calls": calls[:count]}
            results = [{"role": "tool", "tool_call_id": c["id"], "content": '{"warm":true}'} for c in calls[:count]]
            yield {"messages": [user, assistant, *results], "tools": tools, "reasoning_effort": level}


def cases(checkpoint, tokenizer):
    oracle = MistralTokenizer.from_file(str(checkpoint / "tekken.json"))
    tekken = oracle.instruct_tokenizer.tokenizer
    dialect = dialect_for("nemochonk")
    template = dialect.template("")
    for i, req in enumerate(requests()):
        want = oracle.encode_chat_completion(ChatCompletionRequest.from_openai(**req)).tokens
        messages, tools, kwargs = frontend.openai_to_messages(req, multiple_system=dialect.multiple_system)
        prompt, plain, cuts = template.render_spans(messages, tools, **kwargs)
        if tokenizer.encode(prompt, parse_special=True, plain=plain, cuts=cuts) != want:
            raise AssertionError(f"server tokenizer mismatch in chat {i}")
        yield f"chat{i}", prompt, True, plain, cuts, want
    rng = random.Random(9217)
    chars = "ǎẞÄüÖßôĲ×Ä'ť̆ ıI't1234567!@#$%^/()\n\n \r\tĒľम୦１２３🔥🙋😀你好世界あア가🎭👋  𑻰🇫🇷👾ÅBβCçςℹ️؍وا "
    for i in range(1400):
        text = "".join(rng.choices(chars, k=rng.randrange(1, 270)))
        want = tekken.encode(text, bos=False, eos=False)
        if tokenizer.encode(text, parse_special=False) != want:
            raise AssertionError(f"server tokenizer mismatch in multilingual text {i}")
        yield f"text{i}", text, False, [], [], want
    for i in range(1000):
        yield f"special{i}", tekken.id_to_piece(i), True, [], [], [i]


if __name__ == "__main__":
    exe, source = sys.argv[1], Path(sys.argv[2])
    with tempfile.TemporaryDirectory() as temp:
        ck.tokenizer.extract_metadata(ck.vocabulary(source), temp)
        tables = Path(temp) / "tokenizer"
        sys.exit(run_cases(exe, tables, cases(source, load_reference(tables))))
