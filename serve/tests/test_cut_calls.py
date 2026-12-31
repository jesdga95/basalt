"""A streamed tool call that never gets its end, in every dialect: cut off, or dropped for text that has no place in it.
Clients run a call whose arguments parse, whatever the finish reason says, so arguments that parse must be the whole
call's."""
import json
import unittest

from serve.models.deepseek41 import CALLS_END, CALLS_START, INVOKE_END, INVOKE_START, PARAM_END, PARAM_START, DeepSeek41
from serve.models.ernie55 import Ernie55
from serve.models.gemma4 import Gemma4
from serve.models.glm5next import Glm5Next
from serve.models.hy4flash import OFFICIAL_SUFFIX, Hy4Flash, Tags
from serve.models.inkling2 import END, HEADER, TOOL_JSON, Inkling2
from serve.models.mistral5 import Mistral5
from serve.models.museglimmer import MuseGlimmer
from serve.models.qwen import Qwen
from serve.models.qwen4 import Qwen4
from serve.models.xing41 import Xing41
from serve.tests.test_reasoning_effort import concrete_dialects

ARGS = {"path": "a.txt", "text": 'one "two"\nthree', "mode": 420, "tags": ["x", {"y": None}]}
TOOLS = [{"name": "write", "parameters": {"type": "object", "properties": {
    "path": {"type": "string"}, "text": {"type": "string"}, "mode": {"type": "integer"}, "tags": {"type": "array"}}}}]


def params(form):
    """Every argument in a dialect's own form: {k} its name, {v} its value, {s} whether it is a string."""
    return "".join(form.format(k=k, v=v if isinstance(v, str) else json.dumps(v), s=str(isinstance(v, str)).lower())
                   for k, v in ARGS.items())


def whole_calls():
    """(dialect, a reply that is one whole call to write(**ARGS)) for every dialect."""
    hy4flash, t = Hy4Flash(), Tags(OFFICIAL_SUFFIX)
    hy4flash.tags = t
    qwen = "<tool_call>\n<function=write>\n" + params("<parameter={k}>\n{v}\n</parameter>\n") + "</function>\n</tool_call>"
    for dialect, reply in (
        (MuseGlimmer(), ' to=write<|message|><atem:function_calls>\n<atem:invoke name="write">\n'
                        + params('<atem:parameter name="{k}">{v}</atem:parameter>\n')
                        + "</atem:invoke>\n</atem:function_calls>"),
        (DeepSeek41(), f'{CALLS_START}\n{INVOKE_START} name="write">\n'
                       + params(PARAM_START + ' name="{k}" string="{s}">{v}' + PARAM_END + "\n")
                       + f"{INVOKE_END}\n{CALLS_END}"),
        (hy4flash, t.calls + t.call + "write" + params(t.key + "{k}" + t.key_end + t.value + "{v}" + t.value_end)
                   + t.call_end + t.calls_end),
        (Glm5Next(), "<tool_call>write" + params("<arg_key>{k}</arg_key><arg_value>{v}</arg_value>") + "</tool_call>"),
        (Gemma4(), '<|tool_call>call:write{path:<|"|>a.txt<|"|>,text:<|"|>one "two"\nthree<|"|>,mode:420,'
                   'tags:[<|"|>x<|"|>,{y:null}]}<tool_call|>'),
        (Ernie55(), '<ernie:tool_call>\n<invoke name="write">\n' + params('<parameter name="{k}">{v}</parameter>\n')
                    + "</invoke>\n</ernie:tool_call>"),
        (Inkling2(), HEADER + "write" + TOOL_JSON + json.dumps({"name": "write", "args": ARGS}) + END),
        (Mistral5(), "[TOOL_CALLS]write[ARGS]" + json.dumps(ARGS)),
        (Qwen(), qwen),
        (Qwen4(), qwen),
        (Xing41(), "<tool_call>write" + params("<param_key>{k}</param_key><param_value>{v}</param_value>")
                   + "</tool_call>"),
    ):
        for tag in dialect.marked_controls:         # the control tokens its parser reads by id
            reply = reply.replace(tag, dialect.control_mark(tag))
        yield dialect, reply


def read(dialect, reply, *, capped=False):
    """(the arguments of the calls the reply made, what the streamed arguments of the others parse to)."""
    parser = dialect.parser(False, TOOLS)
    events = parser.feed(reply)
    # A cut just after a recipient header differs from a naturally empty tool message.
    events += parser.finish(capped=True) if capped and dialect.capped_finish else parser.finish()
    calls = {e.call.id: e.call.arguments for e in events if e.kind == "tool_call"}
    try:
        rest = json.loads("".join(e.text for e in events if e.kind == "tool_args" and e.call.id not in calls))
    except ValueError:
        rest = None
    return list(calls.values()), rest


class CutCalls(unittest.TestCase):
    def test_every_dialect_is_here(self):
        self.assertEqual({type(dialect) for dialect, _ in whole_calls()}, concrete_dialects())

    def test_arguments_that_parse_are_the_whole_call_s(self):
        for dialect, reply in whole_calls():
            for n in range(1, len(reply) + 1):
                with self.subTest(dialect=type(dialect).__name__, cut_after=reply[max(0, n - 30):n]):
                    self.assertIn(read(dialect, reply[:n], capped=n < len(reply)),
                                  (([], None), ([], ARGS), ([ARGS], None)))
                with self.subTest(dialect=type(dialect).__name__, stray_text_after=reply[max(0, n - 30):n]):
                    self.assertIn(read(dialect, reply[:n] + "oops" + reply[n:])[1], (None, ARGS))
            self.assertEqual(read(dialect, reply), ([ARGS], None), type(dialect).__name__)


if __name__ == "__main__":
    unittest.main()
