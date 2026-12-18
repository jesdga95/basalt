"""Phase tagging: a message item says whether its round is commentary or the final answer."""
from types import SimpleNamespace as NS

from serve.api.responses import Assembler

TOOLS = {"tools": [{"type": "function", "name": "get_weather", "parameters": {}}]}

def _assembler():
    return Assembler(TOOLS, "m", 0, {}, False)

def _call(cid, args=None):
    return NS(id=cid, name="get_weather", arguments=args if args is not None else {})

def test_a_tool_round_tags_commentary_and_final_answer():
    a = _assembler()
    ev = a.start()
    ev += a.feed(NS(kind="content", text="Let me check"))
    ev += a.feed(NS(kind="tool_start", call=_call("c1")))
    ev += a.feed(NS(kind="tool_args", text="city", call=_call("c1")))
    ev += a.feed(NS(kind="tool_call", call=_call("c1", {"city": "A"})))
    ev += a.feed(NS(kind="content", text="It is 20 degrees"))
    ev += a.finish({"completion_tokens": 10, "prompt_tokens": 5})
    want = [("message", "commentary"), ("function_call", None), ("message", "final_answer")]
    assert [(o["type"], o.get("phase")) for o in a.response["output"]] == want
    done = [(e["item"]["type"], e["item"].get("phase")) for e in ev if e["type"] == "response.output_item.done"]
    assert done == want

def test_a_text_only_round_is_the_final_answer():
    a = Assembler({}, "m", 0, {}, False)
    a.start() + a.feed(NS(kind="content", text="Done")) + a.finish({"completion_tokens": 3})
    assert [(o["type"], o.get("phase")) for o in a.response["output"]] == [("message", "final_answer")]

def test_reasoning_and_an_unfinished_call_carry_no_phase():
    a = _assembler()
    a.start() + a.feed(NS(kind="reasoning", text="hmm")) + a.feed(NS(kind="content", text="checking"))
    a.feed(NS(kind="tool_start", call=_call("c2")))
    a.finish({"completion_tokens": 5})
    assert [(o["type"], o.get("phase")) for o in a.response["output"]] == [
        ("reasoning", None), ("message", "commentary"), ("function_call", None)]
    assert a.response["status"] == "incomplete"
