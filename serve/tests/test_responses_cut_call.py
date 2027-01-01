import unittest

from serve.api.responses import Assembler
from serve.tests.test_museglimmer_dialect import CALLS, CALLS_END, EOM, EOT, MESSAGE, START, WEATHER, parse


class CutCall(unittest.TestCase):
    def test_a_call_cut_before_the_next_message_is_incomplete(self):
        head = (' to=get_weather' + MESSAGE + CALLS + '<atem:invoke name="get_weather">'
                '<atem:parameter name="city">Paris</atem:parameter>')
        for tail in ("stray</atem:invoke>" + CALLS_END + EOM, EOM):
            reply = head + tail + START + "assistant to=user" + MESSAGE + "Done." + EOT
            a = Assembler({"input": "hi"}, "basalt", 4, {}, False)
            for ev in parse(reply, None, WEATHER):
                a.feed(ev)
            items = a.response["output"]
            self.assertEqual([(i["type"], i["status"]) for i in items[:1]], [("function_call", "incomplete")], tail)
