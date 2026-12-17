import unittest

from serve.models.minicpm5 import MiniCPM5


class MiniCPM5Tools(unittest.TestCase):
    def test_fragmented_calls(self):
        model = MiniCPM5()
        tools = [{"name": "run", "parameters": {"properties": {
            "code": {"type": "string"}, "count": {"type": "integer"}}}}]
        parser = model.parser(False, tools)
        text = ('<function name="run"><param name="code"><![CDATA[x < y & z\n]]></param>'
                '<param name="count">2</param></function><function name="ping"></function>')
        events = [event for ch in text for event in parser.feed(ch)] + parser.finish()
        self.assertEqual([(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"],
                         [("run", {"code": "x < y & z\n", "count": 2}), ("ping", {})])
        self.assertEqual(model.forced_opening("ping"), '<function name="ping">')

    def test_close_tag_in_cdata(self):
        tools = [{"name": "run", "parameters": {"properties": {"code": {"type": "string"}}}}]
        parser = MiniCPM5().parser(False, tools)
        text = '<function name="run"><param name="code"><![CDATA[print("</function>")]]></param></function>'
        events = [e for ch in text for e in parser.feed(ch)] + parser.finish()
        self.assertEqual([e.call.arguments for e in events if e.kind == "tool_call"],
                         [{"code": 'print("</function>")'}])


    def test_split_cdata_round_trip(self):
        model = MiniCPM5()
        tools = [{"name": "run", "parameters": {"properties": {"code": {"type": "string"}}}}]
        code = "]]>]]></param></function>\n<![CDATA[x]]>"
        template = model.template(
            '{% set param_value = messages[0].code %}{%- set val_str = param_value %}'
            '<function name="run"><param name="code"><![CDATA[{{ val_str }}]]></param></function>')
        text = template.render([{"code": code}])
        self.assertEqual(text.count("]]]]><![CDATA[>"), 3)
        parser = model.parser(False, tools)
        events = [e for ch in text for e in parser.feed(ch)] + parser.finish()
        self.assertEqual([e.call.arguments for e in events if e.kind == "tool_call"], [{"code": code}])

    def test_reject_ambiguous_cdata(self):
        tools = [{"name": "run", "parameters": {"properties": {"code": {"type": "string"}}}}]
        for payload in ("x]]><![CDATA[y", "x]]]]><![CDATA[y", "x]]><![CDATA[>y", "x]]>junk"):
            with self.subTest(payload=payload):
                parser = MiniCPM5().parser(False, tools)
                text = f'<function name="run"><param name="code"><![CDATA[{payload}]]></param></function>'
                events = [e for ch in text for e in parser.feed(ch)] + parser.finish()
                self.assertFalse(any(e.kind == "tool_call" for e in events))
                self.assertEqual("".join(e.text for e in events if e.kind == "content"), text)

    def test_json_framing(self):
        tools = [{"name": "run", "parameters": {"properties": {
            "code": {"type": "string"}, "data": {"type": "array"}}}}]
        for payload in (r'["\u003c/param>\u003c/function>"]', '<![CDATA[["</param></function>"]]]>'):
            with self.subTest(payload=payload):
                parser = MiniCPM5().parser(False, tools)
                text = ('<function name="run"><param name="code">v</param>'
                        f'<param name="data">{payload}</param></function>')
                events = [e for ch in text for e in parser.feed(ch)] + parser.finish()
                self.assertEqual([e.call.arguments for e in events if e.kind == "tool_call"],
                                 [{"code": "v", "data": ["</param></function>"]}])

    def test_reject_broken_json_framing(self):
        tools = [{"name": "run", "parameters": {"properties": {"data": {"type": "array"}}}}]
        for payload in ('["</param>"]', '["</function>"]', '["<tag>"]', '[]</param><param name="data">[]'):
            with self.subTest(payload=payload):
                parser = MiniCPM5().parser(False, tools)
                text = f'<function name="run"><param name="data">{payload}</param></function>'
                events = [e for ch in text for e in parser.feed(ch)] + parser.finish()
                self.assertFalse(any(e.kind == "tool_call" for e in events))
