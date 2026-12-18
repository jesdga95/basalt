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

    def test_typed_arguments(self):
        props = {"opt": {"type": ["string", "null"]}, "alt": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                 "fixed": {"type": "string", "const": "a&b"}, "flag": {"type": "boolean"}}
        parser = MiniCPM5().parser(False, [{"name": "run", "parameters": {"properties": props}}])
        text = ('<function name="run"><param name="opt">null</param><param name="alt">123</param>'
                '<param name="fixed"><![CDATA[a&b]]></param><param name="flag">false</param></function>')
        events = parser.feed(text) + parser.finish()
        self.assertEqual([e.call.arguments for e in events if e.kind == "tool_call"],
                         [{"opt": None, "alt": "123", "fixed": "a&b", "flag": False}])

        parser = MiniCPM5().parser(False, [{"name": "run", "parameters": {"properties": props}}])
        text = '<function name="run"><param name="opt"><![CDATA[null]]></param></function>'
        events = parser.feed(text) + parser.finish()
        self.assertEqual([e.call.arguments for e in events if e.kind == "tool_call"], [{"opt": "null"}])

    def test_referenced_and_additional_strings(self):
        ref = {"$ref": "#/$defs/text"}
        params = {"$defs": {"text": {"type": "string"}}, "properties": {"x": ref}, "additionalProperties": ref}
        parser = MiniCPM5().parser(False, [{"name": "run", "parameters": params}])
        text = '<function name="run"><param name="x">123</param><param name="y">false</param></function>'
        events = parser.feed(text) + parser.finish()
        self.assertEqual([e.call.arguments for e in events if e.kind == "tool_call"], [{"x": "123", "y": "false"}])

    def test_nullable_additional_strings(self):
        params = {"additionalProperties": {"type": ["string", "null"]}}
        parser = MiniCPM5().parser(False, [{"name": "run", "parameters": params}])
        text = '<function name="run"><param name="x">null</param><param name="y"><![CDATA[null]]></param></function>'
        events = parser.feed(text) + parser.finish()
        self.assertEqual([e.call.arguments for e in events if e.kind == "tool_call"], [{"x": None, "y": "null"}])

    def test_nullable_replay(self):
        template = MiniCPM5().template(
            "{% set param_value = messages[0].x %}{% if param_value is string %}"
            "{%- set val_str=param_value -%}{% else %}{% set val_str = param_value | tojson %}{% endif %}"
            "{%- if '<' in val_str %}<![CDATA[{{ val_str }}]]>{% else %}{{ val_str }}{% endif %}")
        self.assertEqual(template.render([{"x": "null"}]), "<![CDATA[null]]>")
        for value in ("a&b", "first\nsecond"):
            self.assertEqual(template.render([{"x": value}]), f"<![CDATA[{value}]]>")
        self.assertEqual(template.render([{"x": None}]), "null")
        self.assertEqual(template.render([{"x": ["]]>"]}]), '<![CDATA[["]]]]><![CDATA[>"]]]>')
        with self.assertRaisesRegex(ValueError, "cannot escape"):
            MiniCPM5().template("<![CDATA[{{ other }}]]>")

    def test_reject_invalid_scalars(self):
        for kind, value in (("integer", "true"), ("integer", "1.2"), ("number", "oops"), ("number", "NaN"),
                            ("boolean", "1"), ("boolean", "yes"), ("string", "x]]>"), ("string", "a&b"),
                            (["string", "null"], "a&b")):
            with self.subTest(kind=kind, value=value):
                tools = [{"name": "run", "parameters": {"properties": {"x": {"type": kind}}}}]
                parser = MiniCPM5().parser(False, tools)
                text = f'<function name="run"><param name="x">{value}</param></function>'
                events = parser.feed(text) + parser.finish()
                self.assertFalse(any(e.kind == "tool_call" for e in events))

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
            '{% set param_value = messages[0].code %}{%- set val_str = param_value -%}'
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
