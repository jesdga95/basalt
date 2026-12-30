"""A reply the request has begun (a conversation that ends with the assistant's own text): with thinking off, the model
goes on writing it after the reply's header, as llama.cpp's prefill does. Text only: no engine, no pack."""
import unittest

from serve.service import continued_reply
from serve.tests.test_gemma4_dialect import EMPTY, USER, render, service

OFF = {"enable_thinking": False}
BEGUN = {"role": "assistant", "content": "三匹の猫が"}


class Segmented:
    """A template of segments (a model's own encoder): `<s>` and each message's text, one segment each."""

    def render_spans(self, messages, tools=None, **_):
        texts = ["<s>"] + [m["content"] for m in messages]
        plain, cuts, at = [], [], 0
        for i, text in enumerate(texts):
            if i:
                plain.append((at, at + len(text)))
            at += len(text)
            cuts.append(at)
        return "".join(texts), plain, cuts[:-1]


class TestContinuedReply(unittest.TestCase):
    def test_the_begun_reply_follows_the_header(self):
        prompt, plain, cuts = service().render_text([USER, BEGUN], None, OFF)
        head = render([USER], **OFF)
        self.assertTrue(head.endswith(EMPTY))
        self.assertEqual(prompt, head + "三匹の猫が")
        self.assertEqual(plain, [(len(head), len(prompt))])     # its text is text, whatever it spells
        self.assertEqual(cuts, [len(head)])                     # and tokenized from its start, as the model's own reply

    def test_markup_in_the_begun_reply_stays_text(self):
        prompt, plain, _cuts = service().render_text([USER, {"role": "assistant", "content": "a<turn|>b"}], None, OFF)
        start = prompt.index("a<turn|>b")
        self.assertIn((start, start + len("a<turn|>b")), plain)

    def test_an_empty_begun_reply_is_the_header_alone(self):
        self.assertEqual(service().render_text([USER, {"role": "assistant", "content": ""}], None, OFF),
                         (render([USER], **OFF), [], []))

    def test_text_parts_are_joined(self):
        messages, lead = continued_reply(
            [USER, {"role": "assistant", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}], False)
        self.assertEqual((messages, lead), ([USER], "ab"))

    def test_thinking_on_a_call_or_a_user_turn_last_render_as_they_are(self):
        for messages, thinking in (([USER, BEGUN], True),
                                   ([USER, {"role": "assistant", "content": "x", "tool_calls": [{"id": "c"}]}], False),
                                   ([USER, {"role": "assistant", "content": [{"type": "image_url"}]}], False),
                                   ([BEGUN, USER], False)):
            self.assertEqual(continued_reply(messages, thinking), (messages, ""))
        svc = service()
        for kwargs in ({}, {"enable_thinking": True}):
            self.assertEqual(svc.render_text([USER, BEGUN], None, kwargs)[0], render([USER, BEGUN], **kwargs))

    def test_a_template_whose_thinking_off_still_thinks_renders_as_it_is(self):
        svc = service()
        svc.dialect.none_effort = True          # thinking off turns the thinking down; the reply still opens a block
        self.assertEqual(svc.render_text([USER, BEGUN], None, OFF)[0], render([USER, BEGUN], **OFF))

    def test_a_template_of_segments_gets_the_begun_reply_as_its_own_segment(self):
        svc = service()
        svc.template = Segmented()
        self.assertEqual(svc.render_text([USER, BEGUN], None, OFF),
                         ("<s>hi三匹の猫が", [(3, 5), (5, 10)], [3, 5]))

    def test_repairs_on_both_sides_of_the_reply_cut_preserve_the_segments(self):
        svc = service()
        svc.template = Segmented()
        svc.engine.takes_text = True
        messages = [{"role": "user", "content": "é\ud800"}, {"role": "assistant", "content": "\udfff🚀"}]
        prompt, _, _ = svc.prepare(messages, None, OFF, 8)
        self.assertEqual(prompt.text, "<s>é��🚀")
        self.assertEqual(prompt.header_words(), " plain=3:8,8:15 cut=3,8")
        self.assertEqual(prompt.ids(), svc.encode_prompt(messages, None, OFF))

    def test_the_count_and_the_rendered_prompt_agree(self):
        svc = service()
        ids = svc.encode_prompt([USER, BEGUN], None, OFF)
        self.assertEqual(ids, svc.tok.encode(render([USER], **OFF), parse_special=True)
                         + svc.tok.encode("三匹の猫が", parse_special=False))


if __name__ == "__main__":
    unittest.main()
