"""A reply the request has begun (a conversation that ends with the assistant's own text): with thinking off, the model
goes on writing it after the reply's header, as llama.cpp's prefill does. Text only: no engine, no pack."""
import unittest

from serve.service import continued_reply
from serve.tests.test_gemma4_dialect import EMPTY, USER, render, service

OFF = {"enable_thinking": False}
BEGUN = {"role": "assistant", "content": "三匹の猫が"}


class TestContinuedReply(unittest.TestCase):
    def test_the_begun_reply_follows_the_header(self):
        prompt, plain = service().render_text([USER, BEGUN], None, OFF)
        head = render([USER], **OFF)
        self.assertTrue(head.endswith(EMPTY))
        self.assertEqual(prompt, head + "三匹の猫が")
        self.assertEqual(plain, [(len(head), len(prompt))])     # its text is text, whatever it spells

    def test_markup_in_the_begun_reply_stays_text(self):
        prompt, plain = service().render_text([USER, {"role": "assistant", "content": "a<turn|>b"}], None, OFF)
        start = prompt.index("a<turn|>b")
        self.assertIn((start, start + len("a<turn|>b")), plain)

    def test_an_empty_begun_reply_is_the_header_alone(self):
        prompt, _plain = service().render_text([USER, {"role": "assistant", "content": ""}], None, OFF)
        self.assertEqual(prompt, render([USER], **OFF))

    def test_text_parts_are_joined(self):
        messages, lead = continued_reply(
            [USER, {"role": "assistant", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}], OFF)
        self.assertEqual((messages, lead), ([USER], "ab"))

    def test_thinking_on_a_call_or_a_user_turn_last_render_as_they_are(self):
        for messages, kwargs in (([USER, BEGUN], {}),
                                 ([USER, BEGUN], {"enable_thinking": True}),
                                 ([USER, {"role": "assistant", "content": "x", "tool_calls": [{"id": "c"}]}], OFF),
                                 ([USER, {"role": "assistant", "content": [{"type": "image_url"}]}], OFF),
                                 ([BEGUN, USER], OFF)):
            self.assertEqual(continued_reply(messages, kwargs), (messages, ""))

    def test_the_count_and_the_rendered_prompt_agree(self):
        svc = service()
        ids = svc.encode_prompt([USER, BEGUN], None, OFF)
        self.assertEqual(ids, svc.tok.encode(render([USER], **OFF), parse_special=True)
                         + svc.tok.encode("三匹の猫が", parse_special=False))


if __name__ == "__main__":
    unittest.main()
