"""The Hy-MT3 dialect: the release's chat template rendered with the server's Jinja settings, and the reply read as the answer
when the prompt closes its thinking. Text only: no engine, no pack."""
import unittest
from pathlib import Path

from serve.models import dialect_for
from serve.models.hyv3 import HyMT3
from serve.prompt import PromptText

FIXTURES = Path(__file__).resolve().parent / "fixtures"
TEMPLATE = (FIXTURES / "hyv3_chat_template.jinja").read_text(encoding="utf-8")
ASK = "Translate the following text into Italian. Note that you should **only output the translated result without any additional explanation**:\n\nGood morning."


def render(messages, **kwargs):
    return HyMT3().template(TEMPLATE).render(messages, tools=None, add_generation_prompt=True, **kwargs)


def parse(text, prompt_closed=True):
    d = HyMT3()
    p = d.parser_for_prompt(PromptText(None, "x</think>" if prompt_closed else "x<think>"), None, True, None)
    events = p.feed(text) + p.finish()
    return ("".join(e.text for e in events if e.kind == "reasoning"), "".join(e.text for e in events if e.kind == "content"))


class Registry(unittest.TestCase):
    def test_both_architecture_names_select_it(self):
        for arch in ("hyv3", "hy_v3"):
            self.assertIsInstance(dialect_for(arch), HyMT3)


class Template(unittest.TestCase):
    def test_a_translation_request_is_a_user_turn_then_the_assistant_with_an_empty_think(self):
        out = render([{"role": "user", "content": ASK}])
        self.assertTrue(out.startswith("<｜hy_begin▁of▁sentence｜>"))
        self.assertIn("<｜hy_User｜>" + ASK, out)
        self.assertTrue(out.endswith("<｜hy_Assistant｜><think></think>"))

    def test_the_system_text_comes_before_the_user_turn(self):
        out = render([{"role": "system", "content": "Be literal."}, {"role": "user", "content": "Hi"}])
        self.assertLess(out.index("Be literal."), out.index("<｜hy_User｜>"))


class Reply(unittest.TestCase):
    def test_a_reply_after_a_closed_think_is_the_answer(self):
        self.assertEqual(parse("Buongiorno."), ("", "Buongiorno."))

    def test_a_prompt_that_leaves_the_think_open_makes_the_start_reasoning(self):
        reasoning, content = parse("It means good morning.</think>Buongiorno.", prompt_closed=False)
        self.assertEqual(reasoning, "It means good morning.")
        self.assertEqual(content, "Buongiorno.")


if __name__ == "__main__":
    unittest.main()
