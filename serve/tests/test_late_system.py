"""A system or developer message after the first turn. Where the model's template takes a system message only first, the
server sends a later one as a user turn in its place, and the prompt before it is unchanged; where the template takes a
system turn anywhere (Muse Glimmer), it stays one."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.api.responses import input_messages  # noqa: E402
from serve.frontend import ChatTemplate, TemplateRequestError, anthropic_to_messages, openai_to_messages  # noqa: E402
from serve.models.museglimmer import MuseGlimmer  # noqa: E402

TEMPLATE = ChatTemplate.from_file(Path(__file__).resolve().parents[1] / "chat_template.jinja")
MUSE = Path(__file__).resolve().parent / "fixtures" / "museglimmer_chat_template.jinja"
HISTORY = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "What is 2+2?"},
           {"role": "assistant", "content": "4"}]
LATE = {"role": "developer", "content": "Start every answer with OK."}


class LateSystem(unittest.TestCase):
    def test_the_template_refuses_a_late_system_message(self):
        with self.assertRaises(TemplateRequestError):
            TEMPLATE.render(HISTORY + [{"role": "system", "content": "x"}, {"role": "user", "content": "3+3?"}])

    def test_chat_sends_it_as_a_user_turn_in_place(self):
        messages, tools, kw = openai_to_messages({"messages": HISTORY + [LATE, {"role": "user", "content": "3+3?"}]})
        self.assertEqual([m["role"] for m in messages], ["system", "user", "assistant", "user", "user"])
        self.assertEqual(messages[3]["content"], LATE["content"])
        before = TEMPLATE.render(openai_to_messages({"messages": HISTORY})[0], add_generation_prompt=False)
        prompt = TEMPLATE.render(messages, tools, **kw)
        self.assertTrue(prompt.startswith(before))
        self.assertIn("<|im_start|>user\nStart every answer with OK.<|im_end|>\n<|im_start|>user\n3+3?", prompt)

    def test_responses_sends_it_as_a_user_turn_in_place(self):
        msgs = input_messages({"instructions": "Be brief.", "input": [
            {"role": "user", "content": "What is 2+2?"}, {"role": "assistant", "content": "4"}, LATE,
            {"role": "user", "content": "3+3?"}]})
        self.assertEqual([m["role"] for m in msgs], ["system", "user", "assistant", "user", "user"])
        self.assertEqual(msgs[3]["content"], LATE["content"])


class SystemTurnAnywhere(unittest.TestCase):
    """Muse Glimmer's template writes a system turn wherever the conversation holds one, so a later one keeps its role."""
    LATER = "<|eot|><|start|>system<|message|>Start every answer with OK.<|eot|><|start|>user<|message|>3+3?<|eot|>"

    def setUp(self):
        self.dialect = MuseGlimmer()
        self.template = self.dialect.template(MUSE.read_text(encoding="utf-8"))

    def prompt(self, messages):
        return self.template.render(messages, current_date="2026-01-02")

    def test_every_api_keeps_the_role(self):
        turns = [*HISTORY[1:], LATE, {"role": "user", "content": "3+3?"}]
        for messages in (openai_to_messages({"messages": [HISTORY[0], *turns]}, self.dialect.late_system)[0],
                         anthropic_to_messages({"system": "Be brief.", "messages": [dict(m, role="system") if m is LATE else m for m in turns]},
                                               late_system=self.dialect.late_system)[0],
                         input_messages({"instructions": "Be brief.", "input": turns}, self.dialect.late_system)):
            self.assertEqual([m["role"] for m in messages], ["system", "user", "assistant", "system", "user"])
            self.assertIn(self.LATER, self.prompt(messages))

    def test_a_second_system_message_at_the_start_is_a_system_turn(self):
        messages = openai_to_messages({"messages": [HISTORY[0], LATE, HISTORY[1]]}, self.dialect.late_system)[0]
        self.assertIn("<|eot|><|start|>system<|message|>Start every answer with OK.<|eot|><|start|>user<|message|>What is 2+2?",
                      self.prompt(messages))

    def test_one_that_holds_a_picture_is_the_users(self):
        # the server refuses a picture in the system prompt, and took one in a later system message
        late = {"role": "system", "content": [{"type": "text", "text": "The screen now:"},
                                              {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}]}
        messages = openai_to_messages({"messages": [*HISTORY, late]}, self.dialect.late_system)[0]
        self.assertEqual([m["role"] for m in messages], ["system", "user", "assistant", "user"])


if __name__ == "__main__":
    unittest.main()
