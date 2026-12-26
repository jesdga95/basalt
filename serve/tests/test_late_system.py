"""A system or developer message after the first turn. Where the model's template takes a system message only first, the
server sends a later one as a user turn in its place, and the prompt before it is unchanged; where the template takes a
system turn anywhere (Muse Glimmer, Mistral 5), it stays one."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.api.responses import input_messages  # noqa: E402
from serve.frontend import ChatTemplate, TemplateRequestError, anthropic_to_messages, openai_to_messages  # noqa: E402
from serve.models.mistral5 import Mistral5  # noqa: E402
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


class SystemPromptAnywhere(unittest.TestCase):
    """Mistral 5's instruct tokenizer writes a system prompt wherever the conversation holds one, so a later one keeps its
    role. Left a user message, it was one turn with the user's own message beside it."""
    HEAD = "<s>[SYSTEM_PROMPT]S1[/SYSTEM_PROMPT]"
    SETTINGS = '[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]'
    S1, S2 = {"role": "system", "content": "S1"}, {"role": "system", "content": "S2"}

    def setUp(self):
        self.dialect = Mistral5()

    def prompt(self, *messages):
        messages, tools, kw = openai_to_messages({"messages": list(messages)}, self.dialect.late_system)
        return self.dialect.template("").render(messages, tools, **kw)

    def test_where_the_instruct_tokenizer_takes_one(self):
        # each prompt is mistral_common 1.13.1's for the same messages
        user = lambda text: {"role": "user", "content": text}
        later = "[SYSTEM_PROMPT]S2[/SYSTEM_PROMPT]"
        self.assertEqual(self.prompt(self.S1, self.S2, user("hi")), self.HEAD + later + self.SETTINGS + "[INST]hi[/INST]")
        self.assertEqual(self.prompt(self.S1, user("u1"), self.S2, user("u2")),
                         self.HEAD + self.SETTINGS + "[INST]u1[/INST]" + later + "[INST]u2[/INST]")
        self.assertEqual(self.prompt(self.S1, user("q"), self.S2), self.HEAD + self.SETTINGS + "[INST]q[/INST]" + later)

    def test_without_a_user_message_the_later_one_is_the_turn(self):
        # the tools and the settings are written ahead of the first user turn, so there has to be one
        tools = [{"name": "f", "description": "d", "parameters": {}}]
        prompt = self.dialect.template("").render([self.S1, self.S2], tools, reasoning_effort="low")
        self.assertIn("[AVAILABLE_TOOLS]", prompt)
        self.assertTrue(prompt.endswith('[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]S2[/INST]'), prompt)

    def test_after_a_reply_or_a_result(self):
        # the instruct tokenizer refuses a system message at both: after a reply it stays one, after a result it is the user's
        tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}}]
        call = {"role": "assistant", "content": None, "tool_calls": [{"id": "a", "type": "function", "function": {"name": "f", "arguments": "{}"}}]}
        turns = [self.S1, {"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"},
                 {"role": "developer", "content": "S2"}, {"role": "user", "content": "q"}]
        self.assertTrue(self.prompt(*turns).endswith("[INST]hi[/INST]yo</s>[SYSTEM_PROMPT]S2[/SYSTEM_PROMPT][INST]q[/INST]"))
        turns = [self.S1, {"role": "user", "content": "hi"}, call, {"role": "tool", "tool_call_id": "a", "content": "R"}, self.S2]
        result = "[TOOL_CALLS]f[ARGS]{}</s>[TOOL_RESULTS]R[/TOOL_RESULTS]"
        s3, q = {"role": "system", "content": "S3"}, {"role": "user", "content": "q"}
        later = "[SYSTEM_PROMPT]S3[/SYSTEM_PROMPT]"
        for after, end in (([], "[INST]S2[/INST]"), ([s3], "[INST]S2[/INST]" + later), ([q], "[INST]S2\n\nq[/INST]"),
                           ([{"role": "assistant", "content": "yo"}, s3, q], "[INST]S2[/INST]yo</s>" + later + "[INST]q[/INST]")):
            messages = openai_to_messages({"messages": turns + after, "tools": tools}, self.dialect.late_system)[0]
            prompt = self.dialect.template("").render(messages, [t["function"] for t in tools])
            self.assertTrue(prompt.endswith(result + end), prompt)
        # the first message is no later one, also when the last is a result
        self.assertTrue(self.dialect.template("").render(turns[:-1]).startswith(self.HEAD))
        call["reasoning_content"] = "T"     # it is no new turn of the user's: the reasoning before it stays
        self.assertIn("[THINK]T[/THINK]", self.dialect.template("").render(turns, preserve_thinking=False))

    def test_the_other_apis_keep_the_role_too(self):
        turns = [{"role": "user", "content": "u1"}, self.S2, {"role": "user", "content": "u2"}]
        for messages in (anthropic_to_messages({"system": "S1", "messages": turns}, late_system=self.dialect.late_system)[0],
                         input_messages({"instructions": "S1", "input": turns}, self.dialect.late_system)):
            self.assertEqual([m["role"] for m in messages], ["system", "user", "system", "user"])


if __name__ == "__main__":
    unittest.main()
