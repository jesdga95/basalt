"""Muse Glimmer's render against transformers' apply_chat_template: the date line, fixed or the day's."""
from __future__ import annotations

import unittest
from datetime import datetime
from pathlib import Path

from serve.models.museglimmer import MuseGlimmer

TEMPLATE = (Path(__file__).resolve().parent / "fixtures" / "museglimmer_chat_template.jinja").read_text(encoding="utf-8")
# transformers' apply_chat_template(messages, add_generation_prompt=True, current_date="2026-01-02")
HF = '<|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\nCurrent date: 2026-01-02.\n\nReasoning strength: 512.\n\nUse the appropriate recipient for each message:\n\n- "self": private reasoning and tool planning.\n- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user\'s reply; do not use for pre-tool updates or partial responses.\n\n# Valid recipients: "self", "commentary", "user".<|eot|><|start|>user<|message|>hi<|eot|><|start|>assistant'


class DateLine(unittest.TestCase):
    def render(self, **kwargs):
        return MuseGlimmer().template(TEMPLATE).render([{"role": "user", "content": "hi"}], **kwargs)

    def test_a_named_date_renders_as_transformers_does(self):
        self.assertEqual(self.render(current_date="2026-01-02"), HF)

    def test_without_one_the_day_is_written(self):
        self.assertEqual(self.render(), HF.replace("2026-01-02", datetime.now().strftime("%Y-%m-%d")))


if __name__ == "__main__":
    unittest.main()
