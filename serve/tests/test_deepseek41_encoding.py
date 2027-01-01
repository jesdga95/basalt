"""DeepSeek prompt rendering across tool continuations and context boundaries."""
import copy
import unittest
from unittest.mock import patch

from serve.models import deepseek41_encoding as enc


class ToolHistory(unittest.TestCase):
    def test_turn_boundary_is_not_rescanned_for_each_result(self):
        history = [{"role": "user", "content": "start"}]
        for i in range(32):
            history.extend([{"role": "assistant", "content": str(i), "reasoning_content": "plan"},
                            {"role": "tool", "content": "result"}])
        for mode, drop in [("thinking", True), ("thinking", False), ("chat", True)]:
            with self.subTest(mode=mode, drop=drop):
                with patch.object(enc, "find_last_user_index", wraps=enc.find_last_user_index) as find:
                    prompt = enc.encode_messages(history, mode, drop_thinking=drop)
                if mode == "thinking" and drop:
                    self.assertLessEqual(find.call_count, 3)  # history, context and filtered history
                else:
                    find.assert_not_called()
                self.assertEqual(prompt.count("plan"), 32 if mode == "thinking" else 0)
                self.assertEqual(prompt.count("result</tool_result>"), 32)

    def test_render_uses_filtered_context_and_mid_system_boundary(self):
        context = [{"role": "user", "content": "first"}]
        messages = [{"role": "assistant", "content": "old", "reasoning_content": "omit"},
                    {"role": "system", "content": "next"},
                    {"role": "assistant", "content": "new", "reasoning_content": "retain"},
                    {"role": "tool", "content": "result"}]
        full = enc.merge_tool_messages(context + messages)
        expected = "".join(enc.render_message(i, full, "thinking") for i in range(1, len(full)))
        self.assertIn("retain", expected)
        self.assertNotIn("omit", expected)
        self.assertEqual(enc.encode_messages(messages, "thinking", context=context), expected)

    def test_repeated_encoding_keeps_caller_blocks_and_media_independent(self):
        image = {"type": "image", "source": {"type": "base64", "data": "abc"}}
        messages = [{"role": "user", "content": [{"type": "text", "text": "start"}]},
                    {"role": "tool", "content": [image]}]
        original = copy.deepcopy(messages)
        prompt, media = enc.encode_messages(messages, "chat", return_multi_modal_data=True)
        media["images"][0]["source"]["data"] = "changed"
        self.assertEqual(messages, original)
        self.assertEqual(enc.encode_messages(messages, "chat"), prompt)
        _, images = enc.process_image_messages([messages[1]])
        images[0]["source"]["data"] = "changed"
        self.assertEqual(messages, original)
