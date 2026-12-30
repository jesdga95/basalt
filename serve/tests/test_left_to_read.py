"""The waiting line counts the tokens a prompt has left to read, as the engine says (LEFT), not its whole length."""
import json
import threading
import time
import unittest
import urllib.request

from serve.engine.process import ReadWaiter
from serve.tests.test_parallel import ParallelCase


class LeftToReadTest(ParallelCase):
    def test_an_answer_moves_a_waiting_prompt(self):
        self.start(3)
        e, key = self.engine, (self.engine.gen, 7)
        e.held_tokens = {key: None}
        e.wait_lens.append(ReadWaiter(10000, key=key))
        try:
            e._note_left(e.gen, "LEFT 8 9000")                  # another prompt's
            e._note_left(e.gen - 1, "LEFT 7 9000")              # an engine that is gone
            e._note_left(e.gen, "LEFT 7 x")
            self.assertEqual(e.wait_lens[0].left, 10000, "in full until the engine says")
            e._note_left(e.gen, "LEFT 7 9900")
            self.assertEqual(e.wait_lens[0].left, 100)
            self.assertEqual(e._held_of({"gen": e.gen, "handle": 7}), 9900)
        finally:
            e.wait_lens.clear()

    def test_reads_pass_only_within_the_reads_own_length(self):
        self.start(3)
        e = self.engine
        e.wait_lens.append(ReadWaiter(100))
        try:
            self.assertEqual(e._shorter_waiting(6000), 100)
            self.assertEqual(e._shorter_waiting(6000, e.PASS_MIN), 100)
            self.assertEqual(e._shorter_waiting(6000, e.PASS_MIN - 1), 0)
            self.assertEqual(e._shorter_waiting(199), 0, "not under half its length")
        finally:
            e.wait_lens.clear()

    def test_a_waiting_prompt_is_weighed_against_what_is_left_of_the_read(self):
        self.start(3)
        e = self.engine
        e.wait_lens.append(ReadWaiter(49408))
        try:
            for read, passes in ((0, True), (20000, True), (30000, False), (100000, False)):
                e.progress = (read, 121550)
                self.assertEqual(bool(e._shorter_waiting(e._unread(121550))), passes, read)
            e.progress = (100000, 121550)
            self.assertEqual(e._unread(25000), 21550)
            self.assertEqual(e._unread(7000), 7000, "never more than this admission reads")
            # a read that gave way and goes on from an earlier checkpoint: its client has seen more than the engine holds
            e._tl.state = {"yielded": (0, 100000, 1.0), "read": 60000, "total": 121550}
            e.progress = (60000, 121550)
            self.assertEqual(e.prompt_progress()["read"], 100000)
            self.assertEqual(e._unread(121550), 61550)
            e._tl.state = e.progress = None
            self.assertEqual(e._unread(121550), 121550, "no progress reported")
        finally:
            e.wait_lens.clear()

    def test_a_read_about_to_end_gives_way_to_nobody(self):
        self.start(3)
        e = self.engine
        for read, total, plen, soon in ((112640, 115021, 7457, True), (100000, 115021, 115021, False), (0, 3500, 3500, False),
                                        (2000, 3500, 3500, True), (109000, 115021, 7457, False)):
            e.progress = (read, total)
            self.assertEqual(e._ends_soon(plen), soon, (read, total, plen))
        e.progress = None
        self.assertFalse(e._ends_soon(5000), "no progress reported")

    def turn_during_a_read(self, left):
        """A long chat's next turn, sent while another long prompt is read -> the order they ended in."""
        self.start(3, nopp=True, slot_cache=True, continuous=True, left=left)
        chat, cold = "chat " * 500, "cold " * 700
        first = self.chat(chat, max_tokens=8)["choices"][0]["message"]["content"]
        ended, errors = [], []

        def go(key, messages):
            body = {"model": "basalt", "messages": messages, "max_tokens": 8, "reasoning_effort": "none"}
            req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    r.read()
                ended.append(key)
            except Exception as ex:   # noqa: BLE001 - reported below
                errors.append(ex)
        a = threading.Thread(target=go, args=("cold", [{"role": "user", "content": cold}]))
        b = threading.Thread(target=go, args=("turn", [{"role": "user", "content": chat}, {"role": "assistant", "content": first},
                                                       {"role": "user", "content": "go on"}]))
        a.start()
        time.sleep(0.3)
        b.start()
        a.join(60), b.join(60)
        self.assertEqual(errors, [])
        self.assertEqual(getattr(self.engine, "held_tokens", {}), {}, "a count was kept past its request")
        return ended

    def test_the_next_turn_of_a_long_chat_passes_a_long_read(self):
        self.assertEqual(self.turn_during_a_read(left=True), ["turn", "cold"])

    def test_without_an_answer_the_whole_prompt_counts(self):
        self.assertEqual(self.turn_during_a_read(left=False), ["cold", "turn"])


if __name__ == "__main__":
    unittest.main()
