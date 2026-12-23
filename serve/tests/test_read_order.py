"""Whose prompt is read first: a request counts by the tokens it still has to read, waiting or under way."""
import json
import threading
import time
import unittest
import urllib.request

from serve.prompt import PromptText
from serve.tests import test_parallel


class ReadOrder(test_parallel.ParallelCase):
    control_order = test_parallel.ParallelService.control_order

    def test_a_cached_turn_counts_only_its_new_tokens(self):
        """A long turn whose conversation an idle slot holds goes before a long read that gave way; a new one does not."""
        self.start(2)
        e = self.engine
        first = "[INST]" + "a long chat " * 40_000 + "[/INST]"
        turn = PromptText(None, first + "reply[INST]next[/INST]")
        other = PromptText(None, "[INST]" + "another chat" * 40_000 + "[/INST]")
        e.slot_held[0], e.slot_text[0] = 119_000, first
        self.assertEqual(e._to_read(121_000, turn), 2_000)
        self.assertEqual(e._to_read(118_000, turn), 1)       # sent back without its thinking: shorter than the slot
        self.assertEqual(e._to_read(119_000, other), 119_000)   # as long, but another chat: all of it is to read
        self.assertEqual(e._to_read(121_000, [1, 2]), 121_000)  # only its ids are known
        e.slot_text[0] = "[INST]hi[/INST]"
        self.assertEqual(e._to_read(121_000, turn), 121_000)  # a short prompt with a long reply, and another chat
        e.slot_text[0] = first
        self.assertEqual(self.control_order([("read", 200_000, True), ("turn", e._to_read(121_000, turn), False)]),
                         ["turn", "read"])
        self.assertEqual(self.control_order([("read", 200_000, True), ("new", 121_000, False)]), ["read", "new"])
        cold = ("cold", e._to_read(119_000, other), False)
        self.assertEqual(self.control_order([cold, ("short", 1_000, False)]), ["short", "cold"])
        self.assertEqual(self.control_order([cold, ("nearly read", 2_000, True)]), ["nearly read", "cold"])
        e.slot_busy[0] = True
        try:
            self.assertEqual(e._to_read(121_000, turn), 121_000)   # its slot runs: nothing to continue
        finally:
            e.slot_busy[0] = False

    def test_a_replys_second_pass_keeps_the_text_of_its_slot(self):
        """The second pass of a reply comes as ids: the chat's next turn is still known, another chat's ids clear it."""
        self.start(2)
        e, first = self.engine, "[INST]" + "a long chat " * 400 + "[/INST]"
        turn = PromptText(None, first + "reply[INST]next[/INST]")
        e._overwrite(0, PromptText(None, first), 0)
        e._hold(0, 1000)
        e._overwrite(0, [1] * 1050, 1000)
        e._hold(0, 1100)
        self.assertEqual(e._to_read(1200, turn), 100)
        e._overwrite(0, [1] * 1050, 300)
        e._hold(0, 1100)
        self.assertEqual(e._to_read(1200, turn), 1200)

    def test_an_unrelated_chat_as_long_as_the_idle_one_is_a_long_read(self):
        """End to end, with a slot idle after a long chat: a prompt as long that has nothing to do with it goes after a
        shorter one, and the turn that goes on from it goes before."""
        self.start(3, continuous=True)
        e, held = self.engine, "aaaa " * 500
        self.chat(held)

        def admitted(*bodies):          # they all wait for the control lines -> their prompts' lengths, in the order read
            before = len(self.log.read_text().splitlines())
            threads = [threading.Thread(target=self.send, args=(b,)) for b in bodies]
            with e.ctl:
                for i, th in enumerate(threads):
                    th.start()
                    deadline = time.time() + 10
                    while len(e.wait_lens) <= i and time.time() < deadline:
                        time.sleep(0.01)
            for th in threads:
                th.join(30)
            return [int(x.split()[2]) for x in self.log.read_text().splitlines()[before:] if x.split()[0] in ("GEN", "BGEN")]
        turn = [{"role": "user", "content": held}, {"role": "assistant", "content": "ok, done."}, {"role": "user", "content": "on"}]
        order = admitted(turn, [{"role": "user", "content": "cccc " * 200}])
        self.assertGreater(order[0], order[1], "the turn has a few tokens to read, the shorter prompt all of its own")
        order = admitted([{"role": "user", "content": "bbbb " * 520}], [{"role": "user", "content": "dddd " * 200}])
        self.assertLess(order[0], order[1], "nothing of the unrelated prompt is held")

    def send(self, messages):
        body = {"model": "basalt", "messages": messages, "max_tokens": 64, "reasoning_effort": "none"}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read().decode())


class ReadUnderWay(unittest.TestCase):
    engine = test_parallel.GiveWayCancel.engine

    def test_a_read_under_way_counts_what_it_has_left(self):
        """It gives way to a request under half of that, not of its whole prompt: a long turn that is nearly read, or that a
        slot covers but for its end, goes on."""
        e, asked, cancel = self.engine([True, False], 1, None), [], threading.Event()
        e._shorter_waiting = lambda plen, free=1: asked.append(plen)

        def control(cancel, on_token, idle=None, **kw):
            idle()
            e._note_resume("RESUME 20")
            idle()
            e._note_read("PP 50 60 1 1".split())
            idle()
            cancel.set()
            e._ctl_result = ("cancel", False)
            if False:
                yield None
        e._control = control
        list(e._generate_batched(list(range(60)), {"handle": 1, "gen": 1}, 60, 4, {}, cancel, None, None, None))
        self.assertEqual(asked, [60, 40, 10])

    def test_a_request_that_waited_for_its_slot_counts_what_the_slot_lacks(self):
        """It takes the control lines again with the match the engine gave for that slot, which is busy by then."""
        e, waits, cancel = self.engine([True, False], 1, None), [], threading.Event()
        e.slot_held, picks = [0, 40], iter([None, 1])
        e._meet = lambda handle, born: ([0, 40], set())
        take = e._take_control

        def take_control(cancel, plen, after_epoch=None):
            waits.append(plen)
            return (yield from take(cancel, plen, after_epoch))

        def pick(*args, **kw):
            slot = next(picks)
            if slot is None:
                threading.Timer(0.1, wake).start()
            return slot

        def wake():
            with e.slot_cv:
                e.slot_cv.notify_all()
        e._take_control, e.pick_slot = take_control, pick
        list(e._generate_batched(list(range(60)), {"handle": 1, "gen": 1}, 60, 4, {}, cancel, None, None, None))
        self.assertEqual(waits, [60, 20])

    def test_a_read_that_gave_way_counts_what_its_slot_lacks(self):
        e, waits, cancel = self.engine([True, False], 1, (1, 40)), [], threading.Event()
        take = e._take_control

        def take_control(cancel, plen, after_epoch=None):
            waits.append((plen, after_epoch is not None))
            return (yield from take(cancel, plen, after_epoch))
        control = e._control

        def once(cancel, on_token, **kw):       # gives way, and the client leaves at the next one
            yield from control(threading.Event() if len(waits) < 2 else cancel, on_token, **kw)
        e._take_control, e._control = take_control, once
        list(e._generate_batched(list(range(60)), {"handle": 1, "gen": 1}, 60, 4, {}, cancel, None, None, None))
        self.assertEqual(waits[:2], [(60, False), (20, True)])


if __name__ == "__main__":
    unittest.main()
