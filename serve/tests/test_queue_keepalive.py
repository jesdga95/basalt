"""A request waiting for its turn, or whose tool argument is held back, keeps the stream alive."""
import threading
import unittest
from unittest.mock import Mock, patch
from pathlib import Path

from serve import service as service_module
from serve import service_turn
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
TOOLS = [{"name": "put", "parameters": {"properties": {"items": {"type": "array"}}}}]
CALL = "</think>\n\n<tool_call>\n<function=put>\n<parameter=items>\n[1, 2, 3, 4, 5, 6, 7, 8, 9]\n</parameter>\n</function>\n</tool_call>"


def service(script, delay_s=0.0):
    tok = ByteTokenizer()
    engine = MockEngine(tok, script, max_context=4096, delay_s=delay_s)
    return Service(engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja")), tok


def run(svc, tok, cancel=None, tools=None):
    ids = tok.encode("hi")
    return svc.run(ids, True, tools, 200, {}, cancel or threading.Event())


class QueueKeepAlive(unittest.TestCase):
    def setUp(self):
        self.beat = service_turn.QUEUE_BEAT_S
        service_turn.QUEUE_BEAT_S = 0.02

    def tearDown(self):
        service_turn.QUEUE_BEAT_S = self.beat

    def test_a_waiting_request_pings_then_runs(self):
        svc, tok = service("</think>\n\nok")
        svc.fifo.acquire()
        gen = run(svc, tok)
        self.assertEqual(next(gen)[0], "ping")
        self.assertEqual(next(gen)[0], "ping")
        self.assertEqual(svc.status["queued"], 1)
        svc.fifo.release()
        kinds = [k for k, _ in gen]
        self.assertEqual(kinds[-1], "done")
        self.assertEqual(svc.status["queued"], 0)

    def test_a_cancelled_waiting_request_gives_its_place_up(self):
        svc, tok = service("</think>\n\nok")
        cancel = threading.Event()
        svc.fifo.acquire()
        gen = run(svc, tok, cancel)
        self.assertEqual(next(gen)[0], "ping")
        cancel.set()
        self.assertEqual([k for k, _ in gen], ["done"])
        self.assertEqual(svc.status["queued"], 0)
        self.assertEqual(svc.engine.requests, [])
        svc.fifo.release()

    def test_cancelled_request_does_not_start_when_fifo_becomes_free(self):
        for mode in ("chat", "raw"):
            with self.subTest(mode=mode):
                svc, tok = service("ok")
                cancel = threading.Event()

                def request(event):
                    if mode == "raw":
                        return svc.run_raw(tok.encode("hi"), 200, {}, event)
                    return run(svc, tok, event)

                with svc.fifo:
                    gen = request(cancel)
                    self.assertEqual(next(gen)[0], "ping")
                    self.assertEqual(svc.status["queued"], 1)
                    cancel.set()
                # The prior request released the FIFO before the waiting generator resumed.
                with patch.object(svc, "ensure_loaded", wraps=svc.ensure_loaded) as load:
                    events = list(gen)
                self.assertEqual(svc.engine.requests, [])
                load.assert_not_called()
                self.assertEqual([(kind, data["finish"]) for kind, data in events], [("done", "cancel")])
                self.assertEqual(svc.status["queued"], 0)
                self.assertEqual(len(svc.waiting), 0)
                self.assertTrue(svc.fifo.acquire(blocking=False))
                svc.fifo.release()
                self.assertEqual(list(request(threading.Event()))[-1][0], "done")
                self.assertTrue(svc.engine.requests)

    def test_cancel_during_fifo_acquire_releases_the_turn(self):
        svc, tok = service("ok")
        cancel = threading.Event()
        lock = svc.fifo
        fifo = Mock(wraps=lock)

        def acquire(*args, **kwargs):
            got = lock.acquire(*args, **kwargs)
            if got:
                cancel.set()
            return got

        fifo.acquire.side_effect = acquire
        with patch.object(svc, "fifo", fifo):
            events = list(run(svc, tok, cancel))
        self.assertEqual(svc.engine.requests, [])
        self.assertEqual([(kind, data["finish"]) for kind, data in events], [("done", "cancel")])
        fifo.release.assert_called_once_with()
        self.assertTrue(lock.acquire(blocking=False))
        lock.release()

    def test_a_request_closed_while_waiting_is_no_longer_queued(self):
        svc, tok = service("ok")
        svc.fifo.acquire()
        gen = run(svc, tok)
        next(gen)
        gen.close()
        self.assertEqual(svc.status["queued"], 0)
        svc.fifo.release()


class HeldArgumentKeepAlive(unittest.TestCase):
    def test_a_held_back_argument_pings(self):
        beat = service_module.KEEPALIVE_S
        service_module.KEEPALIVE_S = 0.03
        try:
            svc, tok = service(CALL, delay_s=0.01)
            kinds = [k for k, _ in run(svc, tok, tools=TOOLS)]
        finally:
            service_module.KEEPALIVE_S = beat
        self.assertIn("ping", kinds)
        self.assertEqual(kinds[-1], "done")


if __name__ == "__main__":
    unittest.main()
