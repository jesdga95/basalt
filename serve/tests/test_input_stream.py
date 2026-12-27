"""The streaming input: the InputStream's push/close/cancel and its pumps, and Service.run_stream's session -
each chunk continues the context, the chunks' outputs stay unmerged across their boundaries, one done for the
session. No engine but the mock: text, ids, sampling overrides, cancels and keep-alives."""
import asyncio
import threading
import time
import unittest
from pathlib import Path

from serve import service_stream
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.protocol import (InputStream, StreamingInput, StreamCancelled, StreamClosed, StreamTimeout)
from serve.service import Service
from serve.util.text import IM_END, ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]


def build(tok, engine):
    svc = Service(engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
    svc.stop_ids = set(tok.encode(IM_END, parse_special=True))   # the mock's script ends the chunk
    return svc


def service(script="ok", delay_s=0.0):
    tok = ByteTokenizer()
    engine = MockEngine(tok, script, max_context=4096, delay_s=delay_s)
    return build(tok, engine), tok, engine


class SessionEngine(MockEngine):
    """The mock, remembering the session each request asked for."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.sessions = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None, stamps=None):
        self.sessions.append(session)
        yield from super().generate(ids, max_new, sampling, cancel, embeddings=embeddings, session=session,
                                    stamps=stamps)


class PushPull(unittest.TestCase):
    def test_push_normalizes_and_chunks_deliver_in_order(self):
        stream = InputStream()
        stream.push("a")
        stream.push([1, 2])
        stream.push(StreamingInput("b", {"temperature": 0}))
        stream.close()
        self.assertEqual([(c.prompt, c.sampling) for c in stream.chunks(timeout=1.0)],
                         [("a", None), ([1, 2], None), ("b", {"temperature": 0})])

    def test_push_refuses_other_chunks(self):
        stream = InputStream()
        for bad in (b"a", 5, ["x"], None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                stream.push(bad)

    def test_close_ends_after_the_drain(self):
        stream = InputStream()
        stream.push("a")
        stream.close()
        self.assertTrue(stream.closed)
        self.assertEqual([c.prompt for c in stream.chunks(timeout=1.0)], ["a"])
        self.assertIsNone(stream.get(timeout=1.0))
        with self.assertRaises(StreamClosed):
            stream.push("b")

    def test_get_times_out_while_the_producer_is_slow(self):
        stream = InputStream()
        with self.assertRaises(StreamTimeout):
            stream.get(timeout=0.01)
        stream.push("a")
        self.assertEqual(stream.get(timeout=1.0).prompt, "a")

    def test_cancel_drops_the_pending_and_refuses_more(self):
        stream = InputStream()
        stream.push("a")
        stream.cancel()
        self.assertTrue(stream.cancelled)
        with self.assertRaises(StreamCancelled):
            stream.get(timeout=1.0)
        with self.assertRaises(StreamCancelled):
            stream.push("b")
        with self.assertRaises(StreamCancelled):
            list(stream.chunks(timeout=1.0))

    def test_text_reads_a_session_whole(self):
        stream = InputStream()
        stream.feed(["a", "bc"])
        self.assertEqual(stream.text(timeout=1.0), "abc")
        stream2 = InputStream()
        stream2.push([1, 2])
        stream2.close()
        with self.assertRaises(TypeError):
            stream2.text(timeout=1.0)

    def test_context_manager_closes(self):
        with InputStream() as stream:
            stream.push("a")
        self.assertTrue(stream.closed)
        self.assertEqual(stream.get(timeout=1.0).prompt, "a")

    def test_feed_pumps_and_closes(self):
        stream = InputStream()
        stream.feed(iter(["x", "y"]))
        self.assertEqual([c.prompt for c in stream.chunks(timeout=1.0)], ["x", "y"])
        self.assertTrue(stream.closed)

    def test_a_feed_that_dies_reaches_the_consumer(self):
        def bad():
            yield "x"
            raise RuntimeError("the producer died")
        stream = InputStream()
        stream.feed(bad())
        self.assertEqual(stream.get(timeout=1.0).prompt, "x")
        with self.assertRaises(RuntimeError):
            stream.get(timeout=1.0)

    def test_a_pump_stops_quietly_when_the_consumer_cancels(self):
        stream = InputStream()
        stream.feed(["a", "b", "c"])
        stream.cancel()
        with self.assertRaises(StreamCancelled):
            stream.get(timeout=1.0)

    def test_from_async_bridges_an_async_generator(self):
        async def agen():
            for item in ("a", "b"):
                await asyncio.sleep(0.005)
                yield item
        stream = InputStream.from_async(agen())
        self.assertEqual([c.prompt for c in stream.chunks(timeout=2.0)], ["a", "b"])
        self.assertTrue(stream.closed)

    def test_from_async_carries_a_dead_generator_to_the_consumer(self):
        async def agen():
            yield "a"
            raise RuntimeError("the producer died")
        stream = InputStream.from_async(agen())
        self.assertEqual(stream.get(timeout=2.0).prompt, "a")
        with self.assertRaises(RuntimeError):
            stream.get(timeout=2.0)


class StreamingSession(unittest.TestCase):
    def events(self, svc, stream, max_new=8, sampling=None, cancel=None, session=None):
        return list(svc.run_stream(stream, max_new, sampling, cancel or threading.Event(), session=session))

    def test_each_chunk_continues_the_context_and_the_session_ends_on_close(self):
        tok = ByteTokenizer()
        engine = SessionEngine(tok, ["one", "two"], max_context=4096)
        svc = build(tok, engine)
        stream = InputStream()
        stream.push("A")
        stream.push("B")
        stream.close()
        evs = self.events(svc, stream, session="s")
        pieces = [x for kind, x in evs if kind == "piece"]
        chunks = [x for kind, x in evs if kind == "chunk"]
        done = [x for kind, x in evs if kind == "done"]
        self.assertEqual("".join(pieces), "onetwo")                     # chunk 1 wrote "one", chunk 2 "two"
        self.assertEqual([i for i, _ in chunks], [0, 1])                # the boundaries, unmerged
        self.assertEqual([d["finish"] for _, d in chunks], ["stop", "stop"])
        self.assertEqual(done[0]["chunks"], 2)
        self.assertEqual(done[0]["completion_tokens"], 6)
        self.assertEqual([list(r[0]) for r in engine.requests],
                         [list(tok.encode("A")), list(tok.encode("AoneB"))])   # chunk 2 reads after chunk 1's reply
        self.assertEqual(engine.sessions, ["s", "s"])

    def test_a_chunk_overrides_its_sampling_and_its_cap(self):
        svc, tok, engine = service(["aa", "bb", "cc"])
        stream = InputStream()
        stream.push("A")
        stream.push(StreamingInput("B", {"temperature": 0.25}))
        stream.push(StreamingInput("C", {"max_new": 1}))
        stream.close()
        evs = self.events(svc, stream)
        chunks = [x for kind, x in evs if kind == "chunk"]
        self.assertEqual([d["completion_tokens"] for _, d in chunks], [2, 2, 1])
        self.assertNotIn("temperature", engine.requests[0][1])
        self.assertEqual(engine.requests[1][1]["temperature"], 0.25)    # the second chunk's own sampling
        self.assertEqual(engine.requests[2][1], {})                     # max_new is the cap, not a sampling field
        self.assertEqual(list(engine.requests[2][0]), list(tok.encode("AaaBbbC")))

    def test_an_ids_session_concatenates_its_chunks(self):
        svc, tok, engine = service("ok")
        stream = InputStream()
        stream.push([1, 2])
        stream.push([3])
        stream.close()
        evs = self.events(svc, stream)
        self.assertEqual([e[1]["chunks"] for e in evs if e[0] == "done"], [2])
        self.assertEqual([list(r[0]) for r in engine.requests],
                         [[1, 2], [1, 2, *list(tok.encode("ok")), 3]])   # the reply's ids continue the session

    def test_an_ids_session_continues_after_its_reply(self):
        tok = ByteTokenizer()
        engine = SessionEngine(tok, ["one", "two"], max_context=4096)
        svc = build(tok, engine)
        stream = InputStream()
        stream.push([ord("A")])                    # the text test's chunks "A" and "B" as token ids
        stream.push([ord("B")])
        stream.close()
        evs = self.events(svc, stream, session="s")
        self.assertEqual("".join(x for kind, x in evs if kind == "piece"), "onetwo")
        self.assertEqual([list(r[0]) for r in engine.requests],
                         [[ord("A")], [ord("A"), *list(tok.encode("one")), ord("B")]])   # A, the reply, then B

    def test_an_ids_session_refuses_string_stops(self):
        svc, tok, engine = service("one")
        stream = InputStream()
        stream.push([ord("A")])
        stream.close()
        with self.assertRaises(ValueError) as cm:
            self.events(svc, stream, sampling={"stop": ["ne"]})
        self.assertIn("string stops", str(cm.exception))
        self.assertEqual(engine.requests, [])           # refused before the chunk generates

    def test_an_ids_chunk_cannot_add_a_string_stop(self):
        svc, tok, engine = service("one")
        stream = InputStream()
        stream.push(StreamingInput([ord("A")], {"stop": ["ne"]}))
        stream.close()
        with self.assertRaises(ValueError) as cm:
            self.events(svc, stream)
        self.assertIn("string stops", str(cm.exception))
        self.assertEqual(engine.requests, [])

    def test_a_text_session_carries_only_the_visible_reply_past_a_stop(self):
        tok = ByteTokenizer()
        engine = SessionEngine(tok, ["one", "two"], max_context=4096)
        svc = build(tok, engine)
        stream = InputStream()
        stream.push("A")
        stream.push("B")
        stream.close()
        evs = self.events(svc, stream, sampling={"stop": ["ne"]}, session="s")
        # "ne" cuts "one" to the visible "o"; the continuation carries "o", not the stopped "one"
        self.assertEqual("".join(x for kind, x in evs if kind == "piece"), "otwo")
        self.assertEqual([list(r[0]) for r in engine.requests],
                         [list(tok.encode("A")), list(tok.encode("AoB"))])

    def test_a_mixed_session_is_refused(self):
        svc, tok, engine = service()
        stream = InputStream()
        stream.push("A")
        stream.push([1, 2])
        stream.close()
        with self.assertRaises(ValueError):
            self.events(svc, stream)

    def test_an_empty_session_is_refused(self):
        svc, tok, engine = service()
        stream = InputStream()
        stream.close()
        with self.assertRaises(ValueError):
            self.events(svc, stream)
        self.assertEqual(engine.requests, [])

    def test_a_cancel_before_the_first_chunk_ends_the_session(self):
        svc, tok, engine = service()
        stream = InputStream()
        stream.push("A")
        cancel = threading.Event()
        cancel.set()
        evs = self.events(svc, stream, cancel=cancel)
        self.assertEqual([(k, x) for k, x in evs if k == "done"],
                         [("done", {"finish": "cancel", "completion_tokens": 0, "prompt_tokens": 0,
                                    "chunks": 0, "reused": 0})])
        self.assertEqual(engine.requests, [])

    def test_a_cancel_mid_reply_ends_the_session(self):
        svc, tok, engine = service("oneone", delay_s=0.02)
        stream = InputStream()
        stream.push("A")
        stream.close()
        cancel = threading.Event()
        gen = svc.run_stream(stream, 8, None, cancel)
        for kind, _ in gen:
            if kind == "piece":
                cancel.set()
                break
        evs = list(gen)
        self.assertEqual(evs[-1][0], "done")
        self.assertEqual(evs[-1][1]["finish"], "cancel")
        self.assertEqual(evs[-1][1]["chunks"], 1)

    def test_a_producer_timeout_is_not_a_keep_alive(self):
        svc, _, _ = service()
        source = InputStream()
        stream = InputStream().feed(source.chunks(timeout=0))
        events = svc.run_stream(stream, 8, None, threading.Event())
        with self.assertRaises(StreamTimeout):
            next(events)

    def test_a_slow_producer_keeps_the_session_alive(self):
        beat = service_stream.INPUT_BEAT_S
        service_stream.INPUT_BEAT_S = 0.01
        try:
            svc, tok, engine = service("ok")
            stream = InputStream()

            def later():
                time.sleep(0.2)
                stream.push("A")
                stream.close()

            threading.Thread(target=later, daemon=True).start()
            kinds = [kind for kind, _ in svc.run_stream(stream, 8, None, threading.Event())]
            self.assertEqual(kinds[0], "ping")                 # the wait for the first chunk pings
            self.assertIn("piece", kinds)
            self.assertEqual(kinds[-1], "done")
        finally:
            service_stream.INPUT_BEAT_S = beat


if __name__ == "__main__":
    unittest.main()