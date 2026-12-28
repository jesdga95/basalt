"""`timings_per_token`: the chunks of a stream carry the answer's live `timings` - tokens and ms so far, in
llama.cpp's field - so a client shows the speed while the tokens arrive.  The finish chunk keeps the engine's exact
figures.  Without the flag, only the finish chunk carries timings, as before."""
from pathlib import Path
import threading
import unittest

from serve.api.openai import checked_timings_per_token, openai_chunks
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.live import LiveRequest
from serve.service import Service
from serve.tests.test_resume_effective_cap import RespellEngine
from serve.util.text import ByteTokenizer

TEMPLATE = ChatTemplate.from_file(Path(__file__).resolve().parents[1] / "chat_template.jinja")
SCRIPT = ["Hello", " there", " world", "!"]


class ContinuationEngine(RespellEngine):
    """RespellEngine with the first pass's reused prefix pinned to R, and its progress state carrying the same
    figure, so pass one's live chunks and its DONE agree.  `no_state` drops the progress state entirely: the live
    chunks then have no progress to read, and the first split must come from the run's own capture."""

    def __init__(self, *a, reused_first=0, no_state=False, **kw):
        super().__init__(*a, **kw)
        self.reused_first = reused_first
        self.no_state = no_state

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None, stop_soon=None):
        first = not self.passes
        for t in super().generate(ids, max_new, sampling, cancel, embeddings, session, stop_soon):
            if first:
                if self.no_state:
                    self._ptl.state = None
                else:
                    st = getattr(self._ptl, "state", None)
                    if isinstance(st, dict):
                        st["cache"] = self.reused_first
            yield t
        if first and isinstance(self.last, dict):
            self.last["reused"] = self.reused_first


class TimingsPerToken(unittest.TestCase):
    def stream(self, req):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, SCRIPT), tok, TEMPLATE, model_name="m")
        live = LiveRequest("r1", None, None)
        ids = tok.encode("Hi")
        chunks = list(openai_chunks(svc, req, ids, False, None, len(SCRIPT) + 2, threading.Event(), live=live))
        return chunks, live

    def test_the_flag_attaches_live_timings_to_the_answer_chunks(self):
        chunks, live = self.stream({"stream": True, "timings_per_token": True})
        with_timings = [c for c in chunks if "timings" in c]
        self.assertGreater(len(with_timings), 1)                     # more than just the finish chunk
        counts = [c["timings"]["predicted_n"] for c in with_timings]
        self.assertEqual(counts, sorted(counts))                     # never goes backwards
        self.assertGreater(counts[-1], 0)
        for c in with_timings:
            self.assertIn("predicted_ms", c["timings"])
            self.assertGreaterEqual(c["timings"]["prompt_n"], 0)
        self.assertEqual(live.decoded, counts[-1])                   # the run counted every token it reported

    def test_without_the_flag_no_chunk_carries_live_timings(self):
        chunks, _ = self.stream({"stream": True})
        # the mock reports no engine clock, so the finish chunk has no engine figures either; what the flag gates
        # is the live ones on the answer's chunks
        self.assertFalse(any("timings" in c for c in chunks
                             if c["choices"] and c["choices"][0]["finish_reason"] is None))

    def test_a_non_boolean_is_a_400_before_streaming(self):
        with self.assertRaises(ValueError):
            checked_timings_per_token({"timings_per_token": "yes", "stream": True})
        self.assertFalse(checked_timings_per_token({"timings_per_token": True}))       # not a stream: no chunks

    def test_the_first_split_survives_a_continuation(self):
        # A thinking budget caps the first engine pass, and the server continues the answer in another pass,
        # which re-reads the reply so far: its progress must not change the request's split. The matrix mirrors
        # the review: the first pass's reused prefix 0, 15 or 34, with and without a progress state to read.
        for reused in (0, 15, 34):
            for no_state in (False, True):
                with self.subTest(reused=reused, no_state=no_state):
                    tok = ByteTokenizer()
                    eng = ContinuationEngine(tok, reused_first=reused, no_state=no_state)
                    eng.script = lambda text, cap: ("ab " * 16)[:cap]
                    svc = Service(eng, tok, TEMPLATE, model_name="m")
                    live = LiveRequest("r1", None, None)
                    ids = tok.encode("Hi there " * 9)
                    total = len(ids)
                    req = {"stream": True, "timings_per_token": True, "thinking_budget_tokens": 20}
                    chunks = list(openai_chunks(svc, req, ids, True, None, 64, threading.Event(), live=live))
                    self.assertGreater(len(eng.passes), 1)               # the continuation happened
                    self.assertEqual(live.reused0, reused)               # the run captured the first split
                    with_timings = [c["timings"] for c in chunks if "timings" in c]
                    self.assertTrue(with_timings)
                    if no_state:
                        # Pass one has no progress to read and reports the whole prompt; from the capture on,
                        # the first split holds, and the finish chunk reports it.
                        self.assertEqual(with_timings[-1]["cache_n"], reused)
                        self.assertEqual(with_timings[-1]["prompt_n"], total - reused)
                        self.assertTrue(any(t["cache_n"] == reused for t in with_timings))
                    else:
                        for t in with_timings:
                            self.assertEqual(t["cache_n"], reused)
                            self.assertEqual(t["prompt_n"], total - reused)

    def test_the_cache_split_stays_the_same_across_the_stream(self):
        # The engine reports the reused prefix through prompt_progress; the live chunks must carry the same split
        # the finish figures report, not the whole prompt under prompt_n.  The mock reports no reuse of its own,
        # so the split is stubbed through prompt_progress, the source the live chunks read.
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, SCRIPT), tok, TEMPLATE, model_name="m")
        live = LiveRequest("r1", None, None)
        ids = tok.encode("Hi there")
        total = len(ids)
        svc.prompt_progress = lambda n: {"total": total, "cache": total - 1, "processed": total, "time_ms": 1}
        chunks = list(openai_chunks(svc, {"stream": True, "timings_per_token": True}, ids, False, None,
                                     len(SCRIPT) + 2, threading.Event(), live=live))
        live_chunks = [c["timings"] for c in chunks
                       if "timings" in c and c["choices"][0]["finish_reason"] is None]
        self.assertTrue(live_chunks)
        for t in live_chunks:
            self.assertEqual(t["prompt_n"], 1)
            self.assertEqual(t["cache_n"], total - 1)
            self.assertEqual(t["prompt_n"] + t["cache_n"], total)


if __name__ == "__main__":
    unittest.main()
