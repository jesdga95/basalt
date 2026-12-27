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
from serve.util.text import ByteTokenizer

TEMPLATE = ChatTemplate.from_file(Path(__file__).resolve().parents[1] / "chat_template.jinja")
SCRIPT = ["Hello", " there", " world", "!"]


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
