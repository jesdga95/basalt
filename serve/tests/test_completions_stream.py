"""POST /v1/completions/stream over real HTTP: the NDJSON body streams into the session while the producer
still sends, the answer comes back as SSE events (pieces, chunk boundaries, the session's done, [DONE]),
stream:false answers the whole session as one JSON object, and the refusals are the request's own."""
import json
import socket
import time
import unittest
from pathlib import Path

from serve import service_stream
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.prompt import CTX_SLACK, PromptText
from serve.service import Service
from serve.util.text import IM_END, ByteTokenizer

ROOT = Path(__file__).resolve().parents[1]
REQUEST = {"max_tokens": 16}


def ndjson(*objs) -> bytes:
    return b"".join(json.dumps(o).encode() + b"\n" for o in objs)


class StreamSession(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = MockEngine(self.tok, ["one", "two"], max_context=4096)
        self.svc = Service(self.engine, self.tok, ChatTemplate.from_file(ROOT / "chat_template.jinja"))
        self.svc.stop_ids = set(self.tok.encode(IM_END, parse_special=True))
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    @staticmethod
    def events(rest: bytes):
        """An SSE answer's events: the data: lines' JSON, the comment lines, and whether [DONE] ended it."""
        evs, comments, done = [], [], False
        for block in rest.split(b"\n\n"):
            for line in block.split(b"\n"):
                if line.startswith(b"data: "):
                    payload = line[6:].decode()
                    if payload == "[DONE]":
                        done = True
                    else:
                        evs.append(json.loads(payload))
                elif line.startswith(b":"):
                    comments.append(line[1:].strip())
        return evs, comments, done

    def post(self, body: bytes, chunked=True, headers=None, *, parts=(), pauses=()):
        """The request over a raw socket (urllib cannot frame a chunked body): `body`, or `parts` sent in
        steps with `pauses`' seconds between them. Reads the answer until the server closes it, and returns
        (status, headers, the body after the headers)."""
        sock = socket.create_connection(("127.0.0.1", self.port), timeout=15)
        try:
            head = ["POST /v1/completions/stream HTTP/1.1", f"Host: 127.0.0.1:{self.port}",
                    "Content-Type: application/x-ndjson"]
            head.append("Transfer-Encoding: chunked" if chunked else f"Content-Length: {len(body)}")
            head += [f"{name}: {value}" for name, value in (headers or {}).items()]
            sock.sendall(("\r\n".join(head) + "\r\n\r\n").encode())
            pieces = list(parts) if parts else [body]
            for i, piece in enumerate(pieces):
                if i and i - 1 < len(pauses):
                    time.sleep(pauses[i - 1])
                piece = piece if isinstance(piece, bytes) else piece.encode()
                if chunked:
                    if piece:                            # an empty part would be the terminating chunk
                        sock.sendall(hex(len(piece))[2:].encode() + b"\r\n" + piece + b"\r\n")
                else:
                    sock.sendall(piece)
            if chunked:
                sock.sendall(b"0\r\n\r\n")
            data = b""
            while True:
                piece = sock.recv(65536)
                if not piece:
                    break
                data += piece
            blob, _, rest = data.partition(b"\r\n\r\n")
            status = int(blob.split(b" ")[1])
            headers = {}
            for line in blob.split(b"\r\n")[1:]:
                name, _, value = line.partition(b": ")
                headers[name.decode().lower()] = value.decode()
            return status, headers, rest
        finally:
            sock.close()

    def test_a_chunked_body_streams_the_session(self):
        body = ndjson(REQUEST, {"prompt": "A"}, {"prompt": "B"})
        status, headers, rest = self.post(body)
        evs, _, done = self.events(rest)
        self.assertEqual(status, 200)
        self.assertIn("text/event-stream", headers["content-type"])
        pieces = [e["text"] for e in evs if "text" in e]
        self.assertEqual("".join(pieces), "onetwo")
        boundaries = [e for e in evs if "chunk" in e and "done" in e]
        self.assertEqual([e["chunk"] for e in boundaries], [0, 1])
        self.assertEqual([e["done"]["finish"] for e in boundaries], ["stop", "stop"])
        sessions = [e["done"] for e in evs if "done" in e and "chunk" not in e]
        self.assertEqual([(s["chunks"], s["completion_tokens"]) for s in sessions], [(2, 6)])
        self.assertTrue(done)
        self.assertEqual([list(r[0]) for r in self.engine.requests],
                         [list(self.tok.encode("A")), list(self.tok.encode("AoneB"))])

    def test_a_content_length_body_answers_the_same(self):
        body = ndjson(REQUEST, {"prompt": "A"}, {"prompt": "B"})
        status, headers, rest = self.post(body, chunked=False)
        evs, _, done = self.events(rest)
        self.assertEqual(status, 200)
        self.assertEqual("".join(e["text"] for e in evs if "text" in e), "onetwo")
        self.assertEqual([e["done"]["chunks"] for e in evs if "done" in e and "chunk" not in e], [2])
        self.assertTrue(done)

    def test_the_session_runs_while_the_producer_still_sends(self):
        beat = service_stream.INPUT_BEAT_S
        service_stream.INPUT_BEAT_S = 0.05
        try:
            self.engine = self.svc.engine = MockEngine(self.tok, ["aa", "bb"], max_context=4096, delay_s=0.02)
            self.svc.stop_ids = set(self.tok.encode(IM_END, parse_special=True))
            status, _, rest = self.post(
                None, parts=[ndjson(REQUEST, {"prompt": "A"}), ndjson({"prompt": "B"})], pauses=[0.25])
            evs, comments, done = self.events(rest)
            self.assertEqual(status, 200)
            self.assertTrue(comments, "the wait for the next chunk keeps the stream alive")
            self.assertEqual("".join(e["text"] for e in evs if "text" in e), "aabb")
            self.assertEqual([e["done"]["chunks"] for e in evs if "done" in e and "chunk" not in e], [2])
            self.assertEqual(list(self.engine.requests[1][0]), list(self.tok.encode("AaaB")))
            self.assertTrue(done)
        finally:
            service_stream.INPUT_BEAT_S = beat

    def test_stream_false_answers_the_whole_session(self):
        body = ndjson({**REQUEST, "stream": False}, {"prompt": "A"}, {"prompt": "B"})
        status, headers, rest = self.post(body)
        self.assertEqual(status, 200)
        self.assertNotIn("event-stream", headers.get("content-type", ""))
        out = json.loads(rest)
        self.assertEqual(out["text"], "onetwo")
        self.assertEqual([c["text"] for c in out["chunks"]], ["one", "two"])
        self.assertEqual([c["chunk"] for c in out["chunks"]], [0, 1])
        self.assertEqual(out["usage"], {"prompt_tokens": 5, "completion_tokens": 6, "total_tokens": 11})
        self.assertEqual(self.engine.requests[1][0], self.tok.encode("AoneB"))

    def test_rest_of_context_is_counted_again_for_each_chunk(self):
        caps = []
        generate = self.engine.generate

        def counted(ids, max_new, *args, **kwargs):
            if isinstance(ids, PromptText):
                ids, max_new = ids.resolve(max_new, self.engine.max_context)
            caps.append(max_new)
            yield from generate(ids, max_new, *args, **kwargs)

        self.engine.generate = counted
        room = self.engine.max_context - CTX_SLACK
        for chunk in ({"prompt": "A"}, {"prompt_tokens": [65]}):
            for req, override in (({}, {}), (REQUEST, {"max_tokens": 0}), (REQUEST, {"max_tokens": -1})):
                with self.subTest(chunk=chunk, override=override):
                    caps.clear()
                    status, _, _ = self.post(ndjson(req, chunk, {**chunk, **override}, chunk))
                    self.assertEqual(status, 200)
                    # Each turn adds one input token and three reply tokens.
                    self.assertEqual(caps, [req.get("max_tokens", room - 1), room - 5,
                                            req.get("max_tokens", room - 9)])

    def test_an_explicit_id_cap_is_strict_unless_fitting_is_enabled(self):
        self.engine.max_context = CTX_SLACK + 3
        body = ndjson(REQUEST, {"prompt_tokens": [65]})
        self.assertEqual(self.post(body)[0], 400)
        self.svc.fit_max_tokens = True
        status, _, rest = self.post(body)
        self.assertEqual(status, 200)
        events, _, _ = self.events(rest)
        self.assertEqual("".join(e.get("text", "") for e in events), "on")
        self.assertEqual(self.post(ndjson({}, {"prompt_tokens": [65, 66, 67]}))[0], 400)

    def test_context_alias_limits_every_chunk_and_preserves_the_name(self):
        self.svc.context_aliases = {"Short": 32}
        for chunk in ({"prompt": "A" * 32}, {"prompt_tokens": [65] * 32}):
            with self.subTest(chunk=chunk):
                status, _, rest = self.post(ndjson({"model": "Short"}, chunk))
                self.assertEqual(status, 400, rest)
                self.assertIn(b"(32)", rest)
        status, _, rest = self.post(ndjson({"model": "Short", "stream": False}, {"prompt": "A"}))
        self.assertEqual(status, 200, rest)
        self.assertEqual(json.loads(rest)["model"], "Short")
        status, _, rest = self.post(ndjson({"model": "Short", "stream": False},
                                         {"prompt": "A"}, {"prompt": "B" * 32}))
        self.assertEqual(status, 400, rest)
        self.assertIn(b"(32)", rest)

    def test_a_bad_request_line_is_a_400(self):
        self.assertEqual(self.post(b"not json\n")[0], 400)
        self.assertEqual(self.post(b"")[0], 400)

    def test_an_empty_session_is_a_400(self):
        self.assertEqual(self.post(ndjson(REQUEST))[0], 400)

    def test_a_bad_chunk_line_is_a_400_before_the_stream(self):
        self.assertEqual(self.post(ndjson(REQUEST) + b"{oops}\n")[0], 400)

    def test_an_ids_session_with_a_string_stop_is_a_400(self):
        body = ndjson({**REQUEST, "stop": ["ne"]}, {"prompt_tokens": [65]}, {"prompt_tokens": [66]})
        status, _, rest = self.post(body)
        self.assertEqual(status, 400)
        self.assertIn("string stops", json.loads(rest)["error"]["message"])
        self.assertEqual(self.engine.requests, [])      # refused before the first chunk generates

    def test_a_bad_chunk_mid_session_is_the_streams_error_event(self):
        self.engine = self.svc.engine = MockEngine(self.tok, "aaaaaaaaaa", max_context=4096, delay_s=0.03)
        self.svc.stop_ids = set(self.tok.encode(IM_END, parse_special=True))
        status, _, rest = self.post(None, parts=[ndjson(REQUEST, {"prompt": "A"}), b"{oops}\n"],
                                    pauses=[0.15])
        evs, _, done = self.events(rest)
        self.assertEqual(status, 200)                     # the answer had begun: the error is an event
        self.assertTrue(any("text" in e for e in evs))   # the session had written before the bad line
        errors = [e["error"] for e in evs if "error" in e]
        self.assertEqual(len(errors), 1)
        self.assertIn("not valid JSON", errors[0]["message"])
        self.assertTrue(done)


if __name__ == "__main__":
    unittest.main()
