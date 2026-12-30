"""POST /v1/completions/stream over real HTTP: the NDJSON body streams into the session while the producer
still sends, the answer comes back as SSE events (pieces, chunk boundaries, the session's done, [DONE]),
stream:false answers the whole session as one JSON object, and the refusals are the request's own."""
import json
import socket
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from serve import handler, handler_body, handler_raw, service_stream
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.prompt import CTX_SLACK, PromptText
from serve.protocol import InputStream
from serve.service import Service
from serve.tests.test_serve_tls import strict_client, write_pair
from serve.tls import load_tls_context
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

    def test_model_ceiling_also_limits_chunk_overrides(self):
        self.svc.max_output_tokens = 2
        for chunk in ({"prompt": "A"}, {"prompt_tokens": [65]}):
            body = ndjson({"stream": False}, chunk, {**chunk, "max_tokens": 999999}, {**chunk, "max_tokens": 1})
            status, _, rest = self.post(body)
            self.assertEqual(status, 200, rest)
            self.assertEqual(json.loads(rest)["usage"]["completion_tokens"], 5)

    def test_ceiling_still_checks_the_room_left_after_a_text_chunk(self):
        self.engine.max_context = CTX_SLACK + 3
        generate = self.engine.generate

        def settle(ids, max_new, *args, **kwargs):
            ids, max_new = ids.resolve(max_new, self.engine.max_context)
            yield from generate(ids, max_new, *args, **kwargs)

        self.engine.generate = settle
        self.svc.max_output_tokens = 3
        body = ndjson(REQUEST, {"prompt": "A", "max_tokens": 100})
        self.assertEqual(self.post(body)[0], 400)
        self.svc.fit_max_tokens = True
        status, _, rest = self.post(body)
        self.assertEqual(status, 200)
        events, _, _ = self.events(rest)
        self.assertEqual("".join(e.get("text", "") for e in events), "on")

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

    def test_sampling_overrides_are_checked_before_generation(self):
        for own in ({"temperature": -1}, {"top_k": False}, {"top_p": 2}, {"mirostat": 1},
                    {"top_a": 0.5}, {"dynatemp_min": 1}, {"sampler_order": [0]},
                    {"relaxed_drafting": 2}, {"script_filter": "unknown-filter"}):
            with self.subTest(own=own):
                body = ndjson({**REQUEST, "dynatemp_max": 0.5}, {"prompt": "A", "sampling": own})
                status, _, rest = self.post(body)
                self.assertEqual(status, 400)
                message = json.loads(rest)["error"]["message"]
                self.assertIn("sampling", message)
                self.assertNotIn("unknown-filter", message)
                if "relaxed_drafting" in own:
                    self.assertIn("sampling.relaxed_drafting", message)
        self.assertEqual(self.engine.requests, [])

    def test_sampling_override_lasts_one_chunk(self):
        self.svc.more_samplers = True
        body = ndjson({**REQUEST, "stream": False, "temperature": 0.8},
                      {"prompt": "A", "sampling": {"top_a": 0.5, "temperature": 0}},
                      {"prompt": "B"})
        self.assertEqual(self.post(body)[0], 200)
        self.assertEqual([(s["temperature"], s.get("top_a")) for _, s in self.engine.requests],
                         [(0, 0.5), (0.8, None)])

    def test_bad_sampling_override_ends_the_stream_before_its_chunk(self):
        body = ndjson(REQUEST, {"prompt_tokens": [65]}, {"prompt_tokens": [66], "sampling": {"seed": "bad"}})
        status, _, rest = self.post(body)
        evs, _, done = self.events(rest)
        self.assertEqual(status, 200)
        self.assertEqual(len(self.engine.requests), 1)
        self.assertEqual([e["chunk"] for e in evs if "done" in e and "chunk" in e], [0])
        self.assertEqual(sum("error" in e for e in evs), 1)
        self.assertTrue(done)

    def test_a_bad_request_line_is_a_400(self):
        self.assertEqual(self.post(b"not json\n")[0], 400)
        self.assertEqual(self.post(b"")[0], 400)

    def test_a_deeply_nested_request_line_is_a_400(self):
        body = ('{"a":' * 10_000 + "1" + "}" * 10_000).encode()
        status, _, rest = self.post(body + b"\n")
        self.assertEqual(status, 400)
        self.assertIn("nests", json.loads(rest)["error"]["message"])

    def test_an_empty_session_is_a_400(self):
        self.assertEqual(self.post(ndjson(REQUEST))[0], 400)

    def test_a_bad_chunk_line_is_a_400_before_the_stream(self):
        self.assertEqual(self.post(ndjson(REQUEST) + b"{oops}\n")[0], 400)

    def test_a_sampling_cap_is_checked_before_generation(self):
        for cap in (False, 0.5, -2, "1", []):
            with self.subTest(cap=cap):
                body = ndjson(REQUEST, {"prompt": "A", "sampling": {"max_new": cap}})
                status, _, rest = self.post(body)
                self.assertEqual(status, 400)
                self.assertIn("max_new", json.loads(rest)["error"]["message"])
        self.assertEqual(self.engine.requests, [])

    def test_a_chunk_cap_takes_precedence_over_the_sampling_cap(self):
        body = ndjson({"stream": False, "max_tokens": 2},
                      {"prompt": "A", "max_tokens": None, "sampling": {"max_new": 1}},
                      {"prompt": "B", "max_tokens": 3, "sampling": {"max_new": 1}},
                      {"prompt": "C", "sampling": {"max_new": None}})
        status, _, rest = self.post(body)
        self.assertEqual(status, 200)
        self.assertEqual([c["text"] for c in json.loads(rest)["chunks"]], ["o", "two", "tw"])

    def test_a_bad_sampling_cap_ends_the_stream_after_the_previous_chunk(self):
        body = ndjson(REQUEST, {"prompt": "A"},
                      {"prompt": "B", "max_tokens": None, "sampling": {"max_new": "bad-cap"}},
                      {"prompt": "C"})
        status, _, rest = self.post(body)
        events, _, done = self.events(rest)
        self.assertEqual(status, 200)
        self.assertTrue(done)
        self.assertEqual(len(self.engine.requests), 1)
        self.assertEqual([e["chunk"] for e in events if "done" in e], [0])
        self.assertEqual(sum("error" in e for e in events), 1)
        error = events[-1]["error"]
        self.assertEqual(error["type"], "invalid_request_error")
        self.assertIn("max_new", error["message"])
        self.assertNotIn("bad-cap", error["message"])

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

    def _track_server_lifecycle(self):
        server_errors = []
        feed_threads = []
        watch_threads = []
        request_done = threading.Event()
        handler_cls = self.httpd.RequestHandlerClass
        orig_handle_error = self.httpd.handle_error
        orig_process = self.httpd.process_request_thread
        orig_start_feed = handler_cls._start_body_feed
        orig_watch = handler_cls._watch_client

        def capture_error(request, client_address):
            server_errors.append(sys.exc_info()[1])
            orig_handle_error(request, client_address)

        def tracked_process(request, client_address):
            try:
                return orig_process(request, client_address)
            finally:
                request_done.set()

        def tracked_feed(req_handler, inp, source):
            orig_start_feed(req_handler, inp, source)
            if req_handler._feed_state is not None:
                feed_threads.append(req_handler._feed_state[0])

        def tracked_watch(req_handler, cancel):
            orig_watch(req_handler, cancel)
            if req_handler._watch_thread is not None:
                watch_threads.append(req_handler._watch_thread)

        self.httpd.handle_error = capture_error
        self.httpd.process_request_thread = tracked_process
        handler_cls._start_body_feed = tracked_feed
        handler_cls._watch_client = tracked_watch
        self.addCleanup(setattr, self.httpd, "handle_error", orig_handle_error)
        self.addCleanup(setattr, self.httpd, "process_request_thread", orig_process)
        self.addCleanup(setattr, handler_cls, "_start_body_feed", orig_start_feed)
        self.addCleanup(setattr, handler_cls, "_watch_client", orig_watch)
        return server_errors, feed_threads, watch_threads, request_done

    def _upload_socket(self, length: int, chunked: bool, client_ctx=None):
        sock = socket.create_connection(("127.0.0.1", self.port), timeout=3)
        if client_ctx is not None:
            sock = client_ctx.wrap_socket(sock, server_hostname="127.0.0.1")
        framing = "Transfer-Encoding: chunked" if chunked else f"Content-Length: {length}"
        head = (f"POST /v1/completions/stream HTTP/1.1\r\nHost: 127.0.0.1:{self.port}\r\n"
                f"Content-Type: application/x-ndjson\r\n{framing}\r\n\r\n")
        try:
            sock.sendall(head.encode())
            return sock
        except OSError:
            sock.close()
            raise

    @staticmethod
    def _upload_part(sock, data: bytes, chunked: bool):
        if chunked:
            data = f"{len(data):x}\r\n".encode() + data + b"\r\n"
        sock.sendall(data)

    def test_each_upload_framing_delivers_a_reply_before_upload_ends(self):
        first = ndjson(REQUEST, {"prompt": "first"})
        last = ndjson({"prompt": "last"})
        for chunked in (False, True):
            with self.subTest(chunked=chunked), self._upload_socket(len(first) + len(last), chunked) as sock:
                head = f"{len(first) + len(last):x}\r\n".encode() if chunked else b""
                sock.sendall(head + first)
                received = bytearray()
                while b'"chunk": 0, "text":' not in received:
                    data = sock.recv(65536)
                    self.assertTrue(data, "The first reply must arrive while the request body is still open.")
                    received.extend(data)
                sock.sendall(last + (b"\r\n0\r\n\r\n" if chunked else b""))
                while b"data: [DONE]" not in received:
                    data = sock.recv(65536)
                    self.assertTrue(data)
                    received.extend(data)
                events, _, done = self.events(bytes(received).partition(b"\r\n\r\n")[2])
                self.assertTrue(done)
                self.assertEqual([e["chunk"] for e in events if "chunk" in e and "done" in e], [0, 1])

    def _check_disconnect_with_spooled_input(self, chunk, *, chunked):
        errors, feeds, watches, request_done = self._track_server_lifecycle()
        handler_cls = self.httpd.RequestHandlerClass
        start_feed = handler_cls._start_body_feed
        inputs, decoded = [], []
        entered = threading.Event()
        engine_closed = threading.Event()
        generate = self.engine.generate
        chunks_of = handler_raw._chunks_of

        def see_input(req_handler, inp, source):
            inputs.append(inp)
            start_feed(req_handler, inp, source)

        def see_decoded(lines):
            for item in chunks_of(lines):
                decoded.append(item.prompt)
                yield item

        def wait_for_disconnect(ids, max_new, sampling, cancel, **kwargs):
            entered.set()
            try:
                if not cancel.wait(5):
                    yield from generate(ids, max_new, sampling, cancel, **kwargs)
            finally:
                engine_closed.set()

        pad = json.dumps(chunk).encode() + b" " * (4 << 10) + b"\n"
        body = ndjson(REQUEST, chunk) + pad * 24
        with mock.patch.object(handler_cls, "_start_body_feed", see_input), \
             mock.patch.object(handler_raw, "_chunks_of", see_decoded), \
             mock.patch.object(self.engine, "generate", wait_for_disconnect):
            with self._upload_socket(len(body), chunked) as sock:
                self._upload_part(sock, body, chunked)
                if chunked:
                    sock.sendall(b"0\r\n\r\n")
                self.assertTrue(entered.wait(2))
                self.assertEqual(len(feeds), 1)
                feeds[0].join(2)
                self.assertFalse(feeds[0].is_alive(), "The reader must finish while generation is stalled.")
                self.assertEqual(len(decoded), 1)
                (inp,) = inputs
                self.assertTrue(inp.closed)
                self.assertTrue(inp._chunks)
                self.assertTrue(inp._chunks.file._rolled)
                sock.shutdown(socket.SHUT_RDWR)
            self.assertTrue(engine_closed.wait(2))
            self.assertTrue(request_done.wait(2))
            for thread in feeds + watches:
                thread.join(1)
                self.assertFalse(thread.is_alive())

        self.assertEqual(errors, [])
        self.assertTrue(inp.cancelled)
        self.assertFalse(inp._chunks)
        self.assertTrue(inp._chunks.file.closed)
        self.assertEqual(self.svc.status["queued"], 0)
        self.assertFalse(self.svc.status["busy"])

    def test_spooled_content_length_text_input_is_discarded_on_disconnect(self):
        self._check_disconnect_with_spooled_input({"prompt": "a"}, chunked=False)

    def test_spooled_chunked_ids_input_is_discarded_on_disconnect(self):
        self._check_disconnect_with_spooled_input({"prompt_tokens": [65]}, chunked=True)

    def test_early_session_end_stops_background_reader_without_error(self):
        self.engine.max_context = CTX_SLACK + 3
        server_errors, feed_threads, watch_threads, request_done = self._track_server_lifecycle()
        sock = socket.create_connection(("127.0.0.1", self.port), timeout=10)
        try:
            head = (
                "POST /v1/completions/stream HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{self.port}\r\n"
                "Content-Type: application/x-ndjson\r\n"
                "Transfer-Encoding: chunked\r\n\r\n"
            ).encode()
            part = ndjson(REQUEST, {"prompt_tokens": [65]})
            sock.sendall(head + hex(len(part))[2:].encode() + b"\r\n" + part + b"\r\n")
            data = b""
            while True:
                piece = sock.recv(65536)
                if not piece:
                    break
                data += piece
            blob, _, rest = data.partition(b"\r\n\r\n")
            self.assertEqual(int(blob.split(b" ")[1]), 400)
            self.assertIn("error", json.loads(rest))
            self.assertEqual(len(feed_threads), 1)
            feed_threads[0].join(timeout=1.5)
            self.assertFalse(feed_threads[0].is_alive())
        finally:
            sock.close()
        self.assertTrue(request_done.wait(timeout=2.0))
        for th in watch_threads:
            th.join(timeout=1.5)
            self.assertFalse(th.is_alive())
        self.assertEqual(server_errors, [])

    def test_early_session_end_stops_background_reader_when_socketpair_fails(self):
        self.engine.max_context = CTX_SLACK + 3
        server_errors, feed_threads, watch_threads, request_done = self._track_server_lifecycle()
        for fail_selector in (False, True):
            with self.subTest(fail_selector=fail_selector):
                server_errors.clear()
                feed_threads.clear()
                watch_threads.clear()
                request_done.clear()
                with mock.patch.object(handler_body.socket, "socketpair", side_effect=OSError("unavailable")), \
                        (mock.patch.object(handler_body.selectors, "DefaultSelector", side_effect=OSError("emfile"))
                         if fail_selector else mock.patch.object(handler_body, "_STOP_POLL_S", 0.05)):
                    sock = socket.create_connection(("127.0.0.1", self.port), timeout=10)
                    try:
                        head = (
                            "POST /v1/completions/stream HTTP/1.1\r\n"
                            f"Host: 127.0.0.1:{self.port}\r\n"
                            "Content-Type: application/x-ndjson\r\n"
                            "Transfer-Encoding: chunked\r\n\r\n"
                        ).encode()
                        part = ndjson(REQUEST, {"prompt_tokens": [65]})
                        sock.sendall(head + hex(len(part))[2:].encode() + b"\r\n" + part + b"\r\n")
                        data = b""
                        while True:
                            piece = sock.recv(65536)
                            if not piece:
                                break
                            data += piece
                        blob, _, rest = data.partition(b"\r\n\r\n")
                        self.assertEqual(int(blob.split(b" ")[1]), 400)
                        self.assertIn("error", json.loads(rest))
                        self.assertEqual(len(feed_threads), 1)
                        feed_threads[0].join(timeout=1.5)
                        self.assertFalse(feed_threads[0].is_alive())
                    finally:
                        sock.close()
                self.assertTrue(request_done.wait(timeout=2.0))
                for th in watch_threads:
                    th.join(timeout=1.5)
                    self.assertFalse(th.is_alive())
                self.assertEqual(server_errors, [])

    def test_split_chunks_do_not_leave_watcher_racing_finish(self):
        server_errors, feed_threads, watch_threads, request_done = self._track_server_lifecycle()
        status, _, rest = self.post(
            None,
            parts=[ndjson(REQUEST), ndjson({"prompt": "A"}), ndjson({"prompt": "B"})],
            pauses=[0.05, 0.05],
        )
        evs, _, done = self.events(rest)
        self.assertEqual(status, 200)
        self.assertEqual("".join(e["text"] for e in evs if "text" in e), "onetwo")
        self.assertTrue(done)
        self.assertTrue(request_done.wait(timeout=2.0))
        self.assertEqual(len(feed_threads), 1)
        self.assertEqual(len(watch_threads), 1)
        self.assertFalse(feed_threads[0].is_alive())
        self.assertFalse(watch_threads[0].is_alive())
        self.assertEqual(server_errors, [])

    def test_delayed_chunks_succeed_when_socketpair_and_selector_fail(self):
        server_errors, feed_threads, watch_threads, request_done = self._track_server_lifecycle()
        with mock.patch.object(handler_body.socket, "socketpair", side_effect=OSError("unavailable")), \
                mock.patch.object(handler_body.selectors, "DefaultSelector", side_effect=OSError("emfile")):
            status, _, rest = self.post(
                None,
                parts=[ndjson(REQUEST), ndjson({"prompt": "A"}), ndjson({"prompt": "B"})],
                pauses=[0.15, 0.15],
            )
        evs, _, done = self.events(rest)
        self.assertEqual(status, 200)
        self.assertEqual("".join(e["text"] for e in evs if "text" in e), "onetwo")
        self.assertTrue(done)
        self.assertTrue(request_done.wait(timeout=2.0))
        self.assertEqual(len(feed_threads), 1)
        self.assertEqual(len(watch_threads), 1)
        self.assertFalse(feed_threads[0].is_alive())
        self.assertFalse(watch_threads[0].is_alive())
        self.assertEqual(server_errors, [])

    def test_finish_hands_off_rfile_when_background_reader_does_not_exit(self):
        Handler = handler.make_handler(self.svc)
        h = Handler.__new__(Handler)
        started = threading.Event()
        release = threading.Event()
        recv_called = []

        class FakeFile:
            def __init__(self):
                self.closed = False

            def flush(self):
                pass

            def close(self):
                self.closed = True

        class FakeSock:
            def shutdown(self, how):
                pass

            def settimeout(self, val):
                pass

            def recv(self, size):
                recv_called.append(size)
                return b""

        class BlockingSource:
            def __iter__(self):
                return self

            def __next__(self):
                started.set()
                release.wait(timeout=5.0)
                raise StopIteration

            def close(self):
                pass

        h.wfile = FakeFile()
        h.rfile = FakeFile()
        h.connection = FakeSock()
        inp = InputStream()
        h._start_body_feed(inp, BlockingSource())
        self.assertTrue(started.wait(timeout=2.0))
        with mock.patch.object(handler_body, "CLOSE_DRAIN_S", 0.05):
            h.finish()
        self.assertTrue(h.wfile.closed)
        self.assertFalse(h.rfile.closed)
        self.assertEqual(recv_called, [])
        release.set()
        deadline = time.monotonic() + 2.0
        while not h.rfile.closed and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertTrue(h.rfile.closed)

    def test_a_tls_upload_queues_then_streams_past_the_watchers_probe(self):
        """Over HTTPS: a chunk that queues while the watcher is live and one uploaded mid-session must
        both reach the engine - the watcher's probe of unread bytes must not consume them."""
        d = Path(self.enterContext(tempfile.TemporaryDirectory()))
        cert_path, key_path = write_pair(d)
        self.httpd.tls_context = load_tls_context(cert_path, key_path).context
        router = self.httpd.router
        router.max_queue = 1              # a generation turn waits for a slot: the held one queues the request
        held = router.join(self.svc, generation=True)
        probed, entered, release = threading.Event(), threading.Event(), threading.Event()
        orig_gone, orig_push = handler_body._client_gone, handler_body.BodyInputStream.push

        def noted_gone(sock, *args, **kwargs):
            try:
                return orig_gone(sock, *args, **kwargs)
            finally:
                probed.set()

        def gated_push(stream, item):
            orig_push(stream, item)
            entered.set()
            if not release.wait(5):
                raise RuntimeError("the test never released the input push")

        try:
            with mock.patch.object(handler_body, "_client_gone", noted_gone), \
                    mock.patch.object(handler_body.BodyInputStream, "push", gated_push):
                with self._upload_socket(len(ndjson(REQUEST)), True, strict_client(cert_path)) as sock:
                    self._upload_part(sock, ndjson(REQUEST), True)
                    with router.cv:
                        self.assertTrue(router.cv.wait_for(lambda: bool(router.queue), timeout=5),
                                        "the request never queued behind the held turn")
                    self._upload_part(sock, ndjson({"prompt": "A"}), True)
                    self.assertTrue(probed.wait(5), "the watcher never probed the queued chunk")
                    probed.clear()
                    router.leave(held)
                    self.assertTrue(entered.wait(5), "the session never took the queued chunk")
                    self._upload_part(sock, ndjson({"prompt": "B"}), True)
                    sock.sendall(b"0\r\n\r\n")
                    self.assertTrue(probed.wait(5), "the watcher never probed the trailing chunk")
                    release.set()
                    data = b""
                    while b"data: [DONE]" not in data:
                        piece = sock.recv(65536)
                        if not piece:
                            break
                        data += piece
                blob, _, rest = data.partition(b"\r\n\r\n")
                status = int(blob.split(b" ")[1])
                evs, _, done = self.events(rest)
                self.assertEqual(status, 200)
                self.assertEqual("".join(e["text"] for e in evs if "text" in e), "onetwo")
                self.assertEqual([e["chunk"] for e in evs if "chunk" in e and "done" in e], [0, 1])
                self.assertTrue(done, "the session never ended with [DONE]")
                sessions = [e["done"] for e in evs if "done" in e and "chunk" not in e]
                self.assertEqual([s["chunks"] for s in sessions], [2])
                self.assertEqual([list(r[0]) for r in self.engine.requests],
                                 [list(self.tok.encode("A")), list(self.tok.encode("AoneB"))])
        finally:
            release.set()
            router.leave(held)


if __name__ == "__main__":
    unittest.main()