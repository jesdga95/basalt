"""Reading a request's body (plain and chunked, with the size and time limits) and watching its client."""
from __future__ import annotations

import io
import json
import math
import re
import select
import selectors
import socket
import threading
import time
from tempfile import SpooledTemporaryFile

from serve.engine.process import WakeEvent
from serve.protocol import InputStream, StreamCancelled, StreamClosed


def _client_gone(sock, body_reading: bool = False, rfile=None) -> bool:
    # A TLS socket answers a TCP end and a close_notify through peer_closed, under its lock. A body still being
    # read is answered by that probe alone: a FIN behind its pending bytes is the reader's end, not a cancellation.
    if hasattr(sock, "peer_closed"):
        if body_reading:
            gone = sock.peer_closed(body_reading=True)
        else:
            gone = sock.peer_closed() or _peer_end_behind(sock)
    else:
        # A plain socket peeks the descriptor without consuming: nothing there at all is a hang-up.
        flags = socket.MSG_PEEK | getattr(socket, "MSG_DONTWAIT", 0)
        peeked = socket.socket.recv(sock, 1, flags) if isinstance(sock, socket.socket) else sock.recv(1, flags)
        gone = peeked == b"" or _peer_end_behind(sock)
    if not gone or not body_reading or rfile is None:
        return gone
    # rfile's buffer can still hold body bytes the socket no longer has: they are the reader's to deliver, so a raw
    # EOF behind them defers. The peek stays in memory — readinto answers 0 under the watcher's flag, so an empty
    # buffer never reaches the socket, the lock or a wait.
    raw = getattr(rfile, "raw", None)
    if not isinstance(raw, _Deadline) or rfile.closed:
        return gone
    raw._peeking = True
    try:
        return not rfile.peek(1)
    finally:
        raw._peeking = False


def _peer_end_behind(sock) -> bool:
    """True when a FIN or an error sits behind unread trailing bytes. The probe looks without consuming, so a
    pipelined request survives and the socket's blocking mode is unchanged."""
    if hasattr(select, "POLLRDHUP"):
        probe = select.poll()
        probe.register(sock, select.POLLRDHUP)
        return any(mask & (select.POLLRDHUP | select.POLLHUP | select.POLLERR) for _, mask in probe.poll(0))
    return False


class BadBody(Exception):
    """A request body that cannot be read (malformed or oversized): the status and the sentence."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


_INPUT_SPOOL_MEMORY = 64 << 10


class _LineSpool:
    """Raw NDJSON pending in the HTTP input queue. InputStream serializes all accesses."""

    def __init__(self):
        self.file = SpooledTemporaryFile(max_size=_INPUT_SPOOL_MEMORY, mode="w+b")
        self.head = self.tail = 0

    def __bool__(self):
        return self.head < self.tail

    def append(self, line: bytes) -> None:
        try:
            if self.tail + len(line) + 1 > _INPUT_SPOOL_MEMORY:
                self.file.rollover()    # roll before writing a large record to the memory spool
            self.file.seek(self.tail)
            self.file.write(line)
            self.file.write(b"\n")
            self.tail = self.file.tell()
        except OSError as e:
            raise BadBody(500, "could not buffer the streaming input") from e

    def popleft(self) -> bytes:
        try:
            self.file.seek(self.head)
            line = self.file.readline(self.tail - self.head)
            if not line.endswith(b"\n"):
                raise OSError("incomplete buffered line")
            self.head = self.file.tell()
            if self.head == self.tail:
                self.file.seek(0)
                self.file.truncate()
                self.head = self.tail = 0
            return line[:-1]
        except OSError as e:
            raise BadBody(500, "could not read the buffered streaming input") from e

    def clear(self) -> None:
        self.head = self.tail = 0
        try:
            self.file.close()
        except OSError:
            pass


class BodyInputStream(InputStream):
    """Spool input to let an upload finish even while the caller is still waiting to read its response.
    Decode only the next queued line, so a stalled reply does not retain the decoded request body."""

    def __init__(self, decode):
        super().__init__()
        self._chunks = _LineSpool()
        self._decode = decode

    def push(self, item: bytes) -> None:
        self._push(item)

    def get(self, timeout: float | None = None):
        line = super().get(timeout)
        return None if line is None else self._decode(line)


def _size_text(n: int) -> str:
    return f"{n >> 20} MiB" if n >= 1 << 20 else f"{n >> 10} KiB"


def _checked_max_tokens(req: dict, *keys: str) -> int:
    """Validate max_completion_tokens / max_tokens (int, not bool; None/0/-1 = rest of context)."""
    picked = 0
    for key in keys:
        v = req.get(key)
        if v is None:
            continue
        if isinstance(v, bool) or not isinstance(v, int):
            raise ValueError(f"{key}: expected an integer, not {v!r}")
        if v < -1:
            raise ValueError(f"{key}: expected an integer >= -1, not {v!r}")
        if not picked and v:
            picked = v
    return picked


JSON_MAX_DEPTH = 100      # the nesting a request's JSON may hold: the walkers that read it recurse


def _json_depth(value) -> int:
    """The nesting depth of a parsed JSON value, walked with a stack of iterators (a recursive walk would
    itself overflow on the bodies this bounds)."""
    if not isinstance(value, (dict, list)):
        return 0
    deepest = depth = 1
    stack = [iter(value.values() if isinstance(value, dict) else value)]
    while stack:
        for child in stack[-1]:
            if isinstance(child, (dict, list)):
                depth += 1
                deepest = max(deepest, depth)
                stack.append(iter(child.values() if isinstance(child, dict) else child))
                break
        else:
            stack.pop()
            depth -= 1
    return deepest


def _finite_float(text: str) -> float:
    """Reject JSON numbers outside the finite range the server can echo."""
    value = float(text)
    if not math.isfinite(value):
        if len(text) > 64:
            text = text[:64] + "..."
        raise ValueError(f"{text} is not a finite JSON number")
    return value


def _reject_constant(text: str) -> float:
    """JSON's parse_constant hook: NaN and Infinity are not JSON."""
    raise ValueError(f"not valid JSON: {text}")


def _json_object(body: bytes) -> dict:
    """A request body as a JSON object: the body's own JSON error (a ValueError, its message as it was),
    "send a JSON object" for JSON that is not an object, or a ValueError for JSON the walkers that read a
    request could not survive."""
    try:
        req = json.loads(body, parse_float=_finite_float, parse_constant=_reject_constant)
    except RecursionError:
        raise ValueError("the request body nests too deeply") from None
    if not isinstance(req, dict):
        raise ValueError("send a JSON object")
    if _json_depth(req) > JSON_MAX_DEPTH:
        raise ValueError(f"the request body nests more than {JSON_MAX_DEPTH} levels deep")
    return req


def _clean_log_token(text: str, limit: int = 64) -> str:
    """Strip ASCII control characters and bound length before printing an untrusted identifier."""
    clean = re.sub(r"[\x00-\x1f\x7f]+", " ", text).strip()
    return clean[:limit] + ("..." if len(clean) > limit else "")


_UNREAD_BACKOFF_S = 0.5                             # wait before re-peeking a socket that still holds unread bytes
# The whole time a request line and its headers have to arrive in, from the connection's start. They come before any
# authentication and a client has no reason to send them slowly; the per-read deadline (handler.HTTP_BODY_S) alone
# lets one that sends a byte per read hold its thread for as long as it likes.
HTTP_HEAD_S = 30.0
CLOSE_DRAIN_S = 0.5
CLOSE_DRAIN_MAX = 64 << 10
_STOP_POLL_S = 0.05


class _Deadline(io.RawIOBase):
    """The read side of a connection, with an optional time (`deadline`, monotonic) after which a read is a timeout.
    A read waits for the shorter of the connection's own timeout and what is left of it."""

    def __init__(self, raw, sock, deadline: float | None):
        self.raw, self.sock, self.deadline = raw, sock, deadline
        self._stop = None
        self._peeking = False

    def set_stop(self, stop_event: threading.Event | None, stop_r=None, read_lock: threading.Lock | None = None) -> None:
        self._stop = None if stop_event is None else (stop_event, stop_r, read_lock)

    def readable(self) -> bool:
        return True

    def _read_raw(self, buffer) -> int:
        if self.deadline is None:
            return self.raw.readinto(buffer)
        left = self.deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("the read deadline passed")
        timeout = self.sock.gettimeout()
        self.sock.settimeout(left if timeout is None else min(timeout, left))
        try:
            return self.raw.readinto(buffer)
        finally:
            self.sock.settimeout(timeout)

    def _wait_readable(self, stop_event: threading.Event, stop_r, wait: float | None) -> bool | None:
        if stop_r is not None:
            try:
                with selectors.DefaultSelector() as sel:
                    sel.register(stop_r, selectors.EVENT_READ)
                    sel.register(self.sock, selectors.EVENT_READ)
                    events = sel.select(timeout=wait)
            except (OSError, ValueError, TypeError):
                events = None
            if events is not None:
                if not events:
                    raise TimeoutError("timed out")
                return not (stop_event.is_set() or any(key.fileobj is stop_r for key, _ in events))
        end = None if wait is None else time.monotonic() + wait
        if hasattr(select, "poll"):
            try:
                poller = select.poll()
                poller.register(self.sock, select.POLLIN)
                if stop_r is not None:
                    poller.register(stop_r, select.POLLIN)
                sock_fd = self.sock.fileno()
                while not stop_event.is_set():
                    if end is None:
                        step_ms = int(_STOP_POLL_S * 1000) if stop_r is None else None
                    else:
                        left = end - time.monotonic()
                        if left <= 0:
                            break
                        step_ms = max(1, int((min(_STOP_POLL_S, left) if stop_r is None else left) * 1000))
                    ready = poller.poll(step_ms)
                    if ready:
                        if stop_event.is_set():
                            return False
                        return any(fd == sock_fd for fd, _ in ready) and (
                            stop_r is None or not any(fd != sock_fd for fd, _ in ready)
                        )
                else:
                    return False
            except (OSError, ValueError, TypeError):
                pass
            else:
                raise TimeoutError("timed out")
        readers = [self.sock] if stop_r is None else [self.sock, stop_r]
        try:
            while not stop_event.is_set():
                if end is None:
                    step = _STOP_POLL_S if stop_r is None else None
                else:
                    left = end - time.monotonic()
                    if left <= 0:
                        break
                    step = min(_STOP_POLL_S, left) if stop_r is None else left
                ready, _, _ = select.select(readers, [], [], step)
                if ready:
                    if stop_event.is_set() or (stop_r is not None and stop_r in ready):
                        return False
                    return True
            else:
                return False
        except (OSError, ValueError, TypeError):
            return None
        raise TimeoutError("timed out")

    def readinto(self, buffer) -> int:
        # Under the watcher's peek flag an empty buffer is the end: answer 0, never a socket read, a lock or a wait.
        if self._peeking:
            return 0
        stop = self._stop
        if stop is not None:
            stop_event, stop_r, read_lock = stop
            if stop_event.is_set():
                return 0
            timeout = self.sock.gettimeout()
            pending = getattr(self.sock, "pending", None)
            if timeout != 0 and not (callable(pending) and pending() > 0):
                if self.deadline is not None:
                    left = self.deadline - time.monotonic()
                    if left <= 0:
                        raise TimeoutError("the read deadline passed")
                    wait = left if timeout is None else min(timeout, left)
                else:
                    wait = timeout
                ready = self._wait_readable(stop_event, stop_r, wait)
                if ready is False:
                    return 0
                if ready is True and read_lock is not None:
                    with read_lock:
                        if stop_event.is_set():
                            return 0
                        return self._read_raw(buffer)
            elif read_lock is not None:
                with read_lock:
                    if stop_event.is_set():
                        return 0
                    return self._read_raw(buffer)
        return self._read_raw(buffer)

    def close(self) -> None:
        try:
            self.raw.close()
        finally:
            super().close()


def body_reading(shared):
    """The mixin over make_handler's shared."""
    class BodyReading:
        """The Handler methods that read the request body and notice the client leaving."""

        def _chunked(self) -> bool:
            """The body is sent as Transfer-Encoding: chunked (it wins over a Content-Length, RFC 9112)."""
            te = self.headers.get("Transfer-Encoding", "") or ""
            return te.split(",")[-1].strip().lower() == "chunked"

        _feed_state = None
        _watch_thread = None
        _sock_read_lock = None
        _body_reading = False

        def _read_lock(self) -> threading.Lock:
            lock = self._sock_read_lock
            if lock is None:
                lock = threading.Lock()
                self._sock_read_lock = lock
            return lock

        def setup(self):
            """The request's reads carry the head's deadline until its headers are in (parse_request). The server
            computes it as the connection began when a TLS handshake spends part of the budget; else it starts here."""
            super().setup()
            self._sock_read_lock = threading.Lock()
            deadline = getattr(self.server, "_head_deadlines", {}).pop(id(self.connection), None)
            if deadline is None:
                deadline = time.monotonic() + HTTP_HEAD_S
            self.rfile = io.BufferedReader(_Deadline(self.rfile.detach(), self.connection, deadline))

        def _start_body_feed(self, inp, source) -> None:
            lock = threading.Lock()
            done = False
            close_rfile = False
            woken = False
            stop_event = threading.Event()
            rfile = self.rfile
            raw_r = getattr(rfile, "raw", None)
            read_lock = self._read_lock()
            wake_r = wake_w = None
            if raw_r is not None and hasattr(raw_r, "set_stop"):
                try:
                    wake_r, wake_w = socket.socketpair()
                except OSError:
                    wake_r = wake_w = None
                raw_r.set_stop(stop_event, wake_r, read_lock)

            def stop():
                nonlocal woken
                stop_event.set()
                with lock:
                    if not woken and wake_w is not None:
                        woken = True
                        try:
                            wake_w.send(b"\x00")
                        except OSError:
                            pass

            def hand_off() -> bool:
                nonlocal close_rfile
                with lock:
                    if not done and thread.is_alive():
                        close_rfile = True
                        return True
                return False

            def pump():
                nonlocal done, wake_r, wake_w
                try:
                    for item in source:
                        try:
                            inp.push(item)
                        except (StreamClosed, StreamCancelled):
                            return
                    inp.close()
                except BaseException as exc:
                    inp._fail(exc)
                finally:
                    try:
                        close_source = getattr(source, "close", None)
                        if close_source is not None:
                            close_source()
                    finally:
                        if raw_r is not None and hasattr(raw_r, "set_stop"):
                            raw_r.set_stop(None, None, None)
                        with lock:
                            done = True
                            should_close_rfile = close_rfile
                            w_r, w_w = wake_r, wake_w
                            wake_r = wake_w = None
                        for s in (w_r, w_w):
                            if s is not None:
                                try:
                                    s.close()
                                except OSError:
                                    pass
                        if should_close_rfile:
                            try:
                                if not getattr(rfile, "closed", False):
                                    rfile.close()
                            except OSError:
                                pass

            thread = threading.Thread(target=pump, daemon=True, name="input-feed")
            try:
                thread.start()
            except BaseException:
                if raw_r is not None and hasattr(raw_r, "set_stop"):
                    raw_r.set_stop(None, None, None)
                for s in (wake_r, wake_w):
                    if s is not None:
                        try:
                            s.close()
                        except OSError:
                            pass
                raise
            self._feed_state = (thread, stop, hand_off)

        def _stop_body_feed(self) -> None:
            feed_state = getattr(self, "_feed_state", None)
            if feed_state is not None:
                feed_state[1]()

        def finish(self):
            feed_state = getattr(self, "_feed_state", None)
            self._feed_state = None
            watch_thread = getattr(self, "_watch_thread", None)
            self._watch_thread = None
            watch_done = getattr(self, "watch_done", None)
            rfile_handed_off = False
            watch_alive = False
            wfile = getattr(self, "wfile", None)
            rfile = getattr(self, "rfile", None)
            try:
                if wfile is not None and not getattr(wfile, "closed", False):
                    try:
                        wfile.flush()
                    except OSError:
                        pass
                if watch_done is not None:
                    watch_done.set()
                sock = getattr(self, "connection", None)
                if sock is not None and hasattr(sock, "close_notify"):
                    sock.close_notify()
                shut_ok = False
                if sock is not None and hasattr(sock, "shutdown"):
                    try:
                        sock.shutdown(socket.SHUT_WR)
                        shut_ok = True
                    except (OSError, AttributeError):
                        pass
                has_work = shut_ok or feed_state is not None or watch_thread is not None
                deadline = time.monotonic() + CLOSE_DRAIN_S if has_work else 0.0
                if feed_state is not None:
                    thread, stop, hand_off = feed_state
                    stop()
                    if thread.is_alive():
                        thread.join(timeout=max(0.0, deadline - time.monotonic()))
                    rfile_handed_off = hand_off()
                if watch_thread is not None:
                    if watch_thread.is_alive():
                        watch_thread.join(timeout=max(0.0, deadline - time.monotonic()))
                    watch_alive = watch_thread.is_alive()
                if shut_ok and not rfile_handed_off and not watch_alive:
                    try:
                        drained = 0
                        while drained < CLOSE_DRAIN_MAX:
                            left = deadline - time.monotonic()
                            if left <= 0:
                                break
                            sock.settimeout(left)
                            chunk = sock.recv(min(4096, CLOSE_DRAIN_MAX - drained))
                            if not chunk:
                                break
                            drained += len(chunk)
                    except (OSError, AttributeError):
                        pass
            finally:
                if wfile is not None:
                    try:
                        if not getattr(wfile, "closed", False):
                            wfile.close()
                    except OSError:
                        pass
                if not rfile_handed_off and rfile is not None:
                    try:
                        if not getattr(rfile, "closed", False):
                            rfile.close()
                    except OSError:
                        pass

        def parse_request(self):
            try:
                return super().parse_request()
            finally:
                self.rfile.raw.deadline = None

        def _read(self, n: int, *, available: bool = False) -> bytes:
            """Read up to n available bytes for streaming payloads, otherwise read n bytes. The socket timeout
            becomes a 408 rather than holding the thread for the life of the server."""
            try:
                return self.rfile.read1(n) if available else self.rfile.read(n)
            except (TimeoutError, OSError) as e:
                self.close_connection = True
                raise BadBody(408, "the request body stopped arriving") from e

        def _readline(self, n: int) -> bytes:
            """rfile.readline under the same deadline."""
            try:
                return self.rfile.readline(n)
            except (TimeoutError, OSError) as e:
                self.close_connection = True
                raise BadBody(408, "the request body stopped arriving") from e

        def _awaits_continue(self) -> bool:
            """Whether the client keeps its body back until it is asked for it (Expect: 100-continue: curl above 1 MiB, .NET
            Framework). A body that has begun to arrive needs no asking, and .NET, once asked, waits on every later request."""
            if (self.headers.get("Expect") or "").strip().lower() != "100-continue" or self.request_version < "HTTP/1.1":
                return False
            timeout = self.connection.gettimeout()
            self.connection.settimeout(0)
            try:
                return not self.rfile.peek(1)
            finally:
                self.connection.settimeout(timeout)

        def _send_continue(self) -> None:
            """Ask such a client for its body. Unasked it waits, a second in curl's case, and then sends it anyway."""
            if self._awaits_continue():
                self.wfile.write(b"HTTP/1.1 100 Continue\r\n\r\n")

        def _read_chunked(self, limit: int, keep: bool = True) -> bytes:
            """Decode a chunked body: at most `limit` bytes (413 beyond it; the size is checked before a chunk is
            read, so a huge announced chunk is never allocated), 400 for a malformed one. keep=False drops it."""
            self._send_continue()
            parts, total = [], 0
            while True:
                line = self._readline(1025)
                if not line.endswith(b"\n"):
                    raise BadBody(400, "malformed chunked request body")
                try:
                    size = int(line.split(b";", 1)[0].strip(), 16)
                except ValueError:
                    raise BadBody(400, "malformed chunk size in the request body") from None
                if size < 0:
                    raise BadBody(400, "malformed chunk size in the request body")
                if size == 0:
                    for i in range(65):                      # at most 64 trailer fields and the terminator
                        trailer = self._readline(8193)
                        if trailer == b"\r\n":
                            return b"".join(parts)
                        if i == 64 or len(trailer) > 8192 or not trailer.endswith(b"\r\n"):
                            break
                    raise BadBody(400, "incomplete or oversized chunk trailers")
                total += size
                if total > limit:
                    self.close_connection = True
                    raise BadBody(413, f"the request body is larger than {_size_text(limit)}")
                left = size
                while left > 0:
                    piece = self._read(min(left, 1 << 20))
                    if not piece:
                        raise BadBody(400, "the chunked request body ended early")
                    left -= len(piece)
                    if keep:
                        parts.append(piece)
                if self._read(2) != b"\r\n":
                    raise BadBody(400, "malformed chunked request body")

        def _body(self, limit: int | None = None) -> bytes:
            """The request body, chunked or by Content-Length, at most `limit` (default shared.max_payload) bytes."""
            self._body_read = True                     # from here the body is not read again: a drain after this
                                                       # point has nothing left to read
            limit = shared.max_payload if limit is None else min(limit, shared.max_payload)
            if self._chunked():
                return self._read_chunked(limit)
            try:
                length = int(self.headers.get("Content-Length", 0))
            except ValueError:
                raise BadBody(400, "invalid Content-Length") from None
            if length < 0:
                raise BadBody(400, "invalid Content-Length")
            if length > limit:
                self.close_connection = True
                raise BadBody(413, f"the request body is larger than {_size_text(limit)}")
            self._send_continue()
            body = self._read(length)
            if len(body) != length:
                raise BadBody(400, "the request body ended before Content-Length bytes arrived")
            return body

        def _body_lines(self, limit: int | None = None):
            """The request body as a stream of lines, as they arrive: chunked or by Content-Length, decoded and
            split on newlines (the NDJSON framing of /v1/completions/stream, whose session reads the body while
            the producer still sends). At most `limit` bytes whole (413 beyond it, an announced chunk checked
            before it is read); BadBody 400 for a malformed framing, 408 for a client that stops arriving (the
            reads carry the handler's timeout). The body ends at EOF - the zero-size chunk, or Content-Length
            bytes in - and a last line without its newline is yielded too; a trailing carriage return is
            dropped. The first line read marks the body: a drain after this point has nothing left to read."""
            self._body_read = True
            self._body_reading = True                    # a body read is in flight: the watcher consumes nothing
            limit = shared.max_payload if limit is None else min(limit, shared.max_payload)
            seen = 0                                   # bytes read so far, the framing's size checks count on it

            def pieces():
                nonlocal seen
                if self._chunked():
                    self._send_continue()
                    while True:
                        line = self._readline(1025)
                        if not line.endswith(b"\n"):
                            raise BadBody(400, "malformed chunked request body")
                        try:
                            size = int(line.split(b";", 1)[0].strip(), 16)
                        except ValueError:
                            raise BadBody(400, "malformed chunk size in the request body") from None
                        if size < 0:
                            raise BadBody(400, "malformed chunk size in the request body")
                        if size == 0:
                            for i in range(65):          # at most 64 trailer fields and the terminator
                                trailer = self._readline(8193)
                                if trailer == b"\r\n":
                                    return
                                if i == 64 or len(trailer) > 8192 or not trailer.endswith(b"\r\n"):
                                    break
                            raise BadBody(400, "incomplete or oversized chunk trailers")
                        if seen + size > limit:
                            self.close_connection = True
                            raise BadBody(413, f"the request body is larger than {_size_text(limit)}")
                        left = size
                        while left > 0:
                            piece = self._read(min(left, 1 << 20), available=True)
                            if not piece:
                                raise BadBody(400, "the chunked request body ended early")
                            left -= len(piece)
                            seen += len(piece)
                            yield piece
                        if self._read(2) != b"\r\n":
                            raise BadBody(400, "malformed chunked request body")
                else:
                    try:
                        length = int(self.headers.get("Content-Length", 0))
                    except ValueError:
                        raise BadBody(400, "invalid Content-Length") from None
                    if length < 0:
                        raise BadBody(400, "invalid Content-Length")
                    if length > limit:
                        self.close_connection = True
                        raise BadBody(413, f"the request body is larger than {_size_text(limit)}")
                    self._send_continue()
                    left = length
                    while left > 0:
                        piece = self._read(min(left, 1 << 20), available=True)
                        if not piece:
                            raise BadBody(400, "the request body ended before Content-Length bytes arrived")
                        left -= len(piece)
                        seen += len(piece)
                        yield piece

            # The carry contains no newline. Only search each new piece.
            carry = bytearray()
            for piece in pieces():
                start = 0
                while (end := piece.find(b"\n", start)) != -1:
                    line = piece[start:end]
                    if carry:
                        carry.extend(line)
                        line = bytes(carry)
                        carry.clear()
                    yield line[:-1] if line.endswith(b"\r") else line
                    start = end + 1
                carry.extend(piece[start:])
            self._body_reading = False                   # the body's socket bytes are all read; the carry is memory
            if carry:
                line = bytes(carry)
                carry.clear()
                yield line

        def _is_json_content_type(self) -> bool:
            return (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower() == "application/json"

        def _client_cancel(self) -> threading.Event:
            """The event set when this request's client hangs up, watched from the first call."""
            if self.cancel is None:
                self.cancel = WakeEvent()
                self._watch_client(self.cancel)
            return self.cancel

        def _watch_client(self, cancel: threading.Event) -> None:
            """Cancel the request when its client hangs up: a readable socket with nothing to read is EOF, and a
            body still being read owns the pending bytes. Uses a selector and socketpair to wake on done/cancel
            without polling, and backs off while unread bytes remain in the receive buffer."""
            done = self.watch_done = WakeEvent()
            sock = self.connection
            read_lock = self._read_lock()
            rfile = getattr(self, "rfile", None)

            def watch():
                if done.is_set() or cancel.is_set():
                    return
                sel = wake_r = wake_w = None
                detach_done = detach_cancel = None
                wake_ready = False
                try:
                    wake_r, wake_w = socket.socketpair()
                    sel = selectors.DefaultSelector()
                    sel.register(wake_r, selectors.EVENT_READ)
                    wake_ready = True
                    sel.register(sock, selectors.EVENT_READ)
                    def wake():
                        try:
                            wake_w.send(b"\x00")
                        except OSError:
                            pass
                    done.add_callback(wake)
                    detach_done = lambda: done.remove_callback(wake)
                    if hasattr(cancel, "add_callback"):
                        cancel.add_callback(wake)
                        detach_cancel = lambda: cancel.remove_callback(wake)
                    while not done.is_set() and not cancel.is_set():
                        events = sel.select()
                        if any(key.fileobj is wake_r for key, _ in events):
                            return
                        if any(key.fileobj is sock for key, _ in events):
                            try:
                                with read_lock:
                                    if done.is_set() or cancel.is_set():
                                        return
                                    recheck = sel.select(timeout=0)
                                    if any(key.fileobj is wake_r for key, _ in recheck):
                                        return
                                    if not any(key.fileobj is sock for key, _ in recheck):
                                        continue
                                    gone = _client_gone(sock, body_reading=self._body_reading, rfile=rfile)
                            except BlockingIOError:
                                continue
                            if gone:
                                if not done.is_set():
                                    cancel.set()
                                return
                            # Unread bytes sit in the receive buffer (a body still streaming, trailing data or a
                            # pipelined request): keep watching wake_r while backing off so level-triggered
                            # readiness cannot busy-spin.
                            sel.unregister(sock)
                            if sel.select(timeout=_UNREAD_BACKOFF_S):
                                return
                            if done.is_set() or cancel.is_set():
                                return
                            sel.register(sock, selectors.EVENT_READ)
                    return
                except (ConnectionError, TimeoutError):
                    if not done.is_set():
                        cancel.set()
                    return
                except (OSError, ValueError, TypeError):
                    if wake_ready:
                        return
                finally:
                    if detach_done is not None:
                        detach_done()
                    if detach_cancel is not None:
                        detach_cancel()
                    if sel is not None:
                        try:
                            sel.close()
                        except OSError:
                            pass
                    for s in (wake_r, wake_w):
                        if s is not None:
                            try:
                                s.close()
                            except OSError:
                                pass
                # Fallback if socketpair/selector is unavailable
                while not cancel.is_set() and not done.wait(_UNREAD_BACKOFF_S):
                    try:
                        with read_lock:
                            if done.is_set() or cancel.is_set():
                                return
                            with selectors.DefaultSelector() as probe:
                                probe.register(sock, selectors.EVENT_READ)
                                readable = bool(probe.select(timeout=0))
                            gone = readable and _client_gone(sock, body_reading=self._body_reading, rfile=rfile)
                    except BlockingIOError:
                        gone = False
                    except (ConnectionError, TimeoutError):
                        gone = True
                    except (OSError, ValueError, TypeError):
                        return
                    if gone:
                        if not done.is_set():
                            cancel.set()
                        return

            watch_thread = threading.Thread(target=watch, daemon=True, name="client-watch")
            self._watch_thread = watch_thread
            watch_thread.start()

    return BodyReading
