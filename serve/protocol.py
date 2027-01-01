"""The engine protocol's streaming input: a request's prompt arrives as a stream of chunks.

The counterpart of vLLM's vllm/engine/protocol.py (StreamingInput, and generate() taking an
AsyncGenerator[StreamingInput, None] for multi-turn streaming sessions): each StreamingInput chunk
continues the session's context, and the session ends when the stream closes and its last chunk has
finished generating (serve.service_stream.ServiceStream.run_stream runs such a session).

Basalt's server is threaded, not asyncio, so the stream is synchronous and thread-safe: any thread
pushes chunks (an HTTP handler reading a chunked body, a test, or feed()/from_async() from an
iterator or an async generator), and the request's own thread consumes them with get()/chunks().
"""
from __future__ import annotations

import asyncio
import collections
import threading
import time
from dataclasses import dataclass


@dataclass(slots=True)
class StreamingInput:
    """One chunk of a streaming request's input.

    `prompt`: the chunk's text, or its token ids (a session's chunks are one or the other).
    `sampling`: the chunk's sampling overrides, merged over the request's for this chunk only;
    `max_new` among them caps this chunk's generation. None: the request's sampling stands.
    `multi_modal_data`: the chunk's image, {"image": "data:..."} - a token-id chunk only, one image,
    a data URI (vLLM's TokensPrompt.multi_modal_data). The chunk's ids carry the model's vision
    wrapper with one pad where the image belongs; a dialect with a closing image marker requires it
    immediately after the pad. The session encodes the image and expands the pad to the encoder's token count.
    """

    prompt: str | list[int]
    sampling: dict | None = None
    multi_modal_data: dict | None = None


def validate_multi_modal_data(mm) -> None:
    """Validate the one-image data-URI shape shared by HTTP and direct stream callers."""
    if not isinstance(mm, dict) or set(mm) != {"image"} or not isinstance(mm["image"], str):
        raise ValueError('multi_modal_data: {"image": "data:..."} - one image, a data URI')
    if not mm["image"].startswith("data:"):
        raise ValueError("multi_modal_data: this route reads data: URIs only")


class StreamError(Exception):
    """A streaming input's base error."""


class StreamClosed(StreamError):
    """A chunk was pushed to a stream the producer already closed."""


class StreamCancelled(StreamError):
    """The stream was cancelled: the consumer stops at its next chunk, and a push is refused."""


class StreamTimeout(StreamError):
    """No chunk arrived within the wait's time (get/chunks with a timeout)."""


def _normalize(item) -> StreamingInput:
    """A pushed item as a StreamingInput: text, token ids, or a StreamingInput as it is."""
    if isinstance(item, StreamingInput):
        return item
    if isinstance(item, str) or (isinstance(item, list) and all(isinstance(t, int) and not isinstance(t, bool)
                                                               for t in item)):
        return StreamingInput(item)
    raise TypeError("a streaming input's chunk is text, a list of token ids, or a StreamingInput")


class InputStream:
    """A stream of StreamingInput chunks: the producer pushes, the request's thread consumes.

    The producer side: push() per chunk, then close() when the session's input is done, or cancel()
    to stop the session at its next chunk. The consumer side: get() for the next chunk (None once the
    stream is closed and drained), chunks() to iterate, text() to read a text session whole.
    feed() and from_async() pump an iterator or an async generator into the stream on their own.
    """

    def __init__(self):
        self._cv = threading.Condition()
        self._chunks = collections.deque()
        self._closed = False
        self._cancelled = False
        self._error: BaseException | None = None

    @property
    def closed(self) -> bool:
        with self._cv:
            return self._closed

    @property
    def cancelled(self) -> bool:
        with self._cv:
            return self._cancelled

    # the producer side

    def push(self, item) -> None:
        """One chunk: text, token ids, or a StreamingInput. StreamClosed once closed, StreamCancelled once
        cancelled (the session has ended; a chunk already sent precedes the stop)."""
        self._push(_normalize(item))

    def _push(self, chunk) -> None:
        with self._cv:
            if self._cancelled:
                raise StreamCancelled("the input stream was cancelled")
            if self._closed:
                raise StreamClosed("the input stream is closed")
            self._chunks.append(chunk)
            self._cv.notify_all()

    def close(self) -> None:
        """The input is done: the consumer reads what is left, then the stream ends. Idempotent."""
        with self._cv:
            self._closed = True
            self._cv.notify_all()

    def cancel(self) -> None:
        """Stop the session: the consumer raises StreamCancelled at its next chunk, pending ones are dropped.
        Idempotent."""
        with self._cv:
            self._cancelled = True
            self._chunks.clear()
            self._cv.notify_all()

    def _fail(self, exc: BaseException) -> None:
        """A pump died: the consumer reads the chunks that arrived, then raises the pump's own exception."""
        with self._cv:
            self._error = exc
            self._cancelled = True
            self._cv.notify_all()

    # the consumer side

    def failed_with(self, exc: BaseException) -> bool:
        """Whether exc is the error handed off by the producer."""
        with self._cv:
            return self._error is exc

    def get(self, timeout: float | None = None):
        """The next chunk, or None once the stream is closed and drained. StreamTimeout when `timeout`
        passes with nothing arriving; StreamCancelled when the stream was cancelled; a pump's own
        exception once the chunks it pushed are read. Waits while the producer is slow."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cv:
            while True:
                if self._chunks:
                    return self._chunks.popleft()
                if self._error is not None:
                    raise self._error
                if self._cancelled:
                    raise StreamCancelled("the input stream was cancelled")
                if self._closed:
                    return None
                if deadline is None:
                    self._cv.wait()
                else:
                    left = deadline - time.monotonic()
                    if left <= 0:
                        raise StreamTimeout("no input chunk arrived")
                    self._cv.wait(left)

    def chunks(self, timeout: float | None = None):
        """The chunks as they arrive, until the stream closes and drains (get's errors pass through)."""
        while True:
            chunk = self.get(timeout=timeout)
            if chunk is None:
                return
            yield chunk

    def text(self, timeout: float | None = None) -> str:
        """A text session read whole: its chunks' text joined, once the stream has closed and drained.
        TypeError when a chunk carries token ids."""
        out = []
        for chunk in self.chunks(timeout=timeout):
            if not isinstance(chunk.prompt, str):
                raise TypeError("text() reads a text session; the stream carried token ids")
            out.append(chunk.prompt)
        return "".join(out)

    # pumps

    def feed(self, source) -> "InputStream":
        """Pump `source` (any iterable of chunks) into the stream on a thread: close() when it ends,
        the pump's exception to the consumer when it dies. The stream itself, for chaining."""
        def pump():
            try:
                for item in source:
                    if not _push_or_stop(self, item):
                        return
                self.close()
            except BaseException as exc:      # noqa: BLE001 - handed to the consumer at its next get
                self._fail(exc)
        threading.Thread(target=pump, daemon=True, name="input-feed").start()
        return self

    @classmethod
    def from_async(cls, agen) -> "InputStream":
        """Bridge an async generator of chunks (vLLM's AsyncGenerator[StreamingInput, None] shape): it is
        pumped on a thread of its own, closed when it ends, its exception to the consumer when it dies.
        The generator must not be bound to another event loop (it is first awaited on the pump's)."""
        stream = cls()

        async def pump():
            try:
                async for item in agen:
                    if not _push_or_stop(stream, item):
                        return
                stream.close()
            except BaseException as exc:      # noqa: BLE001 - handed to the consumer at its next get
                stream._fail(exc)

        def run():
            try:
                asyncio.run(pump())
            except BaseException as exc:      # the loop itself failed (the generator was bound elsewhere)
                stream._fail(exc)

        threading.Thread(target=run, daemon=True, name="input-async").start()
        return stream

    def __enter__(self) -> "InputStream":
        return self

    def __exit__(self, *exc) -> bool:
        self.close()
        return False


def _push_or_stop(stream: InputStream, item) -> bool:
    """Push a chunk, or False when the consumer closed or cancelled the stream: the pump stops quietly."""
    try:
        stream.push(item)
        return True
    except (StreamClosed, StreamCancelled):
        return False