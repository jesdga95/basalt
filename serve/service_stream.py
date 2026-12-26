"""A streaming-input session: the request's prompt arrives as chunks while the session runs.

The counterpart of vLLM's resumable streaming-input requests (vllm/v1/engine/async_llm.py's
_add_streaming_input_request): each serve.protocol.StreamingInput chunk continues the session's
context - everything fed so far and everything the model wrote - so the engine's session KV lets a
continuation read only its new tokens. The session ends when the input stream closes and its last
chunk has finished generating, or when the request is cancelled.

run_stream yields the raw path's events - ("piece", str) per decoded piece, ("ping", None) as
heartbeat - with ("chunk", (index, done)) at each chunk's end: outputs are not merged across chunk
boundaries, as in vLLM's StreamingInputOutputCollector. One merged ("done", {...}) closes the
session. Each chunk runs through the raw path (ServiceRaw.run_raw) and takes its turn in the queue
like any request; the session's place is held by its KV, not by the FIFO.
"""
from __future__ import annotations

import threading
from typing import Iterator

from serve.prompt import CTX_SLACK, PromptText
from serve.protocol import InputStream, StreamingInput, StreamCancelled, StreamTimeout
from serve.service_core import QUEUE_BEAT_S, _refuse_images
from serve.util.text import stop_strings

INPUT_BEAT_S = QUEUE_BEAT_S      # a session waiting for its next input chunk keeps the stream alive this often
ENDED = ("cancel", "error", "disconnect")     # a chunk that ends this way ends the session


class ServiceStream:
    """Service's streaming-input session: the raw run over a stream of prompt chunks."""

    def run_stream(self, stream: InputStream, max_new: int, sampling: dict | None, cancel: threading.Event,
                   session: str | None = None, live=None, pin_session: bool = False,
                   *, check_override=None) -> Iterator[tuple[str, object]]:
        """Yield ("piece", str) as text arrives, ("ping", None) as heartbeat (also while the producer is slow),
        ("chunk", (index, done)) when a chunk's generation ends (done in the raw path's shape), then
        ("done", {...}) for the session: finish, completion_tokens over all chunks, the last prompt's
        prompt_tokens, chunks (how many ran), reused. `max_new` caps each chunk unless its sampling
        carries `max_new`; the session's chunks are text or token ids, not both. ValueError when the
        stream carried no chunks or mixed the two. If the producer raises StreamTimeout,
        propagate it instead of sending keep-alives for a failed input stream. A token-id chunk may
        carry `multi_modal_data` ({"image": "data:..."}): the session encodes the image and expands
        the caller's one vision pad to the encoder's token count, so prompt_tokens includes the image."""
        mode = None                       # "text" or "ids": the session's chunks are one or the other
        context = ""                      # everything fed so far and everything the model wrote (text mode)
        ids_so_far: list[int] = []        # ... and the session's tokens so far (ids mode)
        index, total, reused = 0, 0, 0
        finish = "stop"
        prompt_tokens = 0
        stopped = None                    # why the session ended, once it does
        for kind, x in self._session_chunks(stream, cancel):
            if kind == "ping":
                yield "ping", None
                continue
            if kind == "end":
                stopped = x
                break
            chunk = x
            prompt = chunk.prompt
            if isinstance(prompt, PromptText):
                prompt = prompt.text
            if mode is None:
                if not isinstance(prompt, (str, list)):
                    raise ValueError("a streaming input's prompt is text or a list of token ids")
                mode = "ids" if isinstance(prompt, list) else "text"
            elif (mode == "ids") != isinstance(prompt, list):
                raise ValueError("a streaming session's chunks are text or token ids, not both")
            if chunk.multi_modal_data is not None and mode != "ids":
                raise ValueError("an image rides a token-id chunk; a text session takes images on the chat route")
            if mode == "ids":
                # a string stop cuts the visible text at a character boundary that need not fall on a token
                # boundary; the ids that continue the session cannot represent that prefix exactly, so an ids
                # session does not take string stops. the terminal stop ids still end each chunk.
                if stop_strings(sampling) or stop_strings(chunk.sampling):
                    raise ValueError("a token-id session does not take string stops: a stop can cut a token, "
                                     "and the session continues with token ids")
            cap = max_new
            own = chunk.sampling
            if own is not None:
                if own.get("max_new") is not None:
                    cap = int(own["max_new"])
                    own = {k: v for k, v in own.items() if k != "max_new"}
            if mode == "ids":
                try:
                    if chunk.multi_modal_data is not None:
                        prompt = self._image_chunk_ids(prompt, chunk.multi_modal_data)
                    ids_so_far = list(prompt) if not index else [*ids_so_far, *prompt]
                    prompt_obj, _, cap = self._fit(ids_so_far, {}, cap)
                except BaseException:
                    self.drop_embeddings()        # an encoded image whose chunk never ran
                    raise
            else:
                context = prompt if not index else context + prompt
                # Only the engine knows the length of the accumulated text after tokenization.
                unset = cap <= 0
                if unset:
                    ctx = self.engine.max_context
                    if ctx <= 0:
                        ctx = getattr(self.engine, "known_ctx", 0)
                    cap = max(1, ctx - CTX_SLACK) if ctx > 0 else 4096
                prompt_obj = PromptText(self.tok, context, (), clip=unset or self.fit_max_tokens)
            chunk_sampling = {**(sampling or {}), **own} if own else sampling
            if own and check_override is not None:
                check_override(chunk_sampling)
            reply: list[str] = []
            gen_ids: list[int] = []
            chunk_done = None
            for rkind, rx in self.run_raw(prompt_obj, cap, chunk_sampling, cancel, session=session, live=live,
                                          pin_session=pin_session, generated=gen_ids):
                if rkind == "done":
                    chunk_done = rx
                    yield "chunk", (index, rx)
                else:
                    if rkind == "piece":
                        reply.append(rx)
                    yield rkind, rx
            self.drop_embeddings()                # run_raw removed the chunk's embeddings file; the next chunk
                                                  # must not hand the engine a stale path
            if mode == "text":
                context += "".join(reply)      # the session's context holds what the model wrote, as in
                                               # vLLM's resumable request: the next chunk reads after it
            else:
                ids_so_far += gen_ids          # ... and in ids mode the reply's own token ids; retokenizing the
                                               # decoded pieces could shift the sequence, so the ids are carried
            index += 1
            total += (chunk_done or {}).get("completion_tokens", 0) or 0
            reused += (chunk_done or {}).get("reused", 0) or 0
            prompt_tokens = (chunk_done or {}).get("prompt_tokens", prompt_tokens)
            finish = (chunk_done or {}).get("finish", "stop")
            if finish in ENDED:
                stopped = finish
                break
        if index == 0:
            if stopped == "cancel":
                yield "done", {"finish": "cancel", "completion_tokens": 0, "prompt_tokens": 0,
                               "chunks": 0, "reused": 0}
                return
            raise ValueError("the input stream carried no chunks")
        if stopped == "cancel":
            finish = "cancel"
        yield "done", {"finish": finish, "completion_tokens": total, "prompt_tokens": prompt_tokens,
                       "chunks": index, "reused": reused}

    def _image_chunk_ids(self, prompt: list[int], mm: dict) -> list[int]:
        """The chunk's ids with its image's pad expanded to the encoder's token count. The caller places the
        model's vision wrapper with one pad where the image belongs (vLLM's TokensPrompt: the prompt carries
        the placeholder, the processor expands it); the image is a data URI, read and encoded through the chat
        path's machinery - the byte budget, the FIFO, the hash cache - and its embeddings file left in
        self.embeddings.path for run_raw to hand the engine. A wrapper that does not match the one image is
        refused, as on the chat path."""
        source = mm["image"]
        if not isinstance(source, str) or not source.startswith("data:"):
            _refuse_images("multi_modal_data: this route reads data: URIs only")
        if self.vision is None:
            _refuse_images("this server was started without image input (--vision), so it cannot read images")
        results, _ = self._encode_media([{"type": "image", "source": source}], [source], [], None)
        return self._expand_images(list(prompt), list(results))

    def _session_chunks(self, stream: InputStream, cancel: threading.Event) -> Iterator[tuple[str, object]]:
        """The session's chunks as ("chunk", StreamingInput), with ("ping", None) keep-alives while the
        producer is slow, then ("end", reason): "closed" when the stream closed and drained, "cancel"
        when the request or the stream was cancelled."""
        while True:
            if cancel.is_set():
                yield "end", "cancel"
                return
            try:
                chunk = stream.get(timeout=INPUT_BEAT_S)
            except StreamTimeout as exc:
                if stream.failed_with(exc):
                    raise
                yield "ping", None
                continue
            except StreamCancelled:
                yield "end", "cancel"
                return
            if chunk is None:
                yield "end", "closed"
                return
            yield "chunk", chunk