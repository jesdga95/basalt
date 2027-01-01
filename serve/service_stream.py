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
from pathlib import Path
from typing import Iterator

from serve.engine.media_file import _unlink_quietly
from serve.prompt import CTX_SLACK, PromptText
from serve.protocol import (InputStream, StreamingInput, StreamCancelled, StreamTimeout,
                            validate_multi_modal_data)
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
        the caller's one vision pad to the encoder's token count, so prompt_tokens includes the image.
        The complete media file is retained between chunks and reused by plain continuations."""
        mode = None                       # "text" or "ids": the session's chunks are one or the other
        context = ""                      # everything fed so far and everything the model wrote (text mode)
        ids_so_far: list[int] = []        # ... and the session's tokens so far (ids mode)
        image_sources: list[str] = []     # every image in prompt order, for rebuilding a full media file
        session_media = None              # the complete MediaFile/MediaManifest for ids_so_far's images
        retired_paths = []                # only paths whose unlink failed; never retain replaced MediaFile objects
        index, total, reused = 0, 0, 0
        finish = "stop"
        prompt_tokens = 0
        stopped = None                    # why the session ended, once it does
        try:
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
                    for k in own:
                        if not isinstance(k, str) or k.startswith("_") or k in ("mongrel_kv", "cache_salt"):
                            raise ValueError(f"sampling.{k}: disallowed override key in input chunk")
                    if own.get("max_new") is not None:
                        cap = int(own["max_new"])
                        own = {k: v for k, v in own.items() if k != "max_new"}
                if mode == "ids":
                    if chunk.multi_modal_data is not None:
                        old_path = Path(session_media) if session_media is not None else None
                        prompt = self._image_chunk_ids(prompt, chunk.multi_modal_data, image_sources)
                        new_media = self.embeddings.path
                        # Commit only after encoding and wrapper validation have succeeded. The new file
                        # contains every prior image as well as this one, in prompt order.
                        image_sources.append(chunk.multi_modal_data["image"])
                        session_media = new_media
                        if old_path is not None and old_path != Path(new_media):
                            try:
                                old_path.unlink(missing_ok=True)
                            except OSError:
                                retired_paths.append(old_path)
                    elif image_sources:
                        if session_media is None:
                            # Do not silently send an image-bearing prompt without media. This is only a
                            # recovery path for an encoder that returned no file; normal chunks retain it.
                            self._encode_image_sources(image_sources)
                            session_media = self.embeddings.path
                        self.embeddings.path = session_media
                    else:
                        self.embeddings.path = None
                    ids_so_far = list(prompt) if not index else [*ids_so_far, *prompt]
                    prompt_obj, _, cap = self._fit(ids_so_far, {}, cap)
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
                keep_embeddings = session_media is not None
                if keep_embeddings:
                    self.embeddings.path = session_media
                raw_kwargs = {"session": session, "live": live, "pin_session": pin_session, "generated": gen_ids}
                if keep_embeddings:
                    raw_kwargs["keep_embeddings"] = True
                try:
                    for rkind, rx in self.run_raw(prompt_obj, cap, chunk_sampling, cancel, **raw_kwargs):
                        if rkind == "done":
                            chunk_done = rx
                            yield "chunk", (index, rx)
                        else:
                            if rkind == "piece":
                                reply.append(rx)
                            yield rkind, rx
                finally:
                    if not keep_embeddings:
                        self.drop_embeddings()
                    # With session media, run_raw deliberately leaves the file alive and its path attached.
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
        finally:
            # The session owns the complete media file, including when the consumer closes the generator
            # early or a later chunk fails. run_raw only removes per-request files when keep_embeddings=False.
            current = getattr(self.embeddings, "path", None)
            self.embeddings.path = None
            for media in (current, session_media, *retired_paths):
                if media is not None:
                    _unlink_quietly(Path(media))

    def _encode_image_sources(self, sources: list[str]) -> list:
        """Encode all of a session's images in prompt order and leave their complete media file attached."""
        results, _ = self._encode_media([{"type": "image", "source": source} for source in sources],
                                        sources, [], None)
        if len(results) != len(sources):
            _refuse_images("the prompt and its images do not match")
        if self.embeddings.path is None:
            _refuse_images("the vision encoder returned no embeddings")
        return results

    def _validate_image_wrapper(self, prompt: list[int]) -> None:
        """Check the caller's one image placeholder before doing any image I/O or encoder work.
        A dialect with an image closing marker requires it immediately after the pad run."""
        pad = self.tok.encode(self.dialect.image_pad, parse_special=True)[0]
        start = self.tok.encode(self.dialect.image_start, parse_special=True)[0] if self.dialect.image_start else None
        end_tag = getattr(self.dialect, "image_end", "")
        end = self.tok.encode(end_tag, parse_special=True)[0] if start is not None and end_tag else None
        count = 0
        for j, token in enumerate(prompt):
            if token != pad or (start is not None and (j == 0 or prompt[j - 1] != start)):
                continue
            count += 1
            if start is not None:
                # A second pad in the same post-start run is another image placeholder, not a literal
                # pad: one image chunk must not silently keep it (the chat route's literal-pad rule
                # applies elsewhere in the ids, not inside this caller-supplied wrapper).
                k = j + 1
                while k < len(prompt) and prompt[k] == pad:
                    count += 1
                    k += 1
                if end is not None and (k >= len(prompt) or prompt[k] != end):
                    _refuse_images("the prompt and its images do not match")
        if count != 1:
            _refuse_images("the prompt and its images do not match")

    def _image_chunk_ids(self, prompt: list[int], mm: dict, prior_sources=()) -> list[int]:
        """Validate and expand one caller-supplied image wrapper.

        The complete session media file is rebuilt through the existing chat-path encoder/cache when a new
        image arrives. Only the new chunk's pad is expanded; earlier pads in ``ids_so_far`` are already
        expanded and must not be expanded again.
        """
        try:
            validate_multi_modal_data(mm)
        except ValueError as exc:
            _refuse_images(str(exc))
        source = mm["image"]
        if self.vision is None:
            _refuse_images("this server was started without image input (--vision), so it cannot read images")
        self._validate_image_wrapper(prompt)
        results = self._encode_image_sources([*prior_sources, source])
        return self._expand_images(list(prompt), [results[-1]])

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