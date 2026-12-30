"""Speech-only WebSocket sessions. One reader and one bounded microphone turn per connection."""
from __future__ import annotations

import base64
import time
import uuid
from urllib.parse import parse_qs, urlsplit

from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosed
from websockets.frames import CLOSE
from websockets.http11 import Request
from websockets.protocol import OPEN
from websockets.server import ServerProtocol
from websockets.sync.connection import Connection

from serve import audio_input
from serve.engine.endpointing import Endpoint, Started
from serve.engine.errors import ClientGone
from serve.engine.process import WakeEvent
from serve.engine.waveform import RATE, UPLOAD_SECONDS
from serve.handler_body import _json_object
from serve.handler_chat import json_bytes

MAX_EVENT = 96 * 1024
MAX_PACKET = 2 * RATE * 2  # two seconds of PCM16


class Microphone(Connection):
    def __init__(self, sock, protocol, cancel):
        self.cancel = cancel
        super().__init__(sock, protocol, max_queue=16, close_timeout=1)

    def recv_events(self):
        # Reuse the WebSocket reader for cancellation, never peek at a live socket.
        try:
            super().recv_events()
        finally:
            self.cancel.set()

    def process_event(self, event):
        if event.opcode is CLOSE:
            self.cancel.set()
        super().process_event(event)

    def emit(self, kind, **fields):
        self.send(json_bytes({"type": kind, **fields}), text=True)


def require(valid, message):
    if not valid:
        raise ValueError(message)


def keys(event, allowed, kind):
    require(isinstance(event, dict), f"{kind}: expected an object")
    require(event.keys() <= set(allowed), f"{kind}: unsupported field")


def detector(config):
    if config is None:
        return Endpoint(silence_ms=None)
    keys(config, ("type", "silence_duration_ms", "prefix_padding_ms", "threshold"), "turn_detection")
    require(config.get("type", "server_vad") == "server_vad", "use server_vad or null")
    silence_ms = config.get("silence_duration_ms", 500)
    require(silence_ms is not None, "set turn_detection to null for manual commits")
    return Endpoint(silence_ms, config.get("prefix_padding_ms", 300), config.get("threshold"))


def ms(samples):
    return round(samples * 1000 / RATE)


class Session:
    def __init__(self, socket, router, check, model):
        self.socket, self.router, self.check = socket, router, check
        self.model, self.svc = model, None
        self.endpoint = Endpoint()
        self.number = 0

    def configure(self, event):
        keys(event, ("type", "model", "language", "turn_detection"), "session.update")
        require(not self.endpoint.position, "configure before the first audio packet")
        name = event.get("model", self.model)
        require(name is None or isinstance(name, str) and name.strip() and len(name) <= 1024, "invalid model")
        audio_input.check_language(event.get("language", ""))
        endpoint = detector(event.get("turn_detection", {}))
        self.router.await_model(name)
        svc = self.router.service_for(name)
        require(svc is not None, "select a served model with session.update")
        require(getattr(svc, "audio", None) is not None, "this model has no speech projector")
        self.model, self.svc, self.endpoint = name, svc, endpoint

    def finish(self, turn):
        emit = self.socket.emit
        emit("input_audio_buffer.speech_stopped", item_id=self.number, audio_end_ms=ms(turn.end),
             reason=turn.reason)
        self.check()
        text = self.svc.audio.transcribe_pcm(turn.pcm)
        self.check()
        if text:
            emit("transcription.delta", item_id=self.number, delta=text)
        emit("transcription.done", item_id=self.number, text=text, audio_start_ms=ms(turn.start),
             audio_end_ms=ms(turn.end), active_ms=ms(turn.speech_samples), reason=turn.reason)

    def receive(self, message):
        require(isinstance(message, str), "send JSON text events")
        event = _json_object(message)
        kind = event.get("type")
        self.check()
        if kind == "session.update":
            self.configure(event)
            self.socket.emit("session.updated", model=self.svc.model)
        elif kind == "input_audio_buffer.append":
            keys(event, ("type", "audio"), kind)
            encoded = event.get("audio")
            require(isinstance(encoded, str) and encoded, "audio: expected base64 PCM16")
            try:
                pcm = base64.b64decode(encoded, validate=True)
            except ValueError:
                raise ValueError("invalid base64 audio") from None
            require(0 < len(pcm) <= MAX_PACKET and len(pcm) % 2 == 0, "send up to 2 seconds of whole PCM16 samples")
            if self.svc is None:
                self.configure({})
            require(self.endpoint.position + len(pcm) // 2 <= RATE * UPLOAD_SECONDS, "audio session limit reached")
            for part in self.endpoint.feed(pcm):
                if isinstance(part, Started):
                    self.number += 1
                    self.socket.emit("input_audio_buffer.speech_started", item_id=self.number,
                                     audio_start_ms=ms(part.start))
                else:
                    self.finish(part)
        elif kind == "input_audio_buffer.clear":
            keys(event, ("type",), kind)
            self.endpoint.clear()
            self.socket.emit("input_audio_buffer.cleared")
        elif kind == "input_audio_buffer.commit":
            keys(event, ("type", "final"), kind)
            final = event.get("final", False)
            require(isinstance(final, bool), "final must be boolean")
            turn = self.endpoint.commit()
            if turn:
                self.finish(turn)
            if final:
                self.socket.emit("session.done", duration_ms=ms(self.endpoint.position))
                return False
        else:
            raise ValueError("unknown realtime event")
        return True


def run(session, timeout):
    ws = session.socket
    ws.emit("session.created", id=uuid.uuid4().hex, created=int(time.time()), sample_rate=RATE)
    deadline = time.monotonic() + 2 * UPLOAD_SECONDS
    try:
        for _ in range(200_000):
            message = ws.recv(timeout=min(timeout, max(0, deadline - time.monotonic())))
            if time.monotonic() >= deadline:
                raise TimeoutError
            if not session.receive(message):
                return
        raise ValueError("too many realtime events")
    except TimeoutError:
        status, message = 408, "audio session timed out"
    except audio_input.AudioError as exc:
        status, message = exc.status, str(exc)
    except ValueError as exc:
        status, message = 400, str(exc)
    except RuntimeError as exc:
        status, message = 503, str(exc)
    if not ws.cancel.is_set():
        ws.emit("error", code=status, message=message, item_id=session.number or None)
        ws.close(1011 if status >= 500 else 1008)


def microphone(handler, router, limit):
    """Upgrade only after the normal API auth, host, origin and listener checks."""
    headers = handler.headers
    if (handler.request_version != "HTTP/1.1" or "Transfer-Encoding" in headers or "Content-Length" in headers
            or len(headers.get_all("Host", [])) != 1 or len(headers.get_all("Origin", [])) > 1):
        return handler._json(400, {"error": {"message": "expected an HTTP/1.1 WebSocket upgrade without a body"}})
    query = parse_qs(urlsplit(handler.path).query, keep_blank_values=True)
    if query.keys() - {"model"} or len(query.get("model", [])) > 1:
        return handler._json(400, {"error": {"message": "only a single model query parameter is allowed"}})
    model = query.get("model", [None])[0]
    # HTTP has already consumed the handshake. Start the frame parser in OPEN;
    # a client must wait for 101 before sending the first WebSocket frame.
    protocol = ServerProtocol(state=OPEN, max_size=min(limit, MAX_EVENT))
    response = protocol.accept(Request(handler.path, Headers(headers.raw_items())))
    if response.status_code != 101:
        return handler._json(400, {"error": {"message": "invalid WebSocket handshake"}})
    handler.cancel = WakeEvent()
    try:
        handler.wfile.write(response.serialize())
        with Microphone(handler.connection, protocol, handler.cancel) as ws:
            run(Session(ws, router, handler._check_audio, model), handler.timeout)
    except (ConnectionClosed, ClientGone, OSError):
        pass
