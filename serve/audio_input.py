"""Bounded audio uploads and ordered speech projections for the chat APIs."""
from __future__ import annotations

import base64
import json
import re
import secrets
from email.parser import BytesHeaderParser

from serve.engine.audio import AUDIO_BYTES, AudioError

PATH = "/v1/audio/transcriptions"
CLIPS_MAX = 4
MEDIA = {"audio/wav": "wav", "audio/x-wav": "wav", "audio/wave": "wav",
         "audio/mpeg": "mp3", "audio/mp3": "mp3"}
PART_TYPES = ("input_audio", "audio", "audio_url")


def _clip(source, remaining, *, messages=False):
    if not isinstance(source, dict):
        raise AudioError(400, "invalid audio source")
    if messages:
        if (source.keys() != {"type", "media_type", "data"} or source["type"] != "base64"
                or not isinstance(source["media_type"], str)):
            raise AudioError(400, "audio requires a base64 source with media_type and data")
        fmt = MEDIA.get(source["media_type"])
    else:
        if source.keys() != {"data", "format"}:
            raise AudioError(400, "input_audio requires data and format")
        fmt = source["format"]
    data = source["data"]
    if fmt not in ("wav", "mp3") or not isinstance(data, str) or not data:
        raise AudioError(400, "audio needs base64 data and format wav or mp3")
    if len(data) > 4 * ((remaining + 2) // 3):
        raise AudioError(413, "audio exceeds the request limit")
    try:
        raw = base64.b64decode(data, validate=True)
    except ValueError:
        raise AudioError(400, "invalid base64 audio") from None
    if len(raw) > remaining:
        raise AudioError(413, "audio exceeds the request limit")
    return raw


def _parts(content, user=False):
    if isinstance(content, dict) and content.get("type") in PART_TYPES:
        raise AudioError(400, "put audio in the user's content array")
    if not isinstance(content, list):
        return
    for part in content:
        if not isinstance(part, dict):
            continue
        kind = part.get("type")
        if kind == "tool_result" and user:
            yield from _parts(part.get("content"))
        elif kind in PART_TYPES:
            if not user:
                raise AudioError(400, "audio is only allowed in user messages")
            yield part


def _user_clips(req, responses):
    yield from _parts(req.get("instructions" if responses else "system"))
    messages = req.get("input" if responses else "messages")
    if not isinstance(messages, list):
        return
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        if msg.get("type") in PART_TYPES:
            raise AudioError(400, "put audio in the user's content array")
        if responses:
            yield from _parts(msg.get("output"))
        user = msg.get("role") == "user" and msg.get("type", "message") == "message"
        yield from _parts(msg.get("content"), user)


def normalize(path, req, audio, check=None):
    """Replace user audio in situ, before logging, templating and token counting."""
    if path not in ("/v1/chat/completions", "/v1/responses", "/v1/messages", "/v1/messages/count_tokens",
                    "/apply-template"):
        return
    clips, remaining = [], AUDIO_BYTES
    for part in _user_clips(req, path == "/v1/responses"):
        if audio is None:
            raise AudioError(400, "audio input is disabled")
        if len(clips) >= CLIPS_MAX:
            raise AudioError(413, f"at most {CLIPS_MAX} audio clips per request")
        if part["type"] == "input_audio":
            raw = _clip(part.get("input_audio"), remaining)
        elif part["type"] == "audio":
            raw = _clip(part.get("source"), remaining, messages=True)
        else:
            raise AudioError(400, "send inline base64 audio instead of a URL")
        clips.append((part, raw))
        remaining -= len(raw)
    spans = {}
    for part, raw in clips:
        if check is not None:
            check()
        if path == "/apply-template":
            text = audio.transcribe(raw)
        else:
            text = "BasaltAudio" + secrets.token_hex(16)
            spans[text] = audio.project(raw)
        part.clear()
        part.update(type="text", text=text)
    return spans

def encode_projected(tok, prompt, plain, spans, cuts=()):
    """Insert host IDs at the clip boundaries, preserving plain text and tokenizer cuts around each."""
    ids, start = [], 0

    def append(end):
        if end == start:
            return
        options = {}
        if plain:
            options["plain"] = [(max(a, start) - start, min(b, end) - start)
                                for a, b in plain if a < end and b > start]
        if cuts:
            options["cuts"] = [i - start for i in cuts if start < i < end]
        ids.extend(tok.encode(prompt[start:end], parse_special=True, **options))

    for marker, rows in spans.items():
        pos = prompt.find(marker, start)
        if pos < 0 or prompt.count(marker) != 1:
            raise AudioError(400, "the template and its audio clips do not match")
        append(pos)
        ids.extend(rows)
        start = pos + len(marker)
    append(len(prompt))
    return ids


def body_limit(headers):
    size = AUDIO_BYTES if headers.get_content_type() == "multipart/form-data" else 4 * ((AUDIO_BYTES + 2) // 3)
    return size + (64 << 10)


def _multipart(body, headers):
    boundary = headers.get_boundary() or ""
    if not re.fullmatch(r"[0-9A-Za-z'()+_,./:=? -]{1,70}", boundary):
        raise AudioError(400, "invalid multipart boundary")
    delimiter = b"--" + boundary.encode("ascii")
    if not body.startswith(delimiter + b"\r\n"):
        raise AudioError(400, "missing multipart boundary")
    marker = re.compile(b"\r\n" + re.escape(delimiter) + rb"(?=\r\n|--(?:\r\n)?\Z)")
    start = len(delimiter) + 2
    fields = {}
    for match in marker.finditer(body, start):
        end = body.find(b"\r\n\r\n", start, min(start + 16384, match.start()))
        if end <= start or len(fields) == 3:
            raise AudioError(400, "invalid multipart headers")
        meta = BytesHeaderParser().parsebytes(body[start:end])
        name = meta.get_param("name", header="Content-Disposition")
        if (meta.defects or meta.get_content_disposition() != "form-data" or "Content-Transfer-Encoding" in meta
                or len(meta.get_all("Content-Disposition", [])) != 1 or len(meta.get_all("Content-Type", [])) > 1
                or name not in ("file", "model", "response_format") or name in fields):
            raise AudioError(400, "invalid or duplicate transcription field")
        size = match.start() - end - 4
        if name == "file":
            if size > AUDIO_BYTES:
                raise AudioError(413, "audio exceeds the request limit")
            fields[name] = body[end + 4:match.start()]
        else:
            if size > 1024:
                raise AudioError(400, "invalid transcription field")
            try:
                fields[name] = body[end + 4:match.start()].decode()
            except UnicodeDecodeError:
                raise AudioError(400, "invalid transcription field") from None
        if body.startswith(b"--", match.end()):
            return fields
        start = match.end() + 2
    raise AudioError(400, "incomplete multipart body")


def upload(body, headers):
    """Return the requested model, audio bytes and response format."""
    if headers.get_content_type() == "multipart/form-data":
        fields = _multipart(body, headers)
    elif headers.get_content_type() == "application/json":
        try:
            fields = json.loads(body)
        except (ValueError, RecursionError):
            raise AudioError(400, "invalid transcription JSON") from None
        if not isinstance(fields, dict) or fields.keys() - {"model", "input_audio", "response_format"}:
            raise AudioError(400, "invalid transcription fields")
        fields["file"] = _clip(fields.get("input_audio"), AUDIO_BYTES)
    else:
        raise AudioError(415, "send multipart/form-data or application/json")
    model, data = fields.get("model"), fields.get("file")
    fmt = fields.get("response_format", "json")
    if not isinstance(model, str) or not model.strip() or len(model) > 1024 or not data:
        raise AudioError(400, "a model and nonempty audio file are required")
    if fmt not in ("json", "text"):
        raise AudioError(400, "audio response_format must be json or text")
    return model, data, fmt
