"""Video input: the request shapes of every API, the refusals, the encoder's start line and reply, and the prompt each
video becomes (per two-frame group its time and its pad run, in place of the template's marker)."""
from __future__ import annotations

import contextlib
import io
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from serve.api.responses import input_messages
from serve.engine.mock import MockEngine
from serve.engine.process import ProcessEngine
from serve.engine.vision import VideoRows, video_rows
from serve.frontend import ChatTemplate, anthropic_to_messages, media_of, openai_to_messages
from serve.models.deepseek41 import DeepSeek41
from serve.models.qwen4 import Qwen4
from serve.service import Service
from serve.service_prompt import OMITTED_VIDEO
from serve.tool_calls import forced_call
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
CTX = 4096


class FakeVision:
    """An encoder that says it reads video and answers each item with fixed rows; it records what it was given."""

    mode = "cpu"

    def __init__(self, d, state="on FFmpeg 8 (test)", video=VideoRows(2, 3, [0.25, 1.375]), image_rows=4):
        self.dir, self.state, self.video, self.image_rows, self.jobs = Path(d), state, video, image_rows, []

    def video_state(self):
        return self.state

    def read(self, sources, allowed=None):
        return [s.encode() for s in sources]

    def read_video(self, source, allowed=None):
        return source.encode()

    def encode(self, images):
        out = self.dir / "img.sve"
        out.write_bytes(b"rows")
        return out, [self.image_rows] * len(images)

    def encode_media(self, jobs):
        self.jobs = jobs
        out = self.dir / "req.sve"
        out.write_bytes(b"rows")
        return out, [self.image_rows if kind == "image" else self.video for kind, _, _ in jobs]


def service(vision, dialect=None):
    tok = ByteTokenizer()
    return tok, Service(MockEngine(tok, "ok", max_context=CTX), tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"),
                        vision=vision, dialect=dialect)


def user(*parts):
    return [{"role": "user", "content": list(parts)}]


VIDEO = {"type": "video", "source": "clip.mp4"}


class Shapes(unittest.TestCase):
    """Each API's video part becomes one template video item with its source and the sampling it asks for."""

    def item(self, messages):
        items = media_of(messages)
        self.assertEqual(len(items), 1)
        return {k: v for k, v in items[0].items() if k != "role"}

    def test_openai_chat(self):
        for part, want in (
                ({"type": "video_url", "video_url": {"url": "https://x/a.mp4"}}, {"source": "https://x/a.mp4"}),
                ({"type": "video_url", "video_url": "https://x/a.mp4", "fps": 1}, {"source": "https://x/a.mp4", "fps": 1}),
                ({"type": "video_url", "video_url": {"url": "a.mp4", "max_frames": 16}}, {"source": "a.mp4", "max_frames": 16}),
                ({"type": "video_url", "video_url": {"url": "a.mp4"}, "timestamp_offset": 450},
                 {"source": "a.mp4", "timestamp_offset": 450}),
                ({"type": "video_url", "video_url": {"url": "a.mp4", "timestamp_offset": 450}, "timestamp_offset": 0},
                 {"source": "a.mp4", "timestamp_offset": 0}),
                ({"type": "input_video", "input_video": {"url": "b.webm", "timestamp_offset": 450}},
                 {"source": "b.webm", "timestamp_offset": 450}),
                ({"type": "input_video", "input_video": {"data": "AAAA", "format": "mov"}}, {"source": "data:video/mov;base64,AAAA"})):
            with self.subTest(part=part):
                msgs, _, _ = openai_to_messages({"messages": [{"role": "user", "content": [{"type": "text", "text": "what"}, part]}]})
                self.assertEqual(self.item(msgs), {"type": "video", **want})

    def test_anthropic(self):
        for source, want in (({"type": "base64", "media_type": "video/webm", "data": "AAAA"}, "data:video/webm;base64,AAAA"),
                             ({"type": "url", "url": "https://x/a.mp4"}, "https://x/a.mp4")):
            msgs, _, _ = anthropic_to_messages({"messages": [{"role": "user", "content": [
                {"type": "video", "source": source, "timestamp_offset": 12.5}, {"type": "text", "text": "what"}]}]})
            self.assertEqual(self.item(msgs), {"type": "video", "source": want, "timestamp_offset": 12.5})

    def test_responses(self):
        msgs = input_messages({"input": [{"role": "user", "content": [
            {"type": "input_text", "text": "what"},
            {"type": "input_video", "video_url": "https://x/a.mp4", "fps": 0.5, "timestamp_offset": 12.5}]}]})
        self.assertEqual(self.item(msgs), {"type": "video", "source": "https://x/a.mp4", "fps": 0.5, "timestamp_offset": 12.5})


class Prompt(unittest.TestCase):
    def test_each_video_becomes_its_groups_text(self):
        # the whole <|vision_start|><|video_pad|><|vision_end|> becomes, per group, "<t seconds>" and its own pad run
        with tempfile.TemporaryDirectory() as d:
            tok, svc = service(FakeVision(d))
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                ids, _, _ = svc.prepare(user({"type": "text", "text": "watch "}, VIDEO), None, {})
            self.assertRegex(output.getvalue(), r"images=0 videos=1 image_tokens=0 vision_mode=cpu media_ms=\d+\.\d")
            self.assertNotIn("clip.mp4", output.getvalue())
            text = tok.decode(ids)
            pads = "<|video_pad|>" * 3
            self.assertIn(f"watch <0.2 seconds><|vision_start|>{pads}<|vision_end|><1.4 seconds><|vision_start|>{pads}"
                          "<|vision_end|>", text)
            self.assertNotIn("<|vision_start|><0.", text)               # no outer marker left around the groups
            pad = tok.encode("<|video_pad|>", parse_special=True)[0]
            self.assertEqual(ids.count(pad), 6)
            svc.embeddings.path.unlink(missing_ok=True)

    def test_timestamp_offsets_only_shift_the_prompt(self):
        with tempfile.TemporaryDirectory() as d:
            vision = FakeVision(d)
            tok, svc = service(vision)
            plain = svc.prepare(user(VIDEO), None, {})[0]
            svc.drop_embeddings()
            msgs = user(dict(VIDEO, timestamp_offset=450), {"type": "image", "source": "a.png"},
                        dict(VIDEO, timestamp_offset=1.5))
            ids = svc.prepare(msgs, None, {})[0]
            svc.drop_embeddings()
            text = tok.decode(ids)
            self.assertLess(text.index("<450.2 seconds>"), text.index("<1.8 seconds>"))
            self.assertIn("<451.4 seconds>", text)
            self.assertIn("<2.9 seconds>", text)
            self.assertEqual(vision.jobs[0], vision.jobs[2])
            self.assertEqual(vision.jobs[0][2], {"max_tokens": 8192})
            self.assertEqual(svc.count_media_tokens(msgs, None, {}, None, None, media_of(msgs)), len(ids))
            self.assertEqual(vision.video.times, [0.25, 1.375])
            self.assertEqual(svc.prepare(user(dict(VIDEO, timestamp_offset=0)), None, {})[0], plain)
            svc.drop_embeddings()

    def test_pictures_and_videos_share_one_order(self):
        with tempfile.TemporaryDirectory() as d:
            vision = FakeVision(d)
            tok, svc = service(vision)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                ids, _, _ = svc.prepare(user({"type": "image", "source": "a.png"}, {"type": "text", "text": "then"},
                                             dict(VIDEO, fps=1, max_frames=8)), None, {})
            self.assertRegex(output.getvalue(), r"images=1 videos=1 image_tokens=4 vision_mode=cpu media_ms=\d+\.\d")
            self.assertNotIn("a.png", output.getvalue())
            self.assertNotIn("clip.mp4", output.getvalue())
            self.assertEqual([(k, o) for k, _, o in vision.jobs],
                             [("image", None), ("video", {"max_tokens": 8192, "fps": 1, "max_frames": 8})])
            ipad = tok.encode("<|image_pad|>", parse_special=True)[0]
            self.assertEqual(ids.count(ipad), 4)                        # the picture's rows, expanded as ever
            text = tok.decode(ids)
            self.assertLess(text.index("<|image_pad|>"), text.index("<0.2 seconds>"))

    def test_a_quoted_marker_is_text(self):
        with tempfile.TemporaryDirectory() as d:
            tok, svc = service(FakeVision(d))
            quoted = "the template writes <|vision_start|><|video_pad|><|vision_end|> per video"
            ids, _, _ = svc.prepare(user({"type": "text", "text": quoted}, VIDEO), None, {})
            text = tok.decode(ids)
            self.assertIn(quoted, text)                                 # kept as written
            self.assertEqual(text.count("seconds>"), 2)                 # only the video's two groups

    def test_the_video_budget_is_the_servers(self):
        with tempfile.TemporaryDirectory() as d:
            vision = FakeVision(d)
            tok = ByteTokenizer()
            svc = Service(MockEngine(tok, "ok", max_context=CTX), tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"),
                          vision=vision, video_max_tokens=2048)
            svc.prepare(user(VIDEO), None, {})
            self.assertEqual(vision.jobs[0][2], {"max_tokens": 2048})


class ToolResults(unittest.TestCase):
    """A video a tool returns is read in the tool's own turn, as a picture a tool returns is, on every API."""

    URL = "https://x/a.mp4"

    def conversations(self):
        text, part = {"type": "text", "text": "the clip: "}, {"type": "input_video", "video_url": self.URL}
        call = {"type": "function_call", "call_id": "c1", "name": "clip", "arguments": "{}"}
        ask = {"role": "user", "content": "what happens?"}

        def responses(output):
            return input_messages({"input": [ask, call, {"type": "function_call_output", "call_id": "c1", "output": output}]})
        return {
            "chat": openai_to_messages({"messages": [ask, {"role": "assistant", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "clip", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": [text, {"type": "video_url", "video_url": {"url": self.URL}}]}]})[0],
            "messages": anthropic_to_messages({"messages": [ask, {"role": "assistant", "content": [
                {"type": "tool_use", "id": "c1", "name": "clip", "input": {}}]}, {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "c1", "content": [
                        text, {"type": "video", "source": {"type": "url", "url": self.URL}}]}]}]})[0],
            "responses": responses([{"type": "input_text", "text": "the clip: "}, part]),
            "responses, the part alone": responses(part)}

    def test_every_api(self):
        for dialect, opening in ((None, "<tool_response>\n"), (Qwen4(), "<|im_start|>tool\n")):
            for api, messages in self.conversations().items():
                with tempfile.TemporaryDirectory() as d, self.subTest(dialect=dialect and dialect.name, api=api):
                    vision = FakeVision(d)
                    tok, svc = service(vision, dialect)
                    if dialect is not None:
                        svc.template = dialect.template("")
                    with contextlib.redirect_stdout(io.StringIO()):
                        ids, _, _ = svc.prepare(messages, None, {})
                        count = svc.count_media_tokens(messages, None, {}, None, None, media_of(messages))
                    said = "" if "alone" in api else "the clip: "
                    # as the model's video in a user turn
                    self.assertIn(opening + said + svc.dialect.video_text([0.25, 1.375], 3), tok.decode(ids))
                    self.assertEqual(count, len(ids))
                    self.assertEqual([(k, b) for k, b, _ in vision.jobs], [("video", self.URL.encode())])

    def test_media_of_user_and_tool_turns_share_one_order(self):
        with tempfile.TemporaryDirectory() as d:
            vision = FakeVision(d)
            _, svc = service(vision)
            picture = {"type": "image", "source": "a.png"}
            with contextlib.redirect_stdout(io.StringIO()):
                svc.prepare([{"role": "user", "content": [picture]}, {"role": "tool", "content": [VIDEO]},
                             {"role": "tool", "content": [picture]}, {"role": "user", "content": [VIDEO]}], None, {})
            self.assertEqual([k for k, _, _ in vision.jobs], ["image", "video", "image", "video"])


class Refusals(unittest.TestCase):
    def refused(self, svc, messages, words):
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, words):
            svc.prepare(messages, None, {})

    def test_refusals(self):
        with tempfile.TemporaryDirectory() as d:
            _, svc = service(FakeVision(d))
            self.refused(service(None)[1], user(VIDEO), "without image input")
            self.refused(service(FakeVision(d), DeepSeek41())[1], user(VIDEO), "reads no video")
            self.refused(service(FakeVision(d, state="off no FFmpeg libraries found (tried libavformat.so.62)"))[1],
                         user(VIDEO), "cannot read video: no FFmpeg libraries found")
            self.refused(svc, [{"role": "system", "content": [VIDEO]}, {"role": "user", "content": "hi"}], "system prompt")
            self.refused(svc, user({"type": "video", "source": ""}), "a video must be")
            for bad in ({"fps": 0}, {"fps": 61}, {"fps": "2"}, {"max_frames": 3}, {"max_frames": 769}, {"max_frames": 8.5}):
                with self.subTest(bad=bad):
                    self.refused(svc, user(dict(VIDEO, **bad)), "fps|max_frames")

    def test_invalid_timestamp_offset_before_reading(self):
        with tempfile.TemporaryDirectory() as d:
            vision = FakeVision(d)
            _, svc = service(vision)
            with mock.patch.object(vision, "read_video") as read_video:
                for bad in (True, False, -1, "10", float("nan"), float("inf"), 10**400):
                    with self.subTest(offset=bad):
                        self.refused(svc, user(dict(VIDEO, timestamp_offset=bad)), "timestamp_offset")
                read_video.assert_not_called()

    def test_video_request_limit_stops_reading_once_exceeded(self):
        with tempfile.TemporaryDirectory() as d:
            vision = FakeVision(d)
            reads = []
            vision.read_video = lambda source, allowed=None: (reads.append(source), b"x" * 6)[1]
            _, svc = service(vision)
            with mock.patch("serve.service_prompt.VIDEO_REQUEST_BYTES", 10):
                self.refused(svc, user({"type": "video", "source": "a.mp4"},
                                       {"type": "video", "source": "b.mp4"},
                                       {"type": "video", "source": "c.mp4"}), "videos are larger than")
            self.assertEqual(reads, ["a.mp4", "b.mp4"])  # stopped as soon as the cap was crossed; c.mp4 was never read


class Earlier(unittest.TestCase):
    """Clients resend the whole conversation: an earlier video the encoder refuses becomes a note, not a 400 on every later
    turn; a video in the turn being asked keeps its refusal."""

    LONG = {"type": "video", "source": "long.mp4"}
    REPLY = {"role": "assistant", "content": "ok"}

    def service(self, d, refuses=lambda data, options: data == b"long.mp4"):
        vision = FakeVision(d)
        encode = vision.encode_media

        def encode_media(jobs):
            if any(kind == "video" and refuses(data, options) for kind, data, options in jobs):
                raise ValueError("the video could not be read: past the limit")
            return encode(jobs)
        vision.encode_media = encode_media
        return vision, *service(vision)

    def prompt(self, tok, svc, messages):
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            ids, _, _ = svc.prepare(messages, None, {})
        self.assertNotIn("[server] error: ", log.getvalue())
        return tok.decode(ids), [line for line in log.getvalue().splitlines() if "was left out of the prompt" in line]

    def test_an_earlier_video_the_encoder_refuses_becomes_a_note(self):
        picture = {"type": "image", "source": "a.png"}
        with tempfile.TemporaryDirectory() as d:
            vision, tok, svc = self.service(d)
            text, log = self.prompt(tok, svc, user({"type": "text", "text": "one"}, self.LONG, picture) + [self.REPLY]
                                    + user({"type": "text", "text": "two"}, VIDEO))
            self.assertIn("one" + OMITTED_VIDEO + "<|vision_start|>" + "<|image_pad|>" * 4, text)
            self.assertIn("two" + svc.dialect.video_text([0.25, 1.375], 3), text)
            self.assertEqual(log, ["[server] warning: an earlier user video was left out of the prompt: the video could not "
                                   "be read: past the limit"])
            self.assertEqual([data for _, data, _ in vision.jobs], [b"a.png", b"clip.mp4"])

    def test_a_tools_video_the_model_replied_after_becomes_a_note(self):
        with tempfile.TemporaryDirectory() as d:
            vision, tok, svc = self.service(d)
            text, log = self.prompt(tok, svc, [{"role": "user", "content": "go"}, self.REPLY, {"role": "tool", "content": [self.LONG]},
                                               self.REPLY, {"role": "tool", "content": [VIDEO]}])
            self.assertEqual(text.count(OMITTED_VIDEO), 1)
            self.assertEqual(len(log), 1)
            self.assertEqual([data for _, data, _ in vision.jobs], [b"clip.mp4"])

    def test_the_same_video_at_another_rate_is_read(self):
        with tempfile.TemporaryDirectory() as d:
            vision, tok, svc = self.service(d, lambda _, options: options.get("fps") == 8)
            text, log = self.prompt(tok, svc, user(dict(VIDEO, fps=8), dict(VIDEO, fps=1)) + [self.REPLY] + user(
                {"type": "text", "text": "and?"}))
            self.assertEqual((text.count(OMITTED_VIDEO), len(log)), (1, 1))
            self.assertEqual([options["fps"] for _, _, options in vision.jobs], [1])

    def test_a_video_in_the_turn_being_asked_keeps_its_refusal(self):
        with tempfile.TemporaryDirectory() as d:
            _, _, svc = self.service(d)
            for messages in (user(self.LONG), [{"role": "user", "content": "go"}, self.REPLY, {"role": "tool", "content": [self.LONG]}],
                             user(self.LONG) + [self.REPLY] + user(self.LONG)):
                with self.subTest(roles=[m["role"] for m in messages]), contextlib.redirect_stdout(io.StringIO()), \
                        self.assertRaisesRegex(ValueError, "past the limit"):
                    svc.prepare(messages, None, {})


class CountVision:
    """FakeVision's shape without the file: the count reads a video's rows, never its embeddings."""

    mode = "cpu"

    def __init__(self, state="on FFmpeg 8 (test)", video=VideoRows(2, 3, [0.25, 1.375])):
        self.state, self.video = state, video

    def video_state(self):
        return self.state

    def read(self, sources, allowed=None):
        return [s.encode() for s in sources]

    def read_video(self, source, allowed=None):
        return source.encode()

    def encode_media(self, jobs):
        return None, [self.video if kind == "video" else 4 for kind, _, _ in jobs]


class Count(unittest.TestCase):
    """The count endpoint reads the same prompt the generation would: the video's groups in place of its marker, and
    with thinking off the forced opening (with thinking on the server writes the opening after the thinking, so
    neither side counts it)."""

    def test_count_matches_the_prompt_ids_of_a_video(self):
        tok, svc = service(CountVision())
        tool = {"name": "get_weather", "description": "the weather",
                "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}}
        msgs = user({"type": "text", "text": "watch "}, VIDEO)
        counts = {}
        for name, choice, kwargs in (("auto", {"type": "auto"}, {"enable_thinking": False}),
                                     ("forced", {"type": "tool", "name": "get_weather"}, {"enable_thinking": False}),
                                     ("forced, thinking on", {"type": "tool", "name": "get_weather"},
                                      {"enable_thinking": True})):
            tools, force = forced_call(choice, [tool], svc.dialect.forced_opening)
            output = io.StringIO()
            with contextlib.redirect_stdout(output), self.subTest(case=name):
                ids, _, _ = svc.prepare(msgs, tools, kwargs, None, force)
                count = svc.count_media_tokens(msgs, tools, kwargs, force, None, media_of(msgs))
                self.assertEqual(count, len(ids))                    # delta 0: the count is the prompt the engine reads
            counts[name] = count
        opening = svc.dialect.nothink_lead + forced_call({"type": "tool", "name": "get_weather"}, [tool],
                                                         svc.dialect.forced_opening)[1]
        self.assertEqual(counts["forced"] - counts["auto"], len(tok.encode(opening, parse_special=True)))


FAKE = r'''
import sys
print("INFO engine=fake context=4096", flush=True)
print("VIDEO on FFmpeg 8 (libavformat 62.3.100) from /lib/libavformat.so.62", flush=True)
print("READY 4096 stop", flush=True)
for raw in sys.stdin:
    if raw.startswith("ENCV "):
        w = raw.split()
        if "bad.mp4" in w[1]:
            print("ENC ERR FFmpeg cannot open the video: Invalid data found when processing input", flush=True)
        else:
            open(w[2], "wb").write(b"rows")
            print("ENC OK 3 3 2 12 0.29999999999999999,1.5,2.3999999999999999", flush=True)
    elif raw.startswith("QUIT"):
        break
'''


class EngineVideo(unittest.TestCase):
    def test_the_start_line_and_the_reply(self):
        with tempfile.TemporaryDirectory() as d:
            script, log = Path(d) / "fake_engine.py", Path(d) / "engine.log"
            script.write_text(FAKE, encoding="utf-8")
            real = subprocess.Popen
            with contextlib.redirect_stdout(io.StringIO()), mock.patch.object(
                    subprocess, "Popen", lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
                engine = ProcessEngine("basalt", [], log=str(log))
                self.addCleanup(engine.close)
                self.assertEqual(engine.video, "on FFmpeg 8 (libavformat 62.3.100) from /lib/libavformat.so.62")
                line = engine.encode_video(Path(d) / "a.mp4", Path(d) / "a.sve")
                self.assertEqual(video_rows(line), VideoRows(3, 6, [0.3, 1.5, 2.4]))   # the reference's doubles
                with self.assertRaisesRegex(ValueError, "the video could not be read: FFmpeg cannot open"):
                    engine.encode_video(Path(d) / "bad.mp4", Path(d) / "b.sve")
                engine.close()
            self.assertNotIn("VIDEO on", log.read_text(encoding="utf-8"))           # a protocol line, not a log line


if __name__ == "__main__":
    unittest.main()
