"""Muse Glimmer pictures and videos through the server: the template's one <|patch|> becomes <|image_start|>, a <|patch|>
per row of the engine's block and <|image_end|>, as MuseGlimmerProcessor writes it; pictures keep their order (two back to
back stay two runs, #3209), a picture in a later turn is read in place, and text that spells the marker stays text. A
video's text is its groups' times and rows between <|vid_start|> and <|vid_end|>. The encoder is a stand-in that reports
the rows (no engine, no pack); the template is the release's content macro around a plain message header."""
import base64
import json
import tempfile
import unittest
import urllib.request
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.handler import serve
from serve.models.museglimmer import (EOT, IMAGE_END, IMAGE_PAD, IMAGE_START, VID_END, VID_SEP, VID_START, VIDEO_PAD,
                                      MuseGlimmer, OWN_TOKENS, video_text)
from serve.service import Service
from serve.util.text import ByteTokenizer

PNG = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\0" * 24).decode()   # the stand-in encoder never decodes it
URL = "data:image/png;base64," + PNG

# chat_template.jinja's render_content (its esc breaks every "<|" of caller text) inside a plain message header
TEMPLATE = """
{%- macro esc(value) -%}{{- value | string | replace('<|', '< |') -}}{%- endmacro -%}
{%- macro render_content(content) -%}
    {%- if content is string -%}{{- esc(content) -}}
    {%- elif content is not none -%}{%- for part in content -%}
        {%- set part_type = part.get('type', '') -%}
        {%- if part_type in ['image', 'input_image', 'image_url'] -%}{{- '<|patch|>' -}}
        {%- elif part_type in ['video', 'input_video', 'video_url'] -%}{{- '<|video|>' -}}
        {%- elif part_type in ['text', 'input_text', 'output_text'] -%}{{- esc(part.get('text', '')) -}}
        {%- endif -%}
    {%- endfor -%}{%- endif -%}
{%- endmacro -%}
{{- bos_token -}}
{%- for m in messages -%}<|start|>{{ m.role }}<|message|>{{- render_content(m.content) -}}<|eot|>{%- endfor -%}
{%- if add_generation_prompt -%}<|start|>assistant{%- endif -%}
"""


class Tok(ByteTokenizer):
    SPECIALS = list(OWN_TOKENS) + [IMAGE_START, IMAGE_END, VID_START, VID_END, VID_SEP]


class Encoder:
    """The engine's encoder as the service sees it: each picture's rows, in the order it was given them."""
    in_engine = True
    mode = "dynamic"

    def __init__(self, d: Path, rows: list[int]):
        self.dir, self.rows, self.seen = d, rows, []
        self.file = d / "rows.sve"
        self.file.write_bytes(b"rows")

    def read(self, sources, allowed=None):
        return sources

    def encode(self, sources):
        self.seen.append(list(sources))
        return self.file, self.rows[:len(sources)]


class Pictures(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        tok = Tok()
        self.tok = tok
        self.engine = MockEngine(tok, "x", max_context=8192)
        self.engine.scripts = [tok.encode(" to=final<|message|>A red circle." + EOT, parse_special=True)]
        self.engine.script = self.engine.scripts[0]
        self.encoder = Encoder(Path(tmp.name), [6, 9])
        dialect = MuseGlimmer()
        self.svc = Service(self.engine, tok, dialect.template(TEMPLATE), model_name="mg", dialect=dialect, vision=self.encoder)
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def chat(self, messages):
        req = urllib.request.Request(self.base + "/v1/chat/completions", headers={"Content-Type": "application/json"},
                                     data=json.dumps({"model": "mg", "max_tokens": 60, "messages": messages}).encode())
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.loads(r.read().decode())

    def id(self, text):
        return self.tok.encode(text, parse_special=True)[0]

    def runs(self):
        """Each picture's run in the prompt: the pads between an <|image_start|> and its <|image_end|>."""
        p, out = self.engine.last_prompt, []
        start, end, pad = self.id(IMAGE_START), self.id(IMAGE_END), self.id(IMAGE_PAD)
        for j, t in enumerate(p):
            if t == start:
                k = p.index(end, j)
                self.assertEqual(p[j + 1:k], [pad] * (k - j - 1))
                out.append(k - j - 1)
        self.assertEqual(p.count(pad), sum(out))   # no pad outside a run
        return out

    def picture(self, *parts):
        return {"role": "user", "content": [*parts]}

    def test_a_picture_is_wrapped_as_the_processor_writes_it(self):
        r = self.chat([self.picture({"type": "image_url", "image_url": {"url": URL}}, {"type": "text", "text": "What is this?"})])
        self.assertIn("A red circle.", r["choices"][0]["message"]["content"])
        self.assertEqual(self.runs(), [6])
        self.assertEqual(self.encoder.seen, [[URL]])
        self.assertEqual(r["usage"]["prompt_tokens"], len(self.engine.last_prompt))
        text = self.tok.decode(self.engine.last_prompt)
        self.assertIn("<|message|>" + IMAGE_START + IMAGE_PAD * 6 + IMAGE_END + "What is this?", text)

    def test_two_pictures_keep_their_order(self):
        self.chat([self.picture({"type": "image_url", "image_url": {"url": URL}}, {"type": "text", "text": "and"},
                                {"type": "image_url", "image_url": {"url": URL + "AA"}})])
        self.assertEqual(self.runs(), [6, 9])
        self.assertEqual(self.encoder.seen, [[URL, URL + "AA"]])

    def test_adjacent_pictures_stay_two_runs(self):
        self.chat([self.picture({"type": "text", "text": "Attached:"},
                                {"type": "image_url", "image_url": {"url": URL}},
                                {"type": "image_url", "image_url": {"url": URL + "AA"}})])
        self.assertEqual(self.runs(), [6, 9])
        self.assertIn(IMAGE_PAD * 6 + IMAGE_END + IMAGE_START + IMAGE_PAD * 9, self.tok.decode(self.engine.last_prompt))
        self.assertEqual(self.encoder.seen, [[URL, URL + "AA"]])

    def test_consecutive_image_only_user_messages(self):
        self.chat([self.picture({"type": "image_url", "image_url": {"url": URL}}),
                   self.picture({"type": "image_url", "image_url": {"url": URL + "AA"}})])
        self.assertEqual(self.runs(), [6, 9])

    def test_a_picture_in_a_later_turn(self):
        self.chat([{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"},
                   self.picture({"type": "image_url", "image_url": {"url": URL}}, {"type": "text", "text": "this?"})])
        self.assertEqual(self.runs(), [6])
        text = self.tok.decode(self.engine.last_prompt)
        self.assertLess(text.index("hello"), text.index(IMAGE_START))

    def test_markup_in_text_arrives_as_written(self):
        # the release's template writes "< video>", "< image>" and "< |" in its place, to keep it from reading as a marker
        page = '<video>\n<source src="a.mp4">\n</video> <image>x</image> TAG = "<|im_start|>" a <| b'
        self.chat([self.picture({"type": "text", "text": page}, {"type": "image_url", "image_url": {"url": URL}})])
        self.assertEqual(self.runs(), [6])
        self.assertIn(page, self.tok.decode(self.engine.last_prompt))

    def test_text_that_spells_the_marker_stays_text(self):
        self.chat([self.picture({"type": "text", "text": "the template writes " + IMAGE_PAD + " per picture"},
                                {"type": "image_url", "image_url": {"url": URL}})])
        self.assertEqual(self.runs(), [6])   # the text's marker is no pad: its bytes, not the token
        self.assertIn("the template writes " + IMAGE_PAD + " per picture", self.tok.decode(self.engine.last_prompt))


class Video(unittest.TestCase):
    def test_video_text_is_the_processors(self):
        # MuseGlimmerProcessor.replace_video_token for two groups of 3 rows at 0.0 s and 1.0 s
        want = (VID_START + "Time: 0.0s" + VIDEO_PAD * 3 + VID_SEP + "Time: 1.0s" + VIDEO_PAD * 3 + VID_END)
        self.assertEqual(video_text([0.0, 1.0], 3), want)
        self.assertEqual(MuseGlimmer().video_text([0.25], 1), VID_START + "Time: 0.2s" + VIDEO_PAD + VID_END)
        self.assertEqual(MuseGlimmer().video_marker, VIDEO_PAD)


if __name__ == "__main__":
    unittest.main()
