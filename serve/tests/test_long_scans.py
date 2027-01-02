"""A request with many pictures: the engine gets a few in each command, and a prompt that cannot fit is refused before the
rest are encoded. No GPU or model."""
import contextlib
import io
import queue
import shutil
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

from serve.engine.errors import EngineDied
from serve.engine.mock import MockEngine
from serve.engine.process import ProcessEngine
from serve.engine.vision import EngineVision
from serve.frontend import ChatTemplate
from serve.prompt import CTX_SLACK, ContextOverflow
from serve.service import Service
from serve.tests.test_vision_cache import sidecar
from serve.util.text import ByteTokenizer


def page(n, width=80, height=80):
    out = io.BytesIO()
    Image.new("RGB", (width, height), (n % 256, n // 256, 0)).save(out, "PNG")
    return out.getvalue()


def rows(data):
    w, h = Image.open(io.BytesIO(data)).size
    return w * h // 64


class LongScans(unittest.TestCase):
    def setUp(self):
        self.pages, tok = {}, ByteTokenizer()
        template = ChatTemplate.from_file(Path(__file__).resolve().parents[1] / "chat_template.jinja")
        self.svc = Service(MockEngine(tok, "", max_context=2000), tok, template, vision=self.vision(self.engine()))

    def engine(self, slow=0.0):
        """An engine that answers a command when all of its pictures are encoded, `slow` seconds for each."""
        e = ProcessEngine("missing-executable", [], lazy=True)
        e.lines, e.commands, e.alive, e.ENC_PIXELS = queue.Queue(), [], lambda: True, 8 * 80 * 80

        def encode(words):
            time.sleep(slow * len(words) / 2)
            with contextlib.suppress(FileNotFoundError):        # the server has given the command up
                for image, out in zip(words[::2], words[1::2]):
                    n = rows(Path(image).read_bytes())
                    Path(out).write_bytes(b"rows of %d" % n)
                    e.lines.put(f"ENC OK {n} 1 1 9")

        def send(text, **_):
            words = [w.strip('"').replace("\\\\", "\\") for w in text.split()[1:]]
            e.commands.append(len(words) // 2)
            threading.Thread(target=encode, args=(words,)).start()
        e._send = send
        return e

    def vision(self, e):
        v = EngineVision({})
        self.addCleanup(shutil.rmtree, v.dir, ignore_errors=True)
        v.attach(e)
        v.read = lambda sources, allowed=None: [self.pages[s] for s in sources]
        return v

    def messages(self, pages, text="What do these say?"):
        self.pages = {f"page {i}": p for i, p in enumerate(pages)}
        return [{"role": "user", "content": [{"type": "text", "text": text}, *({"type": "image", "source": s} for s in self.pages)]}]

    def count(self, messages):
        return self.svc.count_media_tokens(messages, None, {}, None, None, messages[0]["content"][1:])

    def test_each_command_has_the_time_limit_for_itself(self):
        e = self.engine(slow=0.05)
        e.ENC_TIMEOUT_S = 1.0                           # 20 pictures in one command take longer
        v = self.vision(e)
        with mock.patch.object(e, "_retire") as retired:
            self.assertEqual(v.encode([page(i) for i in range(30)])[1], [100] * 30)
            self.assertEqual((e.commands, retired.called), ([8, 8, 8, 6], False))
            e.ENC_PIXELS = 30 * 80 * 80
            v.cache.clear()
            with self.assertRaises(EngineDied):
                v.encode([page(i) for i in range(30)])
        self.assertTrue(retired.called)

    def test_a_command_is_filled_by_the_size_of_the_pictures(self):
        e = self.engine()
        small, large, over = [page(i, 8, 8) for i in range(70)], [page(i, 160, 160) for i in range(5)], page(0, 800, 800)
        for pages, commands in ((small, [64, 6]), (large, [2, 2, 1]), ([*small[:60], *large], [61, 2, 2]),
                                ([large[0], over, *small[:60]], [1, 1, 60])):
            e.commands.clear()
            with self.subTest(commands=commands):
                self.assertEqual(self.vision(e).encode(pages)[1], [rows(p) for p in pages])
                self.assertEqual(e.commands, commands)

    def test_a_scan_longer_than_the_context_is_refused_before_all_of_it_is_encoded(self):
        e = self.svc.vision.engine
        messages = self.messages([page(i) for i in range(40)])
        with self.assertRaises(ContextOverflow) as refused, mock.patch("builtins.print") as log:
            self.svc.prepare(messages, None, {})
        self.assertEqual(e.commands, [8] * 3)           # 1,600 rows fit, 2,400 do not
        text = ("request exceeds the context window: 24 of its 40 pictures (a page read as a picture is one) already take "
                "2400 tokens, more than the context (2000); requests are never truncated")
        self.assertEqual(str(refused.exception), text)
        log.assert_called_once_with(f"[server] error: {text}", flush=True)
        with self.assertRaises(ContextOverflow):        # they are in the cache: the next try encodes none
            self.svc.prepare(messages, None, {})
        self.assertEqual(e.commands, [8] * 3)
        # the count that clients read from the refusal is the prompt's own, which a count of all the pictures gives too
        self.assertEqual(refused.exception.prompt, self.count(messages))
        self.assertEqual(e.commands, [8] * 5)

    def test_the_debug_lines_call_no_picture_refused_that_was_not_looked_at(self):
        messages = self.messages([page(i) for i in range(40)])
        with self.assertRaises(ContextOverflow), mock.patch("serve.service.DEBUG", True), mock.patch("builtins.print") as log:
            self.svc.prepare(messages, None, {})
        lines = [call.args[0] for call in log.call_args_list if call.args[0].startswith("[server] image ")]
        self.assertEqual((len(lines), sum("tokens=100 " in line for line in lines)), (40, 24))
        self.assertFalse([line for line in lines if "refused" in line])

    def test_a_picture_that_comes_again_counts_each_time(self):
        e, pages = self.svc.vision.engine, [page(i) for i in range(12)]
        with self.assertRaisesRegex(ContextOverflow, "24 of its 32 pictures .* already take 2400 tokens"):
            self.svc.prepare(self.messages([*pages[:8] * 3, *pages[8:], *pages[8:]]), None, {})
        self.assertEqual(e.commands, [8])

    def test_a_prompt_is_refused_early_after_one_was_counted(self):
        e = self.svc.vision.engine
        self.assertGreater(self.count(self.messages([page(i) for i in range(40)])), 4000)
        self.assertEqual(e.commands, [8] * 5)
        with self.assertRaises(ContextOverflow):
            self.svc.prepare(self.messages([page(100 + i) for i in range(40)]), None, {})
        self.assertEqual(e.commands, [8] * 8)

    def test_the_count_of_a_refusal_goes_by_the_size_of_the_pictures(self):
        scans, icons = [page(i, 160, 160) for i in range(10)], [page(100 + i, 16, 16) for i in range(60)]
        for pages, text in ((scans + icons, "a" * 3000), (icons + scans, ""), (scans[:3] + icons + scans[3:], "b")):
            messages = self.messages(pages, text)
            self.svc.vision.cache.clear()
            with self.subTest(text=len(text)), self.assertRaises(ContextOverflow) as refused:
                self.svc.prepare(messages, None, {})
            self.assertEqual(refused.exception.prompt, self.count(messages))

    def test_a_prompt_is_measured_as_a_whole_once_all_its_pictures_are_encoded(self):
        pages = [page(i) for i in range(24)]
        ids, _, room = self.svc.prepare(self.messages(pages[:12]), None, {})
        self.assertEqual(room, 2000 - CTX_SLACK - len(ids))
        for n, text in ((12, "a" * 1000), (19, ""), (24, "")):
            messages = self.messages(pages[:n], text)
            with self.subTest(pictures=n), self.assertRaisesRegex(ContextOverflow, "leaves no room to answer") as refused:
                self.svc.prepare(messages, None, {})
            self.assertEqual(refused.exception.prompt, self.count(messages))

    def test_the_encoder_process_stops_there_too(self):
        v = sidecar()                                   # 7 rows for a picture
        self.addCleanup(shutil.rmtree, v.dir, ignore_errors=True)
        v.read, v.alive = self.svc.vision.read, lambda: True
        self.svc.vision, self.svc.engine.max_context = v, 50
        with self.assertRaisesRegex(ContextOverflow, "8 of its 40 pictures .* already take 56 tokens"):
            self.svc.prepare(self.messages([page(i) for i in range(40)]), None, {})
        self.assertEqual(len(v.cache), 8)


if __name__ == "__main__":
    unittest.main()
