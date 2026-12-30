"""An encode in the engine gives way to a much shorter request that waits, and goes on where it stopped. No GPU or model."""
import itertools
import queue
import shutil
import threading
import time
import unittest
from pathlib import Path

from serve.engine.process import ProcessEngine
from serve.engine.process_control import _GiveWay
from serve.engine.vision import EngineVision


class GivesWay(unittest.TestCase):
    def engine(self, answer, yields=1):
        """`answer(command)` gives the reply lines of one command, or None to hold them back until EYIELD."""
        e = ProcessEngine("missing-executable", [], lazy=True)
        e.batch, e.slot_busy, e.slot_order, e.info = 2, [False, True], [0, 1], {"encode_yields": yields}
        e.alive = lambda: True
        e.lines, e.sent = queue.Queue(), []

        def send(text, **_):
            e.sent.append(text)
            for line in answer(text) or ():
                e.lines.put(line)
        e._send = send
        return e

    def beside(self, e, weight, encode):
        """`encode` while a request of `weight` tokens comes in the middle; what the engine was sent when that one ran."""
        got, seen = [], []
        th = threading.Thread(target=lambda: got.append(encode()))
        th.start()
        while not e.sent:
            time.sleep(0.005)
        for _ in e._take_control(threading.Event(), weight):
            pass
        seen += e.sent
        e._release_control()
        th.join(10)
        self.assertFalse(th.is_alive())
        self.assertEqual((e.waiting, e.wait_lens, e.ctl.locked()), (0, [], False))
        return got[0], seen

    def test_pictures_left_are_asked_for_again(self):
        def answer(command):
            if command == "EYIELD":
                return ["ENC OK 5 1 1 9", "ENC OK 6 1 1 9", "ENC YIELDED 2"]
            return None if command.startswith("ENC /a ") else ["ENC OK 7 1 1 9", "ENC OK 8 1 1 9"]
        e = self.engine(answer)
        jobs = [(f"/{k}", f"/{k}.o") for k in "abcd"]
        got, seen = self.beside(e, 100, lambda: e.encode_images(jobs))
        self.assertEqual(got, ["OK 5 1 1 9", "OK 6 1 1 9", "OK 7 1 1 9", "OK 8 1 1 9"])
        self.assertEqual(seen, ["ENC /a /a.o /b /b.o /c /c.o /d /d.o", "EYIELD"])
        self.assertEqual(e.sent[2:], ["ENC /c /c.o /d /d.o"])

    def test_the_lines_stay_taken_from_one_command_to_the_next(self):
        def answer(command):
            return ["ENC OK 5 1 1 9"] * (len(command.split()) // 2)
        jobs = [(f"/{k}", f"/{k}.o") for k in "abcd"]
        e = self.engine(answer)
        before = e.ctl_epoch
        self.assertEqual(e.encode_images(jobs, pixels=[e.ENC_PIXELS] * 4), ["OK 5 1 1 9"] * 4)
        self.assertEqual((len(e.sent), e.ctl_epoch), (4, before + 1))
        # a command that ends before the engine reads that it should give way: the next one waits behind the short request
        e = self.engine(lambda command: ["ENC OK 5 1 1 9"] if command == "EYIELD" else None if command == "ENC /a /a.o" else answer(command))
        got, seen = self.beside(e, 100, lambda: e.encode_images(jobs, pixels=[e.ENC_PIXELS] * 4))
        self.assertEqual((got, seen), (["OK 5 1 1 9"] * 4, ["ENC /a /a.o", "EYIELD"]))

    def test_pictures_weigh_the_tokens_of_their_size(self):
        # four pages in a command each, ten icons, one of unknown size: what is left at each command
        for pixels, left in (([8 << 20] * 4, [16384, 12288, 8192, 4096]), ([4096] * 10, [40]), ([0, 1 << 20], [3072])):
            e, weights = self.engine(lambda command: ["ENC OK 5 1 1 9"] * (len(command.split()) // 2)), []
            e.ENC_PIXELS = 8 << 20
            e.info |= {"image_tokens_mp": 1024, "image_tokens_most": 4096}
            e._shorter_waiting = lambda weight, room, weights=weights: weights.append(weight) or 0
            e.encode_images([(f"/{k}", f"/{k}.o") for k in range(len(pixels))], pixels=pixels)
            with self.subTest(pixels=pixels):
                self.assertEqual(list(dict.fromkeys(weights)), left)

    def test_a_video_goes_on_from_its_next_group(self):
        def answer(command):
            return ["ENC YIELDED 3"] if command == "EYIELD" else ["ENC OK 9 1 1 9 0.5"] if "from=3" in command else None
        e = self.engine(answer)
        got, seen = self.beside(e, 100, lambda: e.encode_video("/v", "/v.o", "fps=2"))
        self.assertEqual((got, seen), ("OK 9 1 1 9 0.5", ["ENCV /v /v.o fps=2", "EYIELD"]))
        self.assertEqual(e.sent[2:], ["ENCV /v /v.o fps=2 from=3"])

    def test_failed_video_resume_discards_partial_rows_before_retry(self):
        v = EngineVision({})
        self.addCleanup(shutil.rmtree, v.dir, ignore_errors=True)

        def answer(command):
            if command == "EYIELD":
                next(Path(v.dir).glob("*.vid")).with_suffix(".part").write_bytes(b"partial")
                return ["ENC YIELDED 1"]
            if "from=1" in command:
                return ["ENC ERR failed to resume"]
            return None

        e = self.engine(answer)
        v.attach(e)
        jobs = [("video", b"clip", {})]

        def attempt():
            try:
                v.encode_media(jobs)
            except ValueError as exc:
                return str(exc)

        error, _ = self.beside(e, 100, attempt)
        self.assertIn("failed to resume", error)
        self.assertEqual((v.under_way, v.pinned, v.cache), (set(), {}, {}))
        self.assertEqual(list(Path(v.dir).glob("*.part")), [])
        self.assertEqual(list(Path(v.dir).glob("*.vid")), [])

        def retry(command):
            next(Path(v.dir).glob("*.vid")).with_suffix(".part").write_bytes(b"complete")
            return ["ENC OK 2 1 1 9 0.0,0.5"]

        fresh = self.engine(retry)
        v.attach(fresh)
        _, rows = v.encode_media(jobs)
        self.assertNotIn("from=", fresh.sent[0])
        self.assertEqual(rows[0].groups, 2)

    def test_a_short_request_counts_as_much_as_one_that_passes_a_prompt_read(self):
        e = self.engine(lambda command: ["ENC YIELDED 1"] if command == "EYIELD" else None)
        way = _GiveWay(3 * e.PASS_MIN)
        self.beside(e, 100, lambda: e._encode("ENC /a /a.o", 4, "image", None, 8192, way))
        self.assertEqual(way.room, 2 * e.PASS_MIN)

    def test_not_to_a_long_request_nor_on_an_engine_that_cannot(self):
        for weight, yields in ((3000, 1), (100, None)):
            e = self.engine(lambda command: None, yields)
            threading.Timer(0.4, lambda e=e: [e.lines.put("ENC OK 5 1 1 9") for _ in range(2)]).start()
            _, seen = self.beside(e, weight, lambda e=e: e.encode_images([("/a", "/a.o"), ("/b", "/b.o")]))
            self.assertEqual(seen, ["ENC /a /a.o /b /b.o"])

    def test_a_long_read_gives_way_to_every_encode_of_an_engine_that_cannot(self):
        for encode in (lambda e: e.encode_images([(f"/{i}", f"/{i}.o") for i in range(10)]), lambda e: e.encode_video("/v", "/v.o")):
            e = self.engine(lambda command: ["ENC OK 5 1 1 9"] * (1 if command.startswith("ENCV") else 10), None)
            e.ctl.acquire()                                                 # the read under way
            th = threading.Thread(target=encode, args=(e,))
            th.start()
            while not e.wait_lens:
                time.sleep(0.005)
            waits = e._shorter_waiting(e.PASS_MIN)
            e.ctl.release()
            th.join(10)
            self.assertEqual((waits, th.is_alive()), (1, False))


class Turns(unittest.TestCase):
    """Much shorter requests pass a long one that waits, but only until they add up to its own length."""

    SHORT = [("short", 100)] * 30

    def line(self, *asked):
        """The names in the order in which they take the control lines, when `asked` came one after another while the lines were
        taken: (name, tokens), with a third for a read that gave way before (True) or does so once, with this much left. The
        client of "gone" leaves before the next one comes. "early" is left out: equals take the lines in any order."""
        e, order, threads = ProcessEngine("missing-executable", [], lazy=True), [], []
        e.alive = lambda: True

        def take(name, size, left, after, rest):
            turn = e._take_control(left, size, after_epoch=after)
            try:
                while True:
                    next(turn)
            except StopIteration as end:
                if not end.value:
                    return
            order.append(name)
            if rest:                                        # it waits again before the lines are free
                wait(name, rest, left, e.ctl_epoch)
            e._release_control()

        def wait(name, size, left, after=None, rest=0):
            before = len(e.wait_lens)
            threads.append(threading.Thread(target=take, args=(name, size, left, after, rest), daemon=True))
            threads[-1].start()
            while len(e.wait_lens) == before:
                time.sleep(0.001)
        with e.ctl:
            for name, size, *gave in asked:
                left = threading.Event()
                wait(name, size, left, *((e.ctl_epoch - 1,) if gave == [True] else (None, *gave)))
                if name == "gone":
                    left.set()
                    threads[-1].join(5)
        end = time.monotonic() + 10
        for th in threads:                                  # one that waits again adds its thread while it is joined
            th.join(max(0, end - time.monotonic()))
        self.assertEqual((e.waiting, e.wait_lens, e.ctl.locked()), (0, [], False))
        return " ".join(f"{len(list(g))} {name}" for name, g in itertools.groupby(n for n in order if n != "early"))

    def test_short_ones_pass_until_they_add_up_to_its_length(self):
        picture = ("picture", 2048)
        self.assertEqual(self.line(picture, *self.SHORT), "8 short 1 picture 22 short", "256 tokens each")
        self.assertEqual(self.line(*[("early", 100)] * 3, picture, *self.SHORT), "8 short 1 picture 22 short")
        self.assertEqual(self.line(("text", 5000), *[("middle", 1000)] * 9), "5 middle 1 text 4 middle")
        self.assertEqual(self.line(picture, ("gone", 2048), *self.SHORT), "8 short 1 picture 22 short")

    def test_a_read_that_gave_way_goes_on_after_2048_tokens(self):
        self.assertEqual(self.line(("read", 20000, True), *self.SHORT), "8 short 1 read 22 short")
        self.assertEqual(self.line(("text", 3000), ("read", 4096, True), *self.SHORT), "8 short 1 read 12 short 1 text 10 short")
        # the third read makes the text the next one and is not left half done for it; what goes on is not counted again
        self.assertEqual(self.line(("text", 12000), *[("read", 4000, 3000)] * 4), "6 read 1 text 2 read")

    def test_what_waits_for_a_read_is_not_counted_for(self):
        """The picture may not pass the read, and the read not the text: counted for the picture, none of them would go."""
        self.assertEqual(self.line(("picture", 2048), ("text", 1500), ("read", 3000, True), *self.SHORT),
                         "6 short 1 text 8 short 1 read 8 short 1 picture 8 short")

    def test_each_that_passes_counts_for_one(self):
        """Counted for all, eight short ones would put every picture that waits before the other short ones."""
        self.assertEqual(self.line(("text", 20000), ("first", 2048), ("second", 2048), *self.SHORT),
                         "8 short 1 first 8 short 1 second 14 short 1 text")


class TwoRequests(unittest.TestCase):
    def test_the_same_picture_is_encoded_once_and_another_reaches_the_engine_meanwhile(self):
        go, sent = threading.Event(), []

        class Eng:
            def encode_images(self, jobs, **_):
                data = [img.read_bytes() for img, _ in jobs]
                sent.append(data)
                if data == [b"a"]:
                    go.wait(10)
                for _, out in jobs:
                    Path(out).write_bytes(b"sve")
                return ["OK 7 2 2 5"] * len(jobs)

        v = EngineVision({})
        self.addCleanup(shutil.rmtree, v.dir, ignore_errors=True)
        v.attach(Eng())
        counts = []
        threads = [threading.Thread(target=lambda: counts.append(v.encode([b"a"])[1])) for _ in range(2)]
        for th in threads:
            th.start()
        while not sent:
            time.sleep(0.005)
        self.assertEqual(v.encode([b"b"])[1], [7])                         # not held up by the encode under way
        go.set()
        for th in threads:
            th.join(10)
        self.assertEqual((counts, sent), ([[7], [7]], [[b"a"], [b"b"]]))
        self.assertEqual((v.cache_bytes, v.pinned, v.under_way), (6, {}, set()))


if __name__ == "__main__":
    unittest.main()
