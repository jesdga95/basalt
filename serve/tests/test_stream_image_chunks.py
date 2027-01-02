"""Image chunks in a streaming-input session: an ids chunk carries one data-URI image beside the caller's
vision wrapper (one pad); the session encodes it through the chat path's machinery, expands the pad to the
encoder's token count, and hands the engine the embeddings file - so prompt_tokens includes the image and
the session's prefix continues exactly. The refusals are the request's own (400 before the answer starts,
an error event after), as the route's other bad chunks are."""
import base64
import gc
import hashlib
import json
import os
import tempfile
import threading
import unittest
import weakref
from pathlib import Path
from unittest import mock

from serve.engine import image_source
from serve.engine.errors import EngineError
from serve.engine.image_source import load_image
from serve.engine.media_file import Media, MediaFile, ReadMedia
from serve.engine.mock import MockEngine
from serve.models import Dialect
from serve.prompt import PromptText
from serve.protocol import InputStream, StreamingInput
from serve.tests import test_completions_stream as base
from serve.util.text import IM_END

REQUEST, ndjson = base.REQUEST, base.ndjson

DATA = "data:image/webp;base64," + base64.b64encode(b"RIFFfake-webp-pixels").decode()


class FakeVision:
    """The encoder stand-in: real data-URL reading (load_image validates and decodes), a scripted token
    count per image, and a real embeddings file for run_raw to hand the engine and remove."""

    mode = "dynamic"
    in_engine = False

    def __init__(self, rows=3):
        self.rows, self.reads, self.encodes, self.paths = rows, [], [], []

    def alive(self):
        return True

    def read(self, sources, allowed=None):
        self.reads.append(list(sources))
        return [load_image(s, allowed) for s in sources]

    def encode(self, datas):
        self.encodes.append(list(datas))
        fd, name = tempfile.mkstemp(prefix="basalt-stream-image-")
        with os.fdopen(fd, "wb") as out:
            out.write(b"\x00" * (8 * self.rows * len(datas)))
        self.paths.append(Path(name))
        return Path(name), [self.rows] * len(datas)


class MediaFileVision(FakeVision):
    """A real MediaFile encoder stand-in, including the rows-supply path used after a media miss."""

    def __init__(self, rows=3):
        super().__init__(rows)
        self.tempdir = tempfile.TemporaryDirectory(prefix="basalt-stream-media-")
        self.dir = Path(self.tempdir.name)
        self.lock = threading.Lock()
        self.raw_keys = {}
        self.seen = ReadMedia()
        self.blobs = {}

    def _ensure_workdir(self):
        return self.dir

    def encode(self, datas):
        self.encodes.append(list(datas))
        jobs = [("image", data, None) for data in datas]
        media = []
        for data in datas:
            key = hashlib.sha256(data).hexdigest()[:32]
            known = self.seen.get(key)
            if known is None:
                blob = b"\x00" * (8 * self.rows)
                self.blobs[key] = blob
                name = key
            else:
                blob, name = None, known.name       # an already-read image can be named by its head
            media.append(Media(key, name, self.rows, blob))
        result = MediaFile(self, jobs, media)
        self.paths.append(Path(result.path))
        return result, [self.rows] * len(datas)

    def _gather(self, jobs, pins, need, stats=None):
        # supply() asks for the missing places; cached verified bytes stand in for another encoder call.
        if stats is not None:
            stats["cached"] += len(jobs)
        media = []
        for i, (_, data, _) in enumerate(jobs):
            key = hashlib.sha256(data).hexdigest()[:32]
            media.append(Media(key, key, self.rows, self.blobs[key] if i in need else None))
        return media

    def _unpin(self, pins):
        pass


class RetryMediaEngine(MockEngine):
    """Refuse the second image's first media row once, then let the session's MediaFile supply it."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.missed = False
        self.supplied_bytes = None

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None, stamps=None):
        if embeddings is not None and len(getattr(embeddings, "jobs", ())) > 1 and not self.missed:
            self.missed = True
            error = "media rows needed 0"
            if not embeddings.supply(error):
                raise EngineError(error)
            self.supplied_bytes = Path(embeddings).read_bytes()
        yield from super().generate(ids, max_new, sampling, cancel, embeddings=embeddings, session=session,
                                    stamps=stamps)
        if embeddings is not None and hasattr(embeddings, "read"):
            embeddings.read()                       # the next chunk may name this image instead of resending rows


class StreamImageChunks(base.StreamSession):
    def setUp(self):
        super().setUp()
        self.vision = FakeVision(rows=3)
        self.svc.vision = self.vision
        self.wrap = self.tok.encode("<|vision_start|><|image_pad|><|vision_end|>", parse_special=True)
        self.seen = []                              # (prompt ids, media, live, bytes) per engine request
        self._track(self.engine)

    def _track(self, engine):
        """Record each request's prompt ids and embeddings file as the engine sees them."""
        self.engine = self.svc.engine = engine
        self.svc.stop_ids = set(self.tok.encode(IM_END, parse_special=True))
        self.seen.clear()
        orig = engine.generate

        def gen(ids, max_new, sampling, cancel, embeddings=None, **kw):
            prompt = ids.ids() if isinstance(ids, PromptText) else list(ids)
            media_bytes = Path(embeddings).read_bytes() if embeddings and Path(embeddings).exists() else None
            self.seen.append((prompt, embeddings, bool(embeddings) and Path(embeddings).exists(), media_bytes))
            return orig(ids, max_new, sampling, cancel, embeddings=embeddings, **kw)

        engine.generate = gen

    def image_chunk(self, ids, uri=DATA):
        return {"prompt_tokens": ids, "multi_modal_data": {"image": uri}}

    def test_an_image_chunk_expands_the_pad_and_hands_the_engine_embeddings(self):
        body = ndjson(REQUEST, {"prompt_tokens": [65]},
                      self.image_chunk([66, *self.wrap, 67]), {"prompt_tokens": [68]})
        status, _, rest = self.post(body)
        self.assertEqual(status, 200)
        evs, _, done = self.events(rest)
        self.assertTrue(done)
        self.assertEqual("".join(e["text"] for e in evs if "text" in e), "onetwotwo")
        # the image's one pad became three (the encoder's count), between the caller's text ids
        expanded = [66, self.wrap[0], *[self.wrap[1]] * 3, self.wrap[2], 67]
        first = [65] + list(self.tok.encode("one"))
        self.assertEqual(self.seen[0][0], [65])
        self.assertEqual(self.seen[1][0], first + expanded)
        self.assertEqual(self.seen[2][0], first + expanded + list(self.tok.encode("two")) + [68])
        # The complete media file reaches the image chunk and is reused by the plain continuation.
        # It remains alive between chunks and is removed when the session ends.
        self.assertIsNone(self.seen[0][1])
        self.assertIsNotNone(self.seen[1][1])
        self.assertTrue(self.seen[1][2])
        self.assertEqual(self.seen[2][1], self.seen[1][1])
        self.assertTrue(self.seen[2][2])
        self.assertEqual(self.seen[2][3], self.seen[1][3])
        self.assertFalse(any(p.exists() for p in self.vision.paths))
        self.assertEqual(self.vision.reads, [[DATA]])
        self.assertEqual(self.vision.encodes, [[b"RIFFfake-webp-pixels"]])
        # accounting: each chunk's done and the session's done count the expanded ids
        boundaries = [e["done"] for e in evs if "chunk" in e and "done" in e]
        self.assertEqual([d["prompt_tokens"] for d in boundaries],
                         [len(s[0]) for s in self.seen])
        session = [e["done"] for e in evs if "done" in e and "chunk" not in e][0]
        self.assertEqual(session["prompt_tokens"], len(self.seen[-1][0]))

    def test_stream_false_counts_the_image_tokens_the_same(self):
        body = ndjson({**REQUEST, "stream": False}, {"prompt_tokens": [65]},
                      self.image_chunk([66, *self.wrap, 67]))
        status, _, rest = self.post(body)
        self.assertEqual(status, 200)
        out = json.loads(rest)
        self.assertEqual(out["usage"]["prompt_tokens"], len(self.seen[-1][0]))
        self.assertEqual(out["usage"]["prompt_tokens"], len([65] + list(self.tok.encode("one"))
                                                            + [66, self.wrap[0], *[self.wrap[1]] * 3, self.wrap[2], 67]))

    def test_two_image_chunks_live_in_one_session(self):
        uri2 = "data:image/png;base64," + base64.b64encode(b"png-pixels").decode()
        body = ndjson(REQUEST, self.image_chunk([65, *self.wrap, 66]),
                      self.image_chunk([67, *self.wrap, 68], uri2), {"prompt_tokens": [69]})
        status, _, rest = self.post(body)
        self.assertEqual(status, 200)
        evs, _, done = self.events(rest)
        self.assertTrue(done)
        run = [self.wrap[0], *[self.wrap[1]] * 3, self.wrap[2]]
        first = [65, *run, 66] + list(self.tok.encode("one"))
        self.assertEqual(self.seen[0][0], [65, *run, 66])
        self.assertEqual(self.seen[1][0], first + [67, *run, 68])
        self.assertTrue(self.seen[0][2] and self.seen[1][2])       # both requests had a live media file
        self.assertNotEqual(self.seen[0][1], self.seen[1][1])      # the second file contains both images
        self.assertEqual(self.vision.encodes,
                         [[b"RIFFfake-webp-pixels"], [b"RIFFfake-webp-pixels", b"png-pixels"]])
        self.assertEqual(len(self.seen[1][3]), 2 * 3 * 8)
        self.assertEqual(self.seen[2][1], self.seen[1][1])         # plain continuation reuses both images
        self.assertTrue(self.seen[2][2])
        self.assertEqual(self.seen[2][3], self.seen[1][3])
        self.assertEqual(len(self.vision.encodes), 2)              # no re-encode for the plain chunk
        self.assertFalse(any(p.exists() for p in self.vision.paths))
        session = [e["done"] for e in evs if "done" in e and "chunk" not in e][0]
        self.assertEqual(session["prompt_tokens"], len(self.seen[-1][0]))

    def test_replaced_media_objects_are_released_between_image_chunks(self):
        self.vision = MediaFileVision(rows=3)
        self.svc.vision = self.vision
        self.addCleanup(self.vision.tempdir.cleanup)
        self.engine = self.svc.engine = MockEngine(self.tok, ["one", "two"], max_context=4096)
        refs = []
        encode = self.vision.encode

        def recording_encode(datas):
            media, rows = encode(datas)
            refs.append(weakref.ref(media))
            return media, rows

        self.vision.encode = recording_encode
        stream = InputStream()
        for i in range(3):
            uri = DATA if i == 0 else "data:image/png;base64," + base64.b64encode(f"png-{i}".encode()).decode()
            stream.push(StreamingInput([65 + i, *self.wrap], multi_modal_data={"image": uri}))
        stream.close()
        gen = self.svc.run_stream(stream, 8, None, threading.Event())
        try:
            for kind, _ in gen:
                if kind == "piece" and len(refs) == 3:
                    gc.collect()
                    self.assertIsNone(refs[0](), "the first replaced MediaFile is still retained")
                    self.assertIsNone(refs[1](), "the second replaced MediaFile is still retained")
                    self.assertIsNotNone(refs[2](), "the current MediaFile must remain alive")
                    break
            else:
                self.fail("the third image chunk did not produce a piece")
        finally:
            gen.close()
        self.assertFalse(any(p.exists() for p in self.vision.paths))
        self.assertIsNone(self.svc.embeddings.path)

    def test_a_failed_replacement_unlink_is_retried_at_cleanup(self):
        for close_early in (False, True):
            with self.subTest(close_early=close_early):
                vision = MediaFileVision(rows=3)
                self.vision = self.svc.vision = vision
                self.addCleanup(vision.tempdir.cleanup)
                self.engine = self.svc.engine = MockEngine(self.tok, ["one", "two"], max_context=4096)
                stream = InputStream()
                for i in range(2):
                    uri = DATA if i == 0 else "data:image/png;base64," + base64.b64encode(b"png-1").decode()
                    stream.push(StreamingInput([65 + i, *self.wrap], multi_modal_data={"image": uri}))
                stream.close()
                gen = self.svc.run_stream(stream, 8, None, threading.Event())
                while True:
                    kind, value = next(gen)
                    if kind == "chunk" and value[0] == 0:
                        break
                old_path = vision.paths[0]
                real_unlink = Path.unlink
                failed = []

                def flaky_unlink(path, *args, **kwargs):
                    if path == old_path and not failed:
                        failed.append(path)
                        raise PermissionError("injected unlink failure")
                    return real_unlink(path, *args, **kwargs)

                with mock.patch.object(Path, "unlink", flaky_unlink):
                    try:
                        if close_early:
                            while True:
                                kind, _ = next(gen)
                                if kind == "piece" and len(vision.paths) == 2:
                                    break
                        else:
                            list(gen)
                    finally:
                        gen.close()
                self.assertEqual(failed, [old_path])
                self.assertFalse(any(p.exists() for p in vision.paths))
                self.assertIsNone(self.svc.embeddings.path)

    def test_an_ids_session_without_images_is_unchanged(self):
        body = ndjson(REQUEST, {"prompt_tokens": [65]}, {"prompt_tokens": [66]})
        status, _, rest = self.post(body)
        self.assertEqual(status, 200)
        self.assertEqual("".join(e["text"] for e in self.events(rest)[0] if "text" in e), "onetwo")
        self.assertEqual([s[1] for s in self.seen], [None, None])
        self.assertEqual(self.vision.reads, [])

    def test_a_text_chunk_with_an_image_is_a_400(self):
        body = ndjson(REQUEST, {"prompt": "A", "multi_modal_data": {"image": DATA}})
        status, _, rest = self.post(body)
        self.assertEqual(status, 400)
        self.assertIn("chat route", json.loads(rest)["error"]["message"])
        self.assertEqual(self.engine.requests, [])

    def test_a_non_data_uri_is_a_400(self):
        for uri in ("/etc/passwd", "https://x.test/a.png", "file:///tmp/a.png"):
            with self.subTest(uri=uri):
                status, _, rest = self.post(ndjson(REQUEST, self.image_chunk([65, *self.wrap], uri)))
                self.assertEqual(status, 400)
                self.assertIn("data: URIs only", json.loads(rest)["error"]["message"])
        self.assertEqual(self.engine.requests, [])

    def test_a_malformed_multi_modal_data_is_a_400(self):
        for mm in ("data:image/png;base64,AAAA", {"image": 123}, {"image": DATA, "extra": 1},
                   {"images": [DATA]}, {}):
            with self.subTest(mm=mm):
                body = ndjson(REQUEST, {"prompt_tokens": [65, *self.wrap], "multi_modal_data": mm})
                status, _, rest = self.post(body)
                self.assertEqual(status, 400)
                self.assertIn("multi_modal_data", json.loads(rest)["error"]["message"])
        self.assertEqual(self.engine.requests, [])

    def test_a_malformed_data_uri_is_refused(self):
        for uri, why in (("data:image/webp;base64,@@", "not valid base64"),
                         ("data:image/webp;base64", "comma"),
                         ("data:image/webp;base64,", "empty")):
            with self.subTest(uri=uri):
                status, _, rest = self.post(ndjson(REQUEST, self.image_chunk([65, *self.wrap], uri)))
                self.assertEqual(status, 400)
                self.assertIn(why, json.loads(rest)["error"]["message"])
        self.assertEqual(self.engine.requests, [])

    def test_an_oversized_image_is_refused(self):
        with mock.patch.object(image_source, "IMAGE_MAX_BYTES", 16):
            status, _, rest = self.post(ndjson(REQUEST, self.image_chunk([65, *self.wrap])))
        self.assertEqual(status, 400)
        self.assertIn("larger than", json.loads(rest)["error"]["message"])
        self.assertEqual(self.engine.requests, [])

    def test_a_wrapper_that_does_not_match_the_image_is_refused(self):
        start, pad, end = self.wrap
        for ids in ([65, 66],                                   # no pad
                    [65, pad],                                  # a pad not after vision_start is text
                    [65, start, pad, start, pad, end],           # two wrappers, one image
                    [65, start, pad, pad, end],                  # two pads in one wrapper
                    [65, start, pad],                           # missing closing marker
                    [65, start, pad, 66],                       # missing close before text
                    [65, start, pad, 66, end],                  # text inside the wrapper
                    [65, start, end, pad]):                     # close before the pad
            with self.subTest(ids=ids):
                status, _, rest = self.post(ndjson(REQUEST, self.image_chunk(ids)))
                self.assertEqual(status, 400)
                self.assertIn("do not match", json.loads(rest)["error"]["message"])
        self.assertEqual(self.engine.requests, [])
        self.assertEqual(self.vision.reads, [])                    # wrapper refusal precedes image I/O
        self.assertEqual(self.vision.encodes, [])

    def test_a_dialect_without_image_end_keeps_partial_wrapper_support(self):
        self.svc.dialect = Dialect()
        status, _, rest = self.post(ndjson(REQUEST, self.image_chunk([65, *self.wrap[:2]])))
        self.assertEqual(status, 200)
        self.assertTrue(self.events(rest)[2])
        self.assertEqual(self.vision.reads, [[DATA]])

    def test_vision_off_is_a_clear_error(self):
        self.svc.vision = None
        status, _, rest = self.post(ndjson(REQUEST, self.image_chunk([65, *self.wrap])))
        self.assertEqual(status, 400)
        self.assertIn("--vision", json.loads(rest)["error"]["message"])
        self.assertEqual(self.engine.requests, [])

    def test_a_bad_image_chunk_mid_session_is_an_error_event(self):
        self._track(MockEngine(self.tok, "aaaaaaaaaa", max_context=4096, delay_s=0.03))
        status, _, rest = self.post(None, parts=[ndjson(REQUEST, {"prompt_tokens": [65]}),
                                                 ndjson(self.image_chunk([66]))], pauses=[0.15])
        evs, _, done = self.events(rest)
        self.assertEqual(status, 200)                     # the answer had begun: the error is an event
        self.assertTrue(any("text" in e for e in evs))
        self.assertEqual([e["chunk"] for e in evs if "done" in e and "chunk" in e], [0])
        errors = [e["error"] for e in evs if "error" in e]
        self.assertEqual(len(errors), 1)
        self.assertIn("do not match", errors[0]["message"])
        self.assertTrue(done)
        self.assertEqual(len(self.engine.requests), 1)    # the bad chunk never generated

    def test_an_image_chunk_too_large_for_the_context_is_refused_and_cleaned_up(self):
        self.engine.max_context = 12                      # no room for the expanded prompt
        status, _, rest = self.post(ndjson({}, self.image_chunk([65, *self.wrap, 66])))
        self.assertEqual(status, 400)
        self.assertEqual(self.engine.requests, [])
        self.assertEqual(len(self.vision.encodes), 1)     # encoded, then refused by the fit
        # the embeddings file the encode left behind was removed with the refusal
        self.assertTrue(self.vision.paths)
        self.assertFalse(any(p.exists() for p in self.vision.paths))

    def test_direct_stream_validates_multi_modal_data(self):
        for mm in ("data:image/png;base64,AAAA", {"image": 123}, {"image": DATA, "extra": 1}, {}):
            with self.subTest(mm=mm):
                stream = InputStream()
                stream.push(StreamingInput([65, *self.wrap], multi_modal_data=mm))
                stream.close()
                with self.assertRaises(ValueError):
                    list(self.svc.run_stream(stream, 8, None, threading.Event()))
                self.assertIsNone(self.svc.embeddings.path)
        self.assertEqual(self.engine.requests, [])
        self.assertEqual(self.vision.reads, [])
        self.assertEqual(self.vision.encodes, [])

    def test_a_missing_prior_image_is_supplied_and_kept_for_the_next_chunk(self):
        self.vision = MediaFileVision(rows=3)
        self.svc.vision = self.vision
        self.addCleanup(self.vision.tempdir.cleanup)
        engine = RetryMediaEngine(self.tok, "aaaaaaaaaa", max_context=4096)
        self._track(engine)
        uri2 = "data:image/png;base64," + base64.b64encode(b"png-pixels").decode()
        stream = InputStream()
        stream.push(StreamingInput([65, *self.wrap], multi_modal_data={"image": DATA}))
        stream.push(StreamingInput([67, *self.wrap, 68], multi_modal_data={"image": uri2}))
        stream.push(StreamingInput([69]))
        stream.close()

        list(self.svc.run_stream(stream, 8, None, threading.Event()))

        self.assertTrue(engine.missed)                         # the second request asked for old rows
        self.assertIsNotNone(engine.supplied_bytes)
        self.assertEqual(len(self.seen), 3)
        self.assertEqual(self.seen[2][1], self.seen[1][1])     # the same complete media object continues
        self.assertEqual(self.seen[2][3], engine.supplied_bytes)
        self.assertFalse(any(p.exists() for p in self.vision.paths))
        self.assertIsNone(self.svc.embeddings.path)

    def test_direct_stream_cleans_media_when_override_fails(self):
        stream = InputStream()
        stream.push(StreamingInput([65, *self.wrap], {"temperature": 0.2}, {"image": DATA}))
        stream.close()

        def bad_override(_):
            raise ValueError("bad override")

        with self.assertRaisesRegex(ValueError, "bad override"):
            list(self.svc.run_stream(stream, 8, None, threading.Event(), check_override=bad_override))
        self.assertTrue(self.vision.paths)
        self.assertFalse(any(p.exists() for p in self.vision.paths))
        self.assertIsNone(self.svc.embeddings.path)
        self.assertEqual(self.engine.requests, [])


if __name__ == "__main__":
    unittest.main()
