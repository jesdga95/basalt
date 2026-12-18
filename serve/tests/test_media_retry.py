import threading
import unittest
from unittest import mock

from serve.engine.errors import EngineError
from serve.engine.process import ProcessEngine


class MediaRetry(unittest.TestCase):
    def test_a_missing_media_handle_retries_once_with_legacy_embeddings(self):
        engine = object.__new__(ProcessEngine)
        manifest = mock.Mock()
        manifest.legacy_path.return_value = "verified.sve"

        def generate(ids, limit, sampling, cancel, embeddings, *rest):
            if embeddings is manifest:
                yield None
                raise EngineError("media cache miss")
            self.assertEqual(embeddings, "verified.sve")
            yield 41

        engine._generate_once = mock.Mock(side_effect=generate)
        self.assertEqual(list(engine.generate([1], 1, {}, threading.Event(), embeddings=manifest)), [None, 41])
        manifest.legacy_path.assert_called_once_with()
        self.assertEqual(engine._generate_once.call_count, 2)

    def test_a_failure_after_the_first_token_is_not_replayed(self):
        engine = object.__new__(ProcessEngine)
        manifest = mock.Mock()

        def generate(*args):
            yield 41
            raise EngineError("media cache miss")

        engine._generate_once = generate
        out = engine.generate([1], 1, {}, threading.Event(), embeddings=manifest)
        self.assertEqual(next(out), 41)
        with self.assertRaisesRegex(EngineError, "media cache miss"):
            next(out)
        manifest.legacy_path.assert_not_called()

    def test_cancelled_miss_does_not_retry(self):
        engine = object.__new__(ProcessEngine)
        manifest = mock.Mock()
        cancel = threading.Event()
        cancel.set()

        def generate(*args):
            raise EngineError("media cache miss")
            yield

        engine._generate_once = generate
        self.assertEqual(list(engine.generate([1], 1, {}, cancel, embeddings=manifest)), [])
        manifest.legacy_path.assert_not_called()

    def test_fallback_failure_is_not_replayed(self):
        engine = object.__new__(ProcessEngine)
        manifest = mock.Mock()

        def generate(*args):
            raise EngineError("media cache miss")
            yield

        engine._generate_once = mock.Mock(side_effect=generate)
        with self.assertRaisesRegex(EngineError, "media cache miss"):
            list(engine.generate([1], 1, {}, threading.Event(), embeddings=manifest))
        self.assertEqual(engine._generate_once.call_count, 2)
