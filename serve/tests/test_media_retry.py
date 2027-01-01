import threading
import unittest
from unittest import mock

from serve.api.grammar import GPROMPT_KEY, REQUEST_KEY as GRAMMAR_KEY
from serve.engine.errors import EngineError
from serve.engine.media_file import MediaFile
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


class NamedMedia(unittest.TestCase):
    """A request that names media the engine has read before: it asks for the rows of those it has to read again."""

    def setUp(self):
        self.engine = object.__new__(ProcessEngine)
        self.media = mock.Mock(spec=MediaFile)

    def run_with(self, *passes, cancel=None):
        """The tokens of a request whose engine answers with `passes` in turn (an exception ends its pass)."""
        passes = iter(passes)

        def generate(ids, limit, sampling, cancel, embeddings, *rest):
            self.assertIs(embeddings, self.media)
            for item in next(passes):
                if isinstance(item, Exception):
                    raise item
                yield item
        self.engine._generate_once = mock.Mock(side_effect=generate)
        return self.engine.generate([1], 1, {}, cancel or threading.Event(), embeddings=self.media)

    def test_the_rows_asked_for_are_supplied_until_the_request_runs(self):
        self.media.supply.return_value = True
        out = list(self.run_with([None, EngineError("media rows needed 0")], [EngineError("media rows needed 0,1")], [None, 41, 42]))
        self.assertEqual(out, [None, None, 41, 42])
        self.assertEqual([c.args for c in self.media.supply.call_args_list], [("media rows needed 0",), ("media rows needed 0,1",)])
        self.media.read.assert_called_once_with()

    def test_media_count_as_read_at_the_first_token_only(self):
        out = self.run_with([None, 41, 42])
        next(out)
        self.media.read.assert_not_called()
        self.assertEqual(next(out), 41)
        self.media.read.assert_called_once_with()
        self.assertEqual(list(out), [42])
        self.media.read.assert_called_once_with()

    def test_a_reply_that_lost_its_slot_goes_on_after_its_tokens(self):
        self.media.supply.return_value = True
        self.run_with()
        sent = []

        def generate(ids, limit, sampling, cancel, embeddings, *rest):
            sent.append((list(ids), limit, dict(sampling)))
            yield from [41, 42] if len(sent) == 1 else [43]
            if len(sent) == 1:
                raise EngineError("media rows needed 0")
        self.engine._generate_once = generate
        out = list(self.engine.generate([1, 2], 5, {GRAMMAR_KEY: "g"}, threading.Event(), embeddings=self.media))
        self.assertEqual(out, [41, 42, 43])
        self.assertEqual(sent, [([1, 2], 5, {GRAMMAR_KEY: "g"}), ([1, 2, 41, 42], 3, {GRAMMAR_KEY: "g", GPROMPT_KEY: 2})])
        self.media.read.assert_called_once_with()

    def test_a_reader_older_than_named_media_reports_its_version_without_retrying(self):
        for version in ("0.9.0", "0.10.0"):
            with self.subTest(version=version):
                self.engine.info["engine"] = version
                with self.assertRaises(EngineError) as failed:
                    list(self.run_with([EngineError("bad embeddings file")]))
                self.assertIn("bad embeddings file", str(failed.exception))
                self.assertIn(version, str(failed.exception))
                self.assertIn("same release", str(failed.exception))
                self.assertEqual(self.engine._generate_once.call_count, 1)
                self.media.supply.assert_not_called()

    def test_a_bad_file_alone_does_not_identify_an_old_reader(self):
        for version in (None, "unknown", "0.11.0", "0.12.0", "1.0.0"):
            with self.subTest(version=version):
                self.engine.info["engine"] = version
                with self.assertRaisesRegex(EngineError, "^bad embeddings file$"):
                    list(self.run_with([EngineError("bad embeddings file")]))

    def test_a_reader_that_already_read_the_media_keeps_the_error(self):
        self.engine.info["engine"] = "0.10.0"
        with self.assertRaisesRegex(EngineError, "^bad embeddings file$"):
            list(self.run_with([41, EngineError("bad embeddings file")]))
        self.media.read.assert_called_once_with()

    def test_a_request_that_cannot_be_helped_fails(self):
        for passes, supplied in (([EngineError("media rows needed 0")], False), ([EngineError("another refusal")], True)):
            with self.subTest(passes=passes):
                self.media.supply.return_value = supplied
                with self.assertRaises(EngineError):
                    list(self.run_with(passes))
                self.assertEqual(self.engine._generate_once.call_count, 1)

    def test_a_cancelled_request_is_not_sent_again(self):
        cancel = threading.Event()
        cancel.set()
        self.assertEqual(list(self.run_with([EngineError("media rows needed 0")], cancel=cancel)), [])
        self.media.supply.assert_not_called()


if __name__ == "__main__":
    unittest.main()
