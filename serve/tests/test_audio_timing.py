"""Acoustic timing, context ownership and cancellation through the real transcription path."""
import itertools
import unittest
from unittest.mock import patch

import numpy as np

from serve.audio_input import transcription
from serve.engine.audio import Audio, AudioError
from serve.engine.audio_timing import alignment, timed_text
from serve.engine.errors import ClientGone
from serve.tests.test_audio_engine import wav
from serve.util.text import ByteTokenizer


class Timing(unittest.TestCase):
    def test_alignment_matches_exhaustive_paths(self):
        scores = np.random.default_rng(1).normal(size=(6, 3))
        best = {}
        for path in itertools.product(range(3), repeat=len(scores)):
            labels = tuple(n for n, _ in itertools.groupby(path) if n != 2)
            best[labels] = max(best.get(labels, -np.inf), sum(scores[i, n] for i, n in enumerate(path)))
        for labels, score in best.items():
            path = [2] * len(scores)
            for (a, b), n in zip(alignment(scores, labels, 2), labels):
                self.assertLess(a, b)
                path[a:b] = [n] * (b - a)
            self.assertEqual(tuple(n for n, _ in itertools.groupby(path) if n != 2), labels)
            self.assertAlmostEqual(sum(scores[i, n] for i, n in enumerate(path)), score)

    def test_pause_and_split_utf8(self):
        for glm, fps in ((True, 50), (False, 13)):
            scores = np.zeros((3 * fps, 4))
            scores[:, 3] = 1
            scores[0, 0] = scores[fps, 1] = scores[2 * fps, 2] = 3

            def decode(seq):
                return b"".join((b"\xc3", b"\xa9", b" day")[i] for i in seq).decode(errors="replace")

            spans = timed_text(scores, (0, 1, 2), 3, decode, glm, 10., 13.)
            self.assertEqual([(a, t) for a, _, t in spans], [(10., "é"), (12., " day")])
            self.assertAlmostEqual(spans[-1][1], 12.02 if glm else 12.08)

    def test_context_never_owns_output(self):
        data = wav(b"\x00\x10" * (31 * 16000))
        audio = Audio("test", ByteTokenizer())
        audio.rows = [(97,), (98,)]
        for glm, fps in ((True, 50), (False, 13)):
            audio.weights = {"tower.conv1.weight": None} if glm else {}

            def scores(n):
                s = np.full((n * fps, 3 if glm else 4), -30.)
                s[:, 2] = 1
                return s

            first, second = scores(25), scores(8)
            first[-fps - 1, 0] = second[fps, 1] = 10
            first[-1, 1] = second[0, 0] = 10
            with patch("serve.engine.acoustic.logits", side_effect=[first, second]):
                result = transcription(audio, data, lambda: None, verbose=True)
            self.assertEqual(result["text"], "a b")
            self.assertEqual(result["duration"], 31.)
            one, two = result["segments"]
            self.assertEqual(one["end"], 24.)
            self.assertEqual(two["start"], 24.)

    def test_cancel_and_failed_write_release_encoder(self):
        data = wav(b"\x00\x10" * (55 * 16000))
        audio = Audio("test", ByteTokenizer())
        events = []

        def check():
            if events:
                raise ClientGone()

        def broken(event):
            raise BrokenPipeError()

        with patch.object(audio, "_recognize", return_value=[(0., .5, "go")]) as infer:
            with self.assertRaises(ClientGone):
                transcription(audio, data, check, emit=events.append)
            self.assertEqual(infer.call_count, 1)
            self.assertEqual(events, [{"type": "transcript.text.delta", "delta": "go"}])
            self.assertFalse(audio.turn.locked())
            with self.assertRaises(BrokenPipeError):
                transcription(audio, data, lambda: None, emit=broken)
            self.assertFalse(audio.turn.locked())
            with audio.turn, self.assertRaises(AudioError) as error:
                transcription(audio, data, lambda: None)
            self.assertEqual(error.exception.status, 429)
