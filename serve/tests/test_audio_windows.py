"""Uploaded speech owns each sample once, with bounded reads and context at hard cuts."""
import io
import unittest
import wave
from unittest import mock

import numpy as np

from serve.engine import waveform as wf
from serve.engine.audio import AudioError
from serve.engine.errors import ClientGone
from serve.engine.waveform import RATE
from serve.tests.test_audio_engine import wav


def encode(samples, rate, fmt="FLAC"):
    import soundfile as sf

    out = io.BytesIO()
    sf.write(out, samples, rate, format=fmt, subtype="PCM_16" if fmt == "FLAC" else "FLOAT")
    return out.getvalue()


class AudioWindows(unittest.TestCase):
    def check_windows(self, data, expected, cuts):
        parts = list(wf.windows(data, None))
        self.assertEqual(len(parts), len(cuts) + 1)
        start = left = 0
        for (a, b, samples, l, r), (end, right) in zip(parts, [*cuts, (len(expected), 0)]):
            self.assertEqual((a, b, l, r), (start, end, left, right))
            self.assertLessEqual(len(samples), 30 * RATE)
            np.testing.assert_array_equal(samples, expected[start - left:end + right])
            start, left = end, right

    def test_single_window_and_hard_cuts(self):
        pcm = np.random.default_rng(3).integers(-16000, 16000, 55 * RATE + 1, dtype="<i2")
        expected = pcm.astype("f4") / 32768
        short = wav(pcm[:30 * RATE].tobytes())
        self.check_windows(short, wf.waveform(short), [])
        self.check_windows(wav(pcm[:30 * RATE + 1].tobytes()), expected[:30 * RATE + 1], [(24 * RATE, RATE)])
        long = wav(pcm.tobytes())
        self.check_windows(long, expected, [(24 * RATE, RATE), (48 * RATE, RATE)])
        with self.assertRaises(AudioError) as exc:
            wf.waveform(long)
        self.assertEqual(exc.exception.status, 413)

    def test_pause_after_hard_cut(self):
        pcm = np.full(56 * RATE, 8192, "<i2")
        pcm[24 * RATE:24 * RATE + RATE // 5] = 0  # Too brief to cut without context.
        pcm[44 * RATE:46 * RATE] = 0
        self.check_windows(wav(pcm.tobytes()), pcm.astype("f4") / 32768, [(24 * RATE, RATE), (45 * RATE, 0)])

    def test_stereo_flac_matches_one_pass_resampling(self):
        rate = 11025
        pcm = np.random.default_rng(7).integers(-16000, 16000, (31 * rate + 7, 2), dtype="i2")
        ref = wf._resample(pcm.astype("f4").mean(axis=1) / 32768, rate)
        self.assertEqual(len(ref), (len(pcm) * RATE + rate - 1) // rate)
        self.check_windows(encode(pcm, rate), ref, [(24 * RATE, RATE)])

    def test_long_reads_are_bounded_and_cancellable(self):
        import soundfile as sf

        pcm = np.zeros(65 * RATE, "i2")
        for data, cls, method in ((wav(pcm.tobytes()), wave.Wave_read, "readframes"),
                                  (encode(pcm, RATE), sf.SoundFile, "read")):
            check = mock.Mock()
            with mock.patch.object(cls, method, autospec=True, side_effect=getattr(cls, method)) as read:
                windows = wf.windows(data, check)
                next(windows)
                counts = [call.args[1] for call in read.call_args_list]
                self.assertTrue(counts and all(0 < n <= 11 * RATE for n in counts))
                self.assertLess(sum(counts), len(pcm))
                check.side_effect = ClientGone
                with self.assertRaises(ClientGone):
                    next(windows)
                self.assertEqual(read.call_count, len(counts))

    def test_limits_and_malformed_tail(self):
        for data in (wav(bytes(800 * 2), 8009), wav(bytes(31 * RATE * 2))[:-1],
                     encode(np.r_[np.zeros(31 * RATE, "f4"), np.nan], RATE, "WAV")):
            with self.assertRaises(AudioError) as exc:
                list(wf.windows(data, None))
            self.assertEqual(exc.exception.status, 400)
        self.assertEqual(next(wf.windows(wav(bytes(801 * 2), 8009), None))[1], 1601)
        with mock.patch.object(wf, "UPLOAD_SECONDS", 31):
            for data in (wav(bytes((31 * RATE + 1) * 2)), encode(np.zeros(31 * RATE + 1, "i2"), RATE)):
                with self.assertRaises(AudioError) as exc:
                    next(wf.windows(data, self.fail))
                self.assertEqual(exc.exception.status, 413)
