import hashlib
import io
import itertools
import math
import struct
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from serve.audio_input import encode_projected
from serve.engine.audio import Audio, AudioError, SpeechRow, attach_rows, codebook, prefix_beam, project_rows
from serve.engine.waveform import waveform
from serve.util.lazy import Lazy
from serve.util.text import ByteTokenizer
from tools.tokenizer import Tokenizer


def wav(data, rate=16000, channels=1, width=2):
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setparams((channels, width, rate, 0, "NONE", ""))
        w.writeframes(data)
    return out.getvalue()


class Projection(unittest.TestCase):
    def test_prefix_beam_matches_exhaustive_ctc(self):
        probs = np.array([[.75, .2, .05], [.15, .25, .6], [.55, .15, .3]])
        expected = {}
        for path in itertools.product(range(3), repeat=len(probs)):
            labels = tuple(k for k, _ in itertools.groupby(path) if k != 2)
            prob = math.prod(probs[i, j] for i, j in enumerate(path))
            expected[labels] = expected.get(labels, 0.) + prob
        beam = prefix_beam(np.log(probs), 2, 32)
        self.assertEqual(beam.keys(), expected.keys())
        for seq, prob in expected.items():
            self.assertAlmostEqual(sum(beam[seq]), prob / max(expected.values()))
        self.assertIn((0, 0), beam)
        with self.assertRaises(AudioError):
            prefix_beam(np.array([[np.nan, 0]]), 1)

    def test_host_bpe_and_control_isolation(self):
        tok = Tokenizer(list("bca<>") + ["ab", "<a>"], [], [1] * 6 + [3])
        self.assertEqual(codebook(tok, ["ab", "cb", "<a>"]), [(5,), (1, 0), (3, 2, 4)])
        with self.assertRaises(ValueError):
            codebook(tok, ["z"])

    def test_posterior_keeps_boundaries_and_best_id(self):
        beam = {(0, 1): (.6, .4), (2, 1): (0., .25), (1, 0): (0., .4)}
        ids = project_rows(beam, [(3,), (6, 7), (8,)])
        self.assertEqual(ids, (3, 6, 7))
        self.assertEqual(ids[0].weights, ((3, .8), (8, .2)))
        self.assertIs(type(ids[1]), int)
        self.assertEqual(project_rows({(3,): (1., 0.)}, [(3,), (4,)]), ())

    def test_template_boundaries(self):
        tok = ByteTokenizer()
        pos = "<|im_end|>"
        text = pos + "clip" + pos
        spans = {"clip": (7, 8)}
        ids = encode_projected(tok, text, [(0, len(text))], spans)
        self.assertEqual(ids, [*pos.encode(), 7, 8, *pos.encode()])
        for invalid in ("lost", "clipclip"):
            with self.assertRaises(AudioError):
                encode_projected(tok, invalid, [], spans)

    def test_wire_positions_and_sparse_rows(self):
        emb = SimpleNamespace(path=None)
        ids = [4, 4, 9, SpeechRow(17, ((17, .75), (23, .25))), 6]
        with tempfile.TemporaryDirectory() as d:
            attach_rows([1, 2], emb)
            self.assertIsNone(emb.path)
            emb.path = Path(d) / "mixed"
            emb.path.write_bytes(b"SVE1")
            attach_rows(ids, emb)
            self.assertIs(type(ids[3]), int)
            self.assertEqual(emb.path.read_bytes(),
                             b"SVE1" + struct.pack("<4s4iifif", b"SVE2", 3, 17, 2, 0, 17, .75, 23, .25))

    def test_lazy_load_and_release_on_errors(self):
        tok = Lazy(lambda: Tokenizer(["b", "a"], []))
        audio = Audio("demo.basalt", tok)
        data = wav(bytes(3200))
        scores = np.array([[2., 0., -10., -10.], [-10., -10., 5., -10.], [0., 4., -10., -10.]])
        with mock.patch("tools.audio_pack.load_audio", return_value=({}, ["a", "b"])) as load, \
                mock.patch("serve.engine.acoustic.logits", return_value=scores) as infer:
            with audio.turn, self.assertRaises(AudioError) as exc:
                audio.project(data)
            self.assertEqual(exc.exception.status, 429)
            load.assert_not_called()
            self.assertFalse(tok.built)
            self.assertEqual(audio.transcribe(data), "ab")
            self.assertTrue(tok.built)
            self.assertEqual(audio.project(data), (1, 0))
            infer.return_value = np.zeros((1, 2))
            with self.assertRaises(AudioError):
                audio.project(data)
            self.assertFalse(audio.turn.locked())
            load.assert_called_once_with(Path("demo.basalt"))

    def test_microphone_uses_the_same_pcm_and_decoder_as_a_wav(self):
        audio = Audio("demo.basalt", Tokenizer(["b", "a"], []))
        pcm = struct.pack("<hhh", -32768, 0, 32767) * 800
        scores = np.array([[2., 0., -10., -10.], [-10., -10., 5., -10.], [0., 4., -10., -10.]])
        with mock.patch("tools.audio_pack.load_audio", return_value=({}, ["a", "b"])), \
                mock.patch("serve.engine.acoustic.logits", return_value=scores) as infer:
            self.assertEqual(audio.transcribe_pcm(pcm), audio.transcribe(wav(pcm)))
            np.testing.assert_array_equal(infer.call_args_list[0].args[0], infer.call_args_list[1].args[0])
            audio.transcribe_pcm(pcm[:2])
            np.testing.assert_array_equal(infer.call_args.args[0], [-1.] + [0.] * 1599)
            for invalid in (b"", b"x", bytes(31 * 32000)):
                with self.assertRaises(AudioError):
                    audio.transcribe_pcm(invalid)
            self.assertFalse(audio.turn.locked())

    def test_visual_cache_retries_retain_speech(self):
        from serve.engine.media_file import Media, MediaFile, MediaManifest

        with tempfile.TemporaryDirectory() as d:
            vision = mock.Mock()
            vision._ensure_workdir.return_value = Path(d)
            item = Media("source", "b" * 32, 3, b"SVE1", digest=hashlib.sha256(b"SVE1").hexdigest())
            path = Path(d) / "handles"
            path.write_bytes(b"SVM1\nhandle\n")
            for file in (MediaFile(vision, [], [item]), MediaManifest(path, [b"SVE1"], lambda: None)):
                ids = [1, SpeechRow(5, ((5, .55), (6, .45))), 2]
                attach_rows(ids, SimpleNamespace(path=file))
                speech = Path(file).read_bytes()[-36:]
                self.assertEqual(speech[:4], b"SVE2")
                if isinstance(file, MediaFile):
                    self.assertEqual(file._recover_rows(), [item])
                    file._write([item])
                    self.assertEqual(file._recover_rows(), [item])
                else:
                    file.legacy_path()
                self.assertTrue(Path(file).read_bytes().endswith(b"SVE1" + speech))


class Waveform(unittest.TestCase):
    def test_stereo_pcm(self):
        for width in range(1, 5):
            with self.subTest(width=width):
                frame = (1 << (8 * width - 2)).to_bytes(width, "little") + bytes(width)
                x = waveform(wav(frame * 1600, channels=2, width=width))
                self.assertEqual(x.shape, (1600,))
                np.testing.assert_allclose(x, -.75 if width == 1 else .25)

    def test_resampling_suppresses_aliasing(self):
        for freq, gain in ((800, .5), (16000, 0.)):
            values = np.sin(np.arange(9600) * (2 * np.pi * freq / 48000))
            x = waveform(wav((values * 16384).astype("<i2").tobytes(), rate=48000))
            self.assertEqual(len(x), 3200)
            self.assertAlmostEqual(float(np.max(np.abs(x[50:-50]))), gain, places=3)

    def test_limits(self):
        for data in (b"oops", wav(bytes(30)), wav(bytes(3200))[:-4], wav(bytes(6400), channels=4),
                     wav(bytes(3200), rate=4000), wav(bytes(32000 * 31))):
            with self.assertRaises(AudioError):
                waveform(data)

    def test_compressed_and_float_inputs(self):
        import soundfile as sf

        for fmt, subtype in (("MP3", "MPEG_LAYER_III"), ("FLAC", "PCM_16"), ("OGG", "VORBIS"), ("WAV", "FLOAT")):
            with self.subTest(fmt=fmt):
                recording = io.BytesIO()
                sf.write(recording, np.zeros(8000, "f4"), 16000, format=fmt, subtype=subtype)
                data = waveform(recording.getvalue())
                self.assertEqual(data.shape, (8000,))
                self.assertTrue(np.isfinite(data).all())
        recording = io.BytesIO()
        sf.write(recording, np.full(8000, np.nan, "f4"), 16000, format="WAV", subtype="FLOAT")
        with self.assertRaises(AudioError):
            waveform(recording.getvalue())
