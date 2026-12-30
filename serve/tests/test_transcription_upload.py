"""Transcription options on both upload transports, before dispatch to ASR."""
import json
import unittest
from email.message import Message

from serve.audio_input import upload
from serve.engine.audio import AudioError
from serve.tests.test_audio_input import FORM, OPENAI, WAV, multipart


def parse(body, content_type="application/json"):
    headers = Message()
    headers["Content-Type"] = content_type
    return upload(body, headers)


def inline(**options):
    return parse(json.dumps({"model": "local", "input_audio": OPENAI["input_audio"], **options}).encode())


def form(*options):
    return parse(multipart(("file", WAV), ("model", b"local"), *options), FORM)


class TranscriptionUpload(unittest.TestCase):
    def test_dictation_clients(self):
        expected = ("local", WAV, "json", False)
        self.assertEqual(form(("response_format", b"json"), ("language", b"en")), expected)
        self.assertEqual(form(("language", b"fr"), ("response_format", b"json")), expected)
        for lang in ("", "auto", "fr-CA", "zh-Hant-TW", "es-419"):
            self.assertEqual(inline(language=lang), expected)
        for fmt in ("flac", "ogg"):
            self.assertEqual(inline(input_audio=dict(OPENAI["input_audio"], format=fmt)), expected)

    def test_streaming_and_segment_formats(self):
        self.assertEqual(form(("stream", b"true")), ("local", WAV, "json", True))
        self.assertEqual(inline(stream=True), ("local", WAV, "json", True))
        self.assertEqual(inline(response_format="text", stream=False), ("local", WAV, "text", False))
        expected = ("local", WAV, "verbose_json", False)
        self.assertEqual(form(("language", b"auto"), ("timestamp_granularities[]", b"segment"),
                              ("response_format", b"verbose_json"), ("chunking_strategy", b"auto"),
                              ("temperature", b"0.0"), ("stream", b"false")), expected)
        self.assertEqual(inline(response_format="verbose_json", timestamp_granularities=["segment"],
                                temperature=0, chunking_strategy="auto"), expected)

    def test_bad_options(self):
        for options in ({"stream": 1}, {"stream": "true"}, {"stream": None},
                        {"stream": True, "response_format": "text"},
                        {"stream": True, "response_format": "verbose_json"},
                        {"timestamp_granularities": ["segment"]},
                        {"timestamp_granularities": ["word"], "response_format": "verbose_json"},
                        {"timestamp_granularities": "segment", "response_format": "verbose_json"},
                        {"response_format": "diarized_json"}, {"chunking_strategy": {"type": "server_vad"}},
                        {"temperature": False}, {"temperature": "0"}, {"temperature": 0.1},
                        {"language": None}, {"language": "en\n"}, {"language": "en" + "-CA" * 21},
                        {"input_audio": {"url": "https://example.org/audio.wav"}}, {"file": "/tmp/speech.wav"}):
            with self.subTest(options=options):
                with self.assertRaises(AudioError) as error:
                    inline(**options)
                self.assertEqual(error.exception.status, 400)
        for key, value in (("stream", b"True"), ("stream", b"0"), ("language", b"en--US"),
                           ("language", b"x" * 1025), ("temperature", b"1"), ("chunking_strategy", b"vad"),
                           ("timestamp_granularities[]", b"word")):
            with self.subTest(key=key), self.assertRaises(AudioError):
                form((key, value))

    def test_unsupported_options_are_not_silently_ignored(self):
        for key in ("prompt", "diarization", "known_speaker_names", "file_url"):
            with self.assertRaisesRegex(AudioError, key):
                inline(**{key: "unused"})
            with self.assertRaisesRegex(AudioError, key):
                form((key, b"unused"))

    def test_duplicate_fields(self):
        with self.assertRaisesRegex(AudioError, "duplicate"):
            form(("stream", b"true"), ("stream", b"false"))
        for data in (b'{"stream":false,"stream":true}', b'{"input_audio":{"format":"wav","format":"mp3"}}'):
            with self.assertRaisesRegex(AudioError, "duplicate"):
                parse(data)
