"""Exercise the real upgrade and microphone turns over loopback."""
import base64
import http.client
import json
import unittest
from unittest import mock

from websockets.exceptions import ConnectionClosed, InvalidStatus
from websockets.sync.client import connect

from serve import ROOT
from serve.engine.audio import AudioError
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.tests.test_endpointing import quiet, signal
from serve.util.text import ByteTokenizer


def packet(data):
    return json.dumps({"type": "input_audio_buffer.append", "audio": base64.b64encode(data).decode()})


def send(ws, kind, **fields):
    ws.send(json.dumps({"type": kind, **fields}))


class Realtime(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        template = ChatTemplate.from_file(ROOT / "serve/chat_template.jinja")
        cls.svc = Service(MockEngine(tok, "ok"), tok, template, model_name="local")
        cls.httpd = serve(cls.svc, port=0, web_port=0)
        cls.addClassCleanup(cls.httpd.server_close)
        cls.addClassCleanup(cls.httpd.shutdown)

    def setUp(self):
        self.audio = self.svc.audio = mock.Mock()
        self.audio.transcribe_pcm.return_value = "is it ready"
        self.svc.engine.requests.clear()

    def receive(self, ws, kind):
        obj = json.loads(ws.recv(timeout=4))
        self.assertEqual(obj["type"], kind, obj)
        return obj

    def open(self, query="", **kwargs):
        url = f"ws://127.0.0.1:{self.httpd.server_port}/v1/realtime{query}"
        ws = self.enterContext(connect(url, proxy=None, open_timeout=3, close_timeout=1, **kwargs))
        self.assertEqual(self.receive(ws, "session.created")["sample_rate"], 16000)
        return ws

    def test_automatic_turns_transcribe_only_after_silence(self):
        ws = self.open()
        send(ws, "session.update", model="local", language="en")
        self.assertEqual(self.receive(ws, "session.updated")["model"], "local")
        for number in (1, 2):
            message = packet(signal(1100) + quiet(480))
            ws.send([message[:2000], message[2000:]])
            self.assertEqual(self.receive(ws, "input_audio_buffer.speech_started")["item_id"], number)
            self.assertEqual(self.httpd.router.running, 0)
            self.assertEqual(self.audio.transcribe_pcm.call_count, number - 1)
            ws.send(packet(quiet(20)))
            self.receive(ws, "input_audio_buffer.speech_stopped")
            self.assertEqual(self.receive(ws, "transcription.delta")["delta"], "is it ready")
            done = self.receive(ws, "transcription.done")
            self.assertEqual((done["item_id"], done["active_ms"], done["reason"]), (number, 1100, "silence"))
            self.assertEqual(done["text"], "is it ready")
        send(ws, "input_audio_buffer.commit", final=True)
        self.assertEqual(self.receive(ws, "session.done")["duration_ms"], 3200)
        self.assertEqual(self.audio.transcribe_pcm.call_count, 2)
        self.assertFalse(self.svc.engine.requests)

    def test_disconnect_discards_uncommitted_audio(self):
        with self.open() as ws:
            ws.send(packet(signal(200)))
            self.receive(ws, "input_audio_buffer.speech_started")
        self.audio.transcribe_pcm.assert_not_called()

    def test_clear_then_manual_commit_and_empty_commit(self):
        ws = self.open(query="?model=local")
        send(ws, "session.update", turn_detection=None)
        self.receive(ws, "session.updated")
        send(ws, "input_audio_buffer.commit")
        ws.send(packet(signal(10)))
        self.receive(ws, "input_audio_buffer.speech_started")
        send(ws, "input_audio_buffer.clear")
        self.receive(ws, "input_audio_buffer.cleared")
        data = quiet(800) + signal(55) + quiet(600)
        ws.send(packet(data))
        self.assertEqual(self.receive(ws, "input_audio_buffer.speech_started")["audio_start_ms"], 10)
        send(ws, "input_audio_buffer.commit", final=True)
        self.receive(ws, "input_audio_buffer.speech_stopped")
        self.receive(ws, "transcription.delta")
        self.assertEqual(self.receive(ws, "transcription.done")["reason"], "commit")
        self.assertEqual(self.receive(ws, "session.done")["duration_ms"], 1465)
        self.audio.transcribe_pcm.assert_called_once_with(data)
        self.assertFalse(self.svc.engine.requests)

    def test_empty_transcript_skips_delta(self):
        ws = self.open()
        self.audio.transcribe_pcm.return_value = ""
        ws.send(packet(quiet(600) + signal(120) + quiet(500)))
        send(ws, "input_audio_buffer.commit", final=True)
        self.receive(ws, "input_audio_buffer.speech_started")
        self.receive(ws, "input_audio_buffer.speech_stopped")
        self.assertEqual(self.receive(ws, "transcription.done")["text"], "")
        self.receive(ws, "session.done")
        self.assertFalse(self.svc.engine.requests)

    def test_malformed_and_unsupported_requests_fail_before_asr(self):
        for event in ["[]", b"binary", packet(b"x"), packet(quiet(2001)),
                      '{"type":"input_audio_buffer.append","audio":"-!"}',
                      '{"type":"input_audio_buffer.commit","final":1}',
                      '{"type":"session.update","turn_detection":{"threshold":true}}',
                      '{"type":"session.update","turn_detection":{"silence_duration_ms":null}}',
                      '{"type":"session.update","language":"fr--CA"}',
                      '{"type":"session.update","extra":true}',
                      '{"type":"session.update","model":"missing"}']:
            with self.subTest(event=event[:60]), self.open() as ws:
                ws.send(event)
                self.assertEqual(self.receive(ws, "error")["code"], 400)
        self.audio.transcribe_pcm.assert_not_called()

    def test_configuration_is_bound_before_capture(self):
        with self.open() as ws:
            ws.send(packet(signal(100)))
            self.receive(ws, "input_audio_buffer.speech_started")
            send(ws, "session.update", turn_detection=None)
            self.assertEqual(self.receive(ws, "error")["code"], 400)
        with mock.patch("serve.realtime.UPLOAD_SECONDS", 1), self.open() as ws:
            ws.send(packet(quiet(740)))
            send(ws, "input_audio_buffer.clear")
            self.receive(ws, "input_audio_buffer.cleared")
            ws.send(packet(signal(400)))
            self.assertEqual(self.receive(ws, "error")["code"], 400)
        self.audio.transcribe_pcm.assert_not_called()

    def test_access_checked_before_upgrade(self):
        web = http.client.HTTPConnection("127.0.0.1", self.httpd.web.server_port, timeout=3)
        self.addCleanup(web.close)
        web.request("GET", "/v1/realtime", headers={"Upgrade": "websocket", "Connection": "Upgrade"})
        self.assertEqual(web.getresponse().status, 404)
        for query in ("?unknown=test", "?model=local&model=local"):
            with self.assertRaises(InvalidStatus) as err:
                self.open(query)
            self.assertEqual(err.exception.response.status_code, 400)
        for kwargs in [{"origin": "http://foreign.example"}, {"additional_headers": {"Sec-Fetch-Site": "cross-site"}}]:
            with self.assertRaises(InvalidStatus) as err:
                self.open(**kwargs)
            self.assertEqual(err.exception.response.status_code, 403)
        with mock.patch.object(self.httpd.router.shared, "api_key", "test"):
            with self.assertRaises(InvalidStatus) as err:
                self.open(query="?key=test")
            self.assertEqual(err.exception.response.status_code, 401)
            self.open(additional_headers={"Authorization": "Bearer test"}).close()
        with mock.patch.object(self.svc, "audio", None):
            with self.assertRaises(InvalidStatus) as err:
                self.open()
            self.assertEqual(err.exception.response.status_code, 501)

    def test_pause_blocks_pending_turn(self):
        with self.open() as ws:
            ws.send(packet(signal(200)))
            self.receive(ws, "input_audio_buffer.speech_started")
            with mock.patch.object(self.httpd.router, "paused", True):
                send(ws, "input_audio_buffer.commit", final=True)
                self.assertEqual(self.receive(ws, "error")["code"], 503)
        self.audio.transcribe_pcm.assert_not_called()

    def test_limit_and_busy_encoder(self):
        with self.open() as ws:
            ws.send("x" * 100000)
            with self.assertRaises(ConnectionClosed) as closed:
                ws.recv(timeout=3)
            self.assertEqual(closed.exception.rcvd.code, 1009)
        self.audio.transcribe_pcm.side_effect = AudioError(429, "busy")
        with self.open() as ws:
            ws.send(packet(signal(160) + quiet(500)))
            self.receive(ws, "input_audio_buffer.speech_started")
            self.receive(ws, "input_audio_buffer.speech_stopped")
            self.assertEqual(self.receive(ws, "error")["code"], 429)
        self.assertFalse(self.svc.engine.requests)
