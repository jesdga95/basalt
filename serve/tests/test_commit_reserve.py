"""The commit-headroom admission refusal: a 503 for a non-streaming request, a terminated error event for a
streaming one, and a transient startup failure that does not become a permanent boot error.  The engine's line is the
one `basalt::protocol::commit_reserve_line` builds: one complete, newline-terminated line."""
import json
import os
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from serve.frontend import ChatTemplate  # noqa: E402
from serve.engine.errors import GpuBusy  # noqa: E402
from serve.engine.process import ProcessEngine  # noqa: E402
from serve.handler import serve  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

REFUSAL = ('ERR commit_reserve free_mib=0 reserve_mib=8192: the system commit headroom is below the '
           '--commit-reserve-mib admission reserve (0 MiB free, 8192 MiB reserved); close applications or lower the '
           'reserve')

FAKE = r'''#!/usr/bin/env python3
import sys
from pathlib import Path
state = Path(sys.argv[sys.argv.index('--state') + 1])
print('READY 4096 stop', flush=True)
n = int(state.read_text()) if state.exists() else 0
for line in sys.stdin:
    if line.startswith('QUIT'):
        break
    if line.startswith(('GEN', 'BGEN')):
        n += 1
        state.write_text(str(n))
        if n == 1:
            print(%r, flush=True)
        elif n == 2:
            print('T 90', flush=True)
            print(%r, flush=True)
        else:
            print('T 90', flush=True)
            print('DONE 1 1 0 1 stop', flush=True)
''' % (REFUSAL, REFUSAL)

STARTUP = r'''#!/usr/bin/env python3
import sys
from pathlib import Path
state = Path(sys.argv[sys.argv.index('--state') + 1])
n = int(state.read_text()) if state.exists() else 0
state.write_text(str(n + 1))
if n == 0:
    print('basalt: error: --commit-reserve-mib 8192: the system commit headroom is 0 MiB, below the reserve',
          file=sys.stderr, flush=True)
    sys.exit(75)
print('READY 4096 stop', flush=True)
for line in sys.stdin:
    if line.startswith('QUIT'):
        break
    if line.startswith(('GEN', 'BGEN')):
        print('T 90', flush=True)
        print('DONE 1 1 0 1 stop', flush=True)
'''

SETTINGS_REFUSED = r'''#!/usr/bin/env python3
import sys
print('basalt: error: --max-context 0: refused', file=sys.stderr, flush=True)
sys.exit(78)
'''


def launcher(root: Path, source: str, name: str) -> Path:
    """Run the fake engine through this interpreter, on Windows and POSIX alike."""
    py = root / f'{name}.py'
    py.write_text(source, encoding='utf-8')
    if os.name == 'nt':
        script = root / f'{name}.cmd'
        script.write_text(f'@"{sys.executable}" "{py}" %*\r\n', encoding='utf-8')
    else:
        py.chmod(0o700)
        script = root / f'{name}.sh'
        script.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{py}" "$@"\n', encoding='utf-8')
        script.chmod(0o700)
    return script


class CommitRefusalHttp(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.state = root / 'state'
        self.script = launcher(root, FAKE, 'native')
        self.engine = ProcessEngine(str(self.script), ['--state', str(self.state)])
        self.addCleanup(self.engine.close)
        self.svc = Service(self.engine, ByteTokenizer(),
                           ChatTemplate.from_file(Path(__file__).resolve().parents[1] / 'chat_template.jinja'))
        self.http = serve(self.svc, port=0)
        self.addCleanup(self.http.server_close)
        self.addCleanup(self.http.shutdown)
        self.base = f'http://127.0.0.1:{self.http.server_address[1]}'

    def post(self, path, body):
        request = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                         headers={'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return response.status, response.read().decode()
        except urllib.error.HTTPError as error:
            return error.code, error.read().decode()

    def chat(self, stream=False):
        return self.post('/v1/chat/completions', {
            'model': 'basalt', 'messages': [{'role': 'user', 'content': 'hi'}], 'max_tokens': 8,
            'chat_template_kwargs': {'enable_thinking': False}, 'stream': stream})

    def responses(self, stream=False):
        return self.post('/v1/responses', {'model': 'basalt', 'input': 'hi', 'max_output_tokens': 8,
                                           'stream': stream})

    def test_a_non_streaming_refusal_is_503_and_the_next_requests_run(self):
        status, body = self.chat()
        self.assertEqual(status, 503, body)
        self.assertIn('commit-reserve-mib', body)
        self.assertIn('8192', body)
        self.assertTrue(self.engine.alive(), 'an ordinary refusal must not end the engine')

        status, body = self.chat()               # a token, then the refusal: still 503
        self.assertEqual(status, 503, body)
        self.assertTrue(self.engine.alive())

        status, body = self.chat()               # resources are back: the same engine serves it
        self.assertEqual(status, 200, body)
        self.assertEqual(json.loads(body)['usage']['completion_tokens'], 1)
        with urllib.request.urlopen(self.base + '/health', timeout=10) as response:
            self.assertTrue(json.load(response)['loaded'])

    def test_a_streaming_refusal_is_an_error_event_and_the_stream_ends(self):
        status, body = self.chat(stream=True)    # the first window: no token, headers already sent
        self.assertEqual(status, 503, body)      # primed before the stream: it is still a 503
        self.assertIn('commit-reserve-mib', body)
        self.assertTrue(self.engine.alive())

        status, body = self.chat(stream=True)    # a token, then the refusal
        self.assertEqual(status, 200, body)
        self.assertIn('"error"', body)
        self.assertTrue(body.rstrip().endswith('data: [DONE]'), body)
        self.assertTrue(self.engine.alive())

        status, body = self.chat(stream=True)    # resources are back
        self.assertEqual(status, 200, body)
        self.assertIn('data: [DONE]', body)
        self.assertNotIn('"error"', body)

    def test_the_responses_api_reports_the_refusal_and_terminates_its_stream(self):
        status, body = self.responses()
        self.assertEqual(status, 503, body)
        self.assertIn('commit-reserve-mib', body)
        self.assertTrue(self.engine.alive())

        status, body = self.responses(stream=True)
        self.assertEqual(status, 200, body)
        self.assertIn('response.failed', body)
        self.assertIn('commit-reserve-mib', body)
        self.assertNotIn('response.completed', body)
        self.assertTrue(self.engine.alive())

        status, body = self.responses()
        self.assertEqual(status, 200, body)


class TransientStartupRefusal(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def service(self, source):
        script = launcher(self.root, source, 'startup')
        engine = ProcessEngine(str(script), ['--state', str(self.root / 'starts')],
                               log=str(self.root / 'engine.log'), lazy=True)
        self.addCleanup(engine.close)
        return Service(engine, ByteTokenizer(),
                       ChatTemplate.from_file(Path(__file__).resolve().parents[1] / 'chat_template.jinja'))

    def test_a_commit_shortage_at_startup_is_transient_and_a_later_start_succeeds(self):
        svc = self.service(STARTUP)
        svc.booting = True                       # what the initial background load sets
        with self.assertRaises(GpuBusy) as raised:
            svc.load()
        self.assertIn('commit-reserve-mib', str(raised.exception))
        self.assertIsNone(svc.boot_error, 'a temporary shortage must not become a permanent boot error')
        self.assertEqual((self.root / 'starts').read_text(), '1', 'the transient start must not be retried in a loop')
        svc.booting = False
        svc.load()                               # resources are back: a normal start succeeds
        self.assertTrue(svc.loaded())

    def test_a_settings_refusal_remains_a_permanent_boot_error(self):
        svc = self.service(SETTINGS_REFUSED)
        svc.booting = True
        with self.assertRaises(Exception):
            svc.load()
        self.assertIsNotNone(svc.boot_error)


if __name__ == '__main__':
    unittest.main()
