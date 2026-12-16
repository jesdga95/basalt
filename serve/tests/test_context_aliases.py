"""Context views of one resident model share slots and enforce independent request limits."""
from __future__ import annotations

import concurrent.futures
import json
from unittest import mock

from serve.config import build_parser, model_settings
from serve.server import ModelError, check_models
from serve import server
from serve.util.logbuf import LogBuffer
from serve.tests.test_router import Base, ROUTES


class ContextAliases(Base):
    NAMES = ("Long",)

    def make_router(self):
        self.svcs["Long"].context_aliases = {"Short": 512, "Medium": 1024}
        return super().make_router()

    def test_listing_retrieval_and_responses_preserve_each_model_name(self):
        rows = self.get('/v1/models')[1]['data']
        self.assertEqual([(r['id'], r['context_length']) for r in rows],
                         [('Long', 4096), ('Short', 512), ('Medium', 1024)])
        for path, body in ROUTES.items():
            for name in ('Short', 'Long', 'Medium', 'Short'):
                with self.subTest(path=path, model=name):
                    status, reply = self.post(path, {**body, 'model': name})
                    self.assertEqual(status, 200, reply)
                    self.assertEqual(json.loads(reply)['model'], name)
        self.assertEqual(self.order(), [('start', 'Long')])
        self.assertEqual(self.get('/v1/models/Short')[1]['context_length'], 512)
        props = self.get('/props?model=Short')[1]
        self.assertEqual(props['default_generation_settings']['n_ctx'], 512)
        self.assertEqual(props['model_alias'], 'Short')

    def test_overflow_is_refused_before_stream_headers(self):
        for stream in (False, True):
            for path, fields in ROUTES.items():
                large = {'input': 'x' * 600} if path == '/v1/responses' else {
                    'messages': [{'role': 'user', 'content': 'x' * 600}]}
                with self.subTest(path=path, stream=stream):
                    status, reply = self.post(path, {**fields, **large, 'model': 'Short', 'stream': stream})
                    self.assertEqual(status, 400, reply)
                    self.assertIn('512', reply)
                    status, reply = self.post(path, {**fields, **large, 'model': 'Long'})
                    self.assertEqual(status, 200, reply)
        self.assertEqual(self.order(), [('start', 'Long')])

    def test_raw_stream_rejects_overflow_before_sending_tokens(self):
        for path in ('/v1/completions', '/api/extra/generate/stream'):
            with self.subTest(path=path):
                status, reply = self.post(path, {'model': 'Short', 'prompt': 'x' * 600, 'stream': True})
                self.assertEqual(status, 400, reply[:100])
                self.assertIn('512', reply)
        status, reply = self.post('/v1/completions', {'model': 'Medium', 'prompt': 'x' * 600, 'stream': True})
        self.assertEqual(status, 200)
        self.assertIn('"model": "Medium"', reply)

    def test_mixed_concurrent_requests_share_the_engine_and_keep_names(self):
        engine = self.engines['Long']
        engine.batch = 8
        names = ['Short', 'Long', 'Medium', 'Long'] * 2
        with concurrent.futures.ThreadPoolExecutor(8) as pool:
            replies = list(pool.map(self.chat, names))
        for name, (status, reply) in zip(names, replies):
            self.assertEqual(status, 200, reply)
            self.assertEqual(json.loads(reply)['model'], name)
        self.assertEqual(self.order(), [('start', 'Long')])

    def test_an_alias_collision_with_another_model_is_refused(self):
        svc = mock.Mock(model='Short', context_aliases={}, engine=mock.Mock(spawn=('unused', [])))
        with self.assertRaisesRegex(ModelError, 'Short.*two models'):
            check_models([self.svcs['Long'], svc])

    def test_unloading_an_alias_unloads_its_shared_engine(self):
        self.chat('Short')
        self.wait_until(lambda: not self.router.running)
        self.assertEqual(self.post('/v1/unload', {'model': 'Medium'})[0], 200)
        self.assertEqual(self.order(), [('start', 'Long'), ('end', 'Long')])
        self.chat('Long')
        self.assertEqual(self.order()[-1], ('start', 'Long'))

    def test_context_alias_setting_is_checked_and_does_not_reach_the_engine(self):
        parser = build_parser()
        settings = model_settings(parser, ['--model', 'test.basalt', '--context-alias', 'Short=512'])
        args, _, file_words, cli_words = settings[0]
        self.assertEqual(args.context_alias, [('Short', 512)])
        self.assertNotIn('--context-alias', file_words + cli_words)
        for value in ['Short', '=512', 'Short=0', 'Short=-1', 'Short=nope', 'Short=1.5']:
            with self.subTest(value=value), self.assertRaises(SystemExit):
                parser.parse_known_args(['--context-alias', value])

    def test_unknown_context_points_to_max_context(self):
        words = ['--mock-engine', '--alias', 'Long', '--context-alias', 'Short=512']
        args = model_settings(build_parser(), words)[0][0]
        with mock.patch.object(server, 'MockEngine', return_value=mock.Mock(max_context=0, configured_ctx=0)):
            with self.assertRaisesRegex(ModelError, '--max-context'):
                server.build_model(args, {'model_name': 'Long'}, LogBuffer(), False, None)

    def test_start_rejects_duplicate_primary_and_oversized_context_names(self):
        for aliases in [['Long=512'], ['Short=512', 'Short=1024'], ['Short=65536']]:
            words = ['--mock-engine', '--alias', 'Long']
            for alias in aliases:
                words.extend(['--context-alias', alias])
            args = server.model_settings(server.build_parser(), words)[0][0]
            with self.subTest(aliases=aliases), self.assertRaises(ModelError):
                server.build_model(args, {'model_name': 'Long'}, LogBuffer(), False, None)
