"""Real pipe/process protocol regression for a native ERR that leaves its process alive."""
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
import json
import urllib.error
import urllib.request
from serve.frontend import ChatTemplate
from serve.engine.errors import EngineDied, EngineError
from serve.engine.process import ProcessEngine
from serve.handler import serve
from serve.service import Service
from serve.util.text import ByteTokenizer

FAKE=r'''
import sys
from pathlib import Path
state=Path(sys.argv[sys.argv.index('--state')+1])
mode=sys.argv[sys.argv.index('--mode')+1]
if mode=='slots':print('INFO batch_slots=2 continuous=1',flush=True)
handle=0
print('READY 4096 stop',flush=True)
for line in sys.stdin:
 if line.startswith('QUIT'):break
 if line.startswith('PMATCH '):print('PMATCH '+line.split()[1]+' 0:0 0:0',flush=True)
 if line.startswith('PROMPTI '):
  handle+=1
  print(f'PROMPT {handle} 1',flush=True)
 if line.startswith('BGEN ') and mode=='slots':
  slot=line.split()[1]
  if state.exists():
   print(f'T 90\nDONE 1 1 0 1 stop\nBADM {slot} 0',flush=True)
   continue
  if handle==1:  # Leave a slot active while the next request reads its prompt.
   print(f'T 90\nDONE 1 1 0 1 length\nBADM {slot} 1\nBT {slot} 91',flush=True)
   continue
 if line.startswith(('GEN','BGEN')):
  if not state.exists():
   state.write_text('first request was attempted')
   if mode=='invalid':print('ERR prompt exceeds context',flush=True)
   elif mode=='refused':print('ERR request could not be backed',flush=True)
   elif mode in ('exiting','slots'):
    print('ERR engine_exit: prompt read failed',flush=True)
    # Model the time between reporting the error and releasing the process.
    for pending in sys.stdin:
     if pending.startswith('QUIT'):break
     print('ERR request reached the dying engine',flush=True)
    break
   else:
    kind='verify batch' if mode=='batch' else 'verify'
    print(f'ERR {kind}: timed out at layer 18; its GPU waits were released and the GPU finished (#267)',flush=True)
    print('DONE 0 1 0 1 error',flush=True)
   continue
  print('T 90\nDONE 1 1 0 1 stop',flush=True)
'''

class FatalRecovery(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);py=self.root/'native.py'
        if os.name=='nt':   # no shebangs on Windows: a .cmd runs the same fake engine
            py.write_text(FAKE);self.script=self.root/'native.cmd'
            self.script.write_text(f'@"{sys.executable}" "{py}" %*\r\n')
        else:
            self.script=py;py.write_text('#!'+sys.executable+'\n'+FAKE);py.chmod(0o700)
    def engine(self,mode='fatal'):
        e=ProcessEngine(str(self.script),['--state',str(self.root/'state'),'--mode',mode])
        self.addCleanup(e.close);return e
    def service(self,e):
        return Service(e,ByteTokenizer(),ChatTemplate.from_file(Path(__file__).resolve().parents[1] / "chat_template.jinja"))
    def wait_dead(self,e):
        end=time.monotonic()+2
        while e.alive() and time.monotonic()<end:time.sleep(.01)
        self.assertFalse(e.alive(),'unrecoverable native ERR must invalidate health before a new request')
    def run_request(self,svc):
        return list(svc.run([1],False,[],8,{},threading.Event()))
    def test_fatal_error_is_not_a_success_and_next_request_reloads(self):
        e=self.engine();svc=self.service(e)
        with self.assertRaises(EngineDied):self.run_request(svc)
        self.wait_dead(e)
        self.assertIs(svc.engine,e,'the failed request must not be retried automatically')
        self.assertEqual(svc.history[-1]['finish'],'error')
        result=self.run_request(svc);self.addCleanup(svc.engine.close)
        self.assertTrue(svc.engine.alive())
        self.assertTrue(svc.loaded());self.assertEqual(result[-1][1]['completion_tokens'],1)
    def test_http_health_and_next_request_recovery(self):
        self.check_http_recovery('fatal')

    def test_http_prompt_error_and_immediate_retry(self):
        self.check_http_recovery('exiting')

    def test_nonstream_prompt_error_reports_restart(self):
        self.check_http_recovery('exiting',stream=False)

    def check_http_recovery(self,mode,stream=True):
        old=self.engine(mode);svc=self.service(old);http=serve(svc,port=0)
        base=f'http://127.0.0.1:{http.server_address[1]}'
        body={"model":"basalt","messages":[{'role':'user','content':'hi'}],'max_tokens':8,
              'chat_template_kwargs':{'enable_thinking':False},'stream':stream}
        try:
            def post():
                req=urllib.request.Request(base+'/v1/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
                with urllib.request.urlopen(req,timeout=5) as r:return r.read().decode()
            if not stream:
                with self.assertRaises(urllib.error.HTTPError) as failure:
                    post()
                with failure.exception as response:
                    self.assertEqual(response.code,503)
                    message=json.load(response)['error']['message']
                self.assertIn('prompt read failed',message)
                self.assertIn('the next request restarts it',message)
            else:
                text=post()
                self.assertIn('"error"',text);self.assertTrue(text.rstrip().endswith('data: [DONE]'))
                if mode=='exiting':
                    events=[json.loads(s[6:]) for s in text.splitlines() if s.startswith('data: {')]
                    self.assertEqual(len([item for item in events if 'error' in item]),1)
                    self.assertIn('prompt read failed',text)
                    self.assertFalse(any(c.get('finish_reason') or c.get('delta',{}).get('content')
                                         for item in events for c in item.get('choices',[])))
            with urllib.request.urlopen(base+'/health',timeout=5) as r:self.assertFalse(json.load(r)['loaded'])
            body['stream']=False
            self.assertEqual(json.loads(post())['usage']['completion_tokens'],1)
            with urllib.request.urlopen(base+'/health',timeout=5) as r:self.assertTrue(json.load(r)['loaded'])
        finally:
            http.shutdown();http.server_close();svc.engine.close()
    def test_batch_timeout_signature_also_invalidates_engine(self):
        e=self.engine('batch')
        with self.assertRaises(EngineDied):list(e.generate([1],8,{},threading.Event()))
        self.wait_dead(e)

    def test_prompt_error_retires_the_child_before_the_caller_can_retry(self):
        e=self.engine('exiting');svc=self.service(e)
        child=e.proc
        with self.assertRaisesRegex(EngineDied,'prompt read failed'):
            self.run_request(svc)
        self.assertFalse(svc.loaded())
        self.assertIs(e.proc,child)
        result=self.run_request(svc)
        self.assertIsNot(svc.engine.proc,child)
        self.assertEqual(result[-1][1]['completion_tokens'],1)

    def test_prompt_error_retires_an_active_batch_slot(self):
        e=self.engine('slots');child=e.proc
        def stream(token):
            return e.generate_batched([token],8,{},threading.Event())
        active=stream(1)
        self.addCleanup(active.close)
        self.assertEqual(next(active),90)    # admission
        self.assertEqual(next(active),91)    # first batch window
        with self.assertRaisesRegex(EngineDied,'prompt read failed'):
            list(stream(2))
        with self.assertRaisesRegex(EngineDied,'prompt read failed'):
            next(active)
        self.assertFalse(e.alive())
        e.restart()
        self.assertIsNot(e.proc,child)
        self.assertEqual(list(stream(2)),[90])

    def test_recoverable_engine_error_keeps_the_child(self):
        e=self.engine('refused');child=e.proc
        with self.assertRaisesRegex(EngineError,'request could not be backed'):
            list(e.generate([1],8,{},threading.Event()))
        self.assertTrue(e.alive())
        self.assertEqual(list(e.generate([1],8,{},threading.Event())),[90])
        self.assertIs(e.proc,child)

    def feed(self,e,lines,slots,terminate=True):
        import queue
        class P:
            stdout=iter(lines)
            terminated=False
            def terminate(self):self.terminated=True
        old=e.proc;e.proc=P();e.lines=queue.Queue();e.slot_q=[queue.Queue() for _ in range(slots)];e.ended=False
        e._pump()
        self.assertTrue(e.ended);self.assertIs(e.proc.terminated,terminate)
        self.assertIsNone(e.lines.get_nowait());self.assertTrue(e.lines.empty())   # EOF, never the trailing DONE
        e.proc=old
    def test_fatal_lines_are_checked_before_batch_routing(self):
        e=self.engine('fatal')
        self.feed(e,['ERR verify batch: timed out at layer 3\n','BDONE 0 1 0 1 error\n'],2)
        self.assertTrue(all(q.get_nowait() is None and q.empty() for q in e.slot_q))   # only the EOF reached a slot, not the BDONE
    def test_prompt_error_wakes_every_slot_and_preserves_the_cause(self):
        e=self.engine()
        self.feed(e,['ERR engine_exit: prompt read failed\r\n','BDONE 0 1 0 1 error\n'],2,terminate=False)
        self.assertEqual(e.death_note(),'prompt read failed')
        self.assertTrue(all(q.get_nowait() is None and q.empty() for q in e.slot_q))
    def test_an_earlier_window_never_finished_is_fatal(self):
        e=self.engine('fatal')
        self.feed(e,['ERR verify: an earlier window never finished on the GPU (#267); restart the engine\n','DONE 0 1 0 1 error\n'],0)
        self.feed(e,['ERR verify batch: an earlier window never finished on the GPU (#267)\n'],2)
    def test_generate_batched_refuses_a_dead_engine(self):
        e=self.engine('fatal');e.close()
        with self.assertRaises(EngineDied):list(e.generate_batched([1],8,{},threading.Event()))

    def test_validation_error_does_not_kill_engine(self):
        e=self.engine('invalid')
        with self.assertRaises(ValueError):list(e.generate([1],8,{},threading.Event()))
        self.assertTrue(e.alive())
        self.assertEqual(list(e.generate([1],8,{},threading.Event())),[90])
    def test_closed_serial_engine_rejects_without_accessing_closed_pipe(self):
        e=self.engine();e.close()
        with self.assertRaises(EngineDied):list(e.generate([1],8,{},threading.Event()))
if __name__=='__main__':unittest.main()
