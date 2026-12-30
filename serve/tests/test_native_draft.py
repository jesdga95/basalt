"""Opt-in parity checks for the maintained one-token AMD draft path."""
import os
import unittest

from serve.native_amd import NativeEngine


@unittest.skipUnless(os.getenv("ANDESITE_NATIVE_EXE") and os.getenv("ANDESITE_NATIVE_SHARD"),
                     "requires native worker and split GGUF")
class NativeDraft(unittest.TestCase):
    def test_rollback_and_sparse_boundary(self):
        args = [os.environ["ANDESITE_NATIVE_EXE"], "--qwen4-worker"]
        if shaders := os.getenv("ANDESITE_NATIVE_SHADERS"):
            args.append(shaders)
        args.extend([os.environ["ANDESITE_NATIVE_SHARD"], "4096"])
        capitals = [760, 6511, 314, 9338, 369]

        def replay(draft):
            worker = NativeEngine([*args, "--draft"] if draft else args)
            transcript = []
            try:
                def request(line):
                    worker._send(line)
                    reply = worker._receive(180)
                    transcript.append(reply)
                    return reply

                def prefill(ids):
                    return request("P " + " ".join(map(str, ids)))

                def token(reply):
                    self.assertTrue(reply.startswith("T "), reply)
                    return int(reply.split()[1])

                for suffix in ([], [17], list(range(17, 30))):
                    self.assertEqual(request("R"), "OK")
                    first = token(prefill(capitals))
                    history = [*capitals, first]
                    reply = request(f"N {first}")
                    self.assertEqual(prefill(history), f"T {token(reply)} {len(history)}")
                    if suffix:
                        reply = prefill(history + suffix)
                        self.assertEqual(int(reply.split()[2]), len(history))
                    for _ in range(8):
                        reply = request(f"N {token(reply)}")

                self.assertEqual(request("R"), "OK")
                ids = (capitals * 410)[:2049]
                reply = prefill(ids)
                # Replace candidates on both sides of cell 2052. Follow the
                # replacement with greedy steps that read the restored index.
                for step in range(12):
                    greedy = token(reply)
                    chosen = (greedy + 1) % worker.vocab if step in (2, 3, 6) else greedy
                    ids.append(chosen)
                    reply = request(f"N {chosen}")
                self.assertEqual(prefill(ids), f"T {token(reply)} {len(ids)}")
                self.assertEqual(request("R"), "OK")
                token(prefill([760]))
                worker.proc.stdin.close()
                self.assertEqual(worker.proc.wait(timeout=30), 0)
                return transcript
            finally:
                worker.close()

        self.assertEqual(replay(False), replay(True))
