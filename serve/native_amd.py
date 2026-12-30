"""Loopback Qwen4 serving with the native Vulkan or HIP parity worker."""
from __future__ import annotations

import argparse
import os
import queue
import subprocess
import threading
import time
from pathlib import Path

from serve.config import SAMPLING_KEYS
from serve.engine import lifeline
from serve.engine.errors import EngineDied, EngineError, EngineSilent, KvRoomRefused
from serve.engine.process_lines import pump_lines
from serve.engine.vision import EngineVision
from serve.native_model import CONTEXT, MODEL, VOCAB, native_metadata
from serve.prompt import PromptText
from serve.service import Service


def image_path(path):
    value = os.fspath(path)
    if not isinstance(value, str) or any(c in value for c in "\r\n\t\0"):
        raise ValueError("invalid native image path")
    return value


class NativeVision(EngineVision):
    def read(self, sources, allowed=None):
        if len(sources) != 1:
            raise ValueError("native AMD serving supports one image per prompt")
        return super().read(sources, allowed)


class NativeEngine:
    """One worker owns one recurrent state. Only the active request may reset it."""

    max_context = CONTEXT
    vocab = VOCAB

    def __init__(self, command, *, context=CONTEXT, projector=None):
        self.max_context = context
        self.projector = projector
        self.lock = threading.Lock()
        self.cancelled = 0
        self.last = None
        self.lines = queue.Queue()
        self.proc = lifeline.popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   text=True, encoding="utf-8", errors="replace", bufsize=1)
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()
        try:
            deadline = time.monotonic() + 180
            while True:
                line = self._receive(max(0, deadline - time.monotonic()))
                if line == "READY":
                    break
                print(f"[native] {line}", flush=True)
        except BaseException:
            self.close()
            raise

    def _read(self):
        try:
            pump_lines(self.proc.stdout, lambda line: self.lines.put(line.rstrip()))
        finally:
            self.lines.put(None)

    def _receive(self, timeout, *, poll=False):
        try:
            line = self.lines.get(timeout=timeout)
        except queue.Empty:
            if poll:
                return None
            self.close()
            raise EngineSilent("native worker timed out") from None
        if line is None:
            raise EngineDied("native worker closed its output")
        return line

    def _send(self, command):
        try:
            self.proc.stdin.write(command + "\n")
            self.proc.stdin.flush()
        except (OSError, ValueError) as error:
            raise EngineDied("native worker pipe closed") from error

    def alive(self):
        return self.proc.poll() is None

    def close(self):
        if self.alive():
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.reader.join()
        self.proc.stdin.close()
        self.proc.stdout.close()

    def _reset(self):
        self._send("R")
        # A prediction may already have been written when the reset arrived.
        line = self._receive(30)
        if line.startswith(("T ", "E ")):
            line = self._receive(30)
        if line != "OK":
            self.close()
            raise EngineDied("native worker failed to reset")

    def restart(self, tries=None):
        raise EngineDied("native worker exited, restart the native server")

    def encode_images(self, jobs, timeout=None):
        if self.projector is None or len(jobs) != 1:
            raise ValueError("native AMD serving requires a projector and one image")
        src, dst = jobs[0]
        with self.lock:
            self._send("\t".join(("I", image_path(self.projector), image_path(src), image_path(dst))))
            line = self._receive(300 if timeout is None else timeout)
        if line.startswith("E "):
            raise ValueError(line[2:])
        fields = line.split()
        if len(fields) != 6 or fields[0] != "OK" or not all(x.isdecimal() for x in fields[1:4]):
            raise EngineDied("invalid native image encoder response")
        return [line]

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None, stamps=None,
                 pin_session=False):
        if pin_session:
            raise ValueError("native Qwen4 supports one unpinned session")
        if embeddings is not None and self.projector is None:
            raise ValueError("native image input requires a projector")
        if isinstance(ids, PromptText):
            ids, max_new = ids.resolve(max_new, self.max_context)
        if not ids or any(type(t) is not int or not 0 <= t < self.vocab for t in ids):
            raise ValueError("invalid Qwen4 token sequence")
        if len(ids) + max_new > self.max_context:
            raise KvRoomRefused(f"native Qwen4 context exceeds {self.max_context} tokens")
        neutral = {"temperature": 0, "top_p": 1, "top_k": 0, "min_p": 0, "frequency_penalty": 0,
                   "presence_penalty": 0, "repetition_penalty": 1}
        for key, value in (sampling or {}).items():
            if key not in SAMPLING_KEYS and key not in ("_logprobs", "_grammar", "_logit_bias", "script_filter"):
                continue
            if key in ("_grammar", "_logit_bias") and not value or key == "script_filter" and value == "off":
                continue
            if value is not None and key != "seed" and neutral.get(key) != value:
                raise ValueError(f"native Qwen4 only supports greedy decoding (unsupported {key})")
        if max_new <= 0 or cancel.is_set():
            return
        with self.lock:
            if cancel.is_set():
                return
            if stamps is not None:
                stamps.setdefault("admitted", time.time())
            start = time.monotonic()
            first = None
            count = reused = 0
            pending = False
            tokens = " " + " ".join(map(str, ids))
            command = "P" + tokens if embeddings is None else f"B\t{image_path(embeddings)}\t{tokens}"
            try:
                while count < max_new and not cancel.is_set():
                    self._send(command)
                    pending = True
                    deadline = time.monotonic() + (1800 if not count else 60)
                    heartbeat = time.monotonic() + 5
                    while (line := self._receive(0.05, poll=True)) is None:
                        if cancel.is_set():
                            return
                        if time.monotonic() > deadline:
                            self.close()
                            raise EngineSilent("native prediction timed out")
                        if time.monotonic() >= heartbeat:
                            yield None
                            heartbeat = time.monotonic() + 5
                    pending = False
                    if cancel.is_set():
                        return
                    if line.startswith("E "):
                        raise EngineError(line[2:])
                    parts = line.split()
                    if (len(parts) != 3 or parts[0] != "T" or not all(x.isdecimal() for x in parts[1:])
                            or int(parts[1]) >= self.vocab or int(parts[2]) > len(ids)):
                        self.close()
                        raise EngineDied("invalid native worker response")
                    token = int(parts[1])
                    if first is None:
                        first, reused = time.monotonic(), int(parts[2])
                    count += 1
                    command = f"N {token}"
                    yield token
            finally:
                # The first prediction comes from prefill. No separate decode clock
                # covers every emitted token, so leave the server to use wall time.
                self.last = dict(generated=count, prompt_tokens=len(ids), reused=reused,
                                 prompt_ms=(first - start) * 1000 if first else None,
                                 prompt_read=len(ids) - reused if first else 0,
                                 finish="cancel" if cancel.is_set() else "length" if count == max_new else "stop")
                if (pending or cancel.is_set()) and self.alive():
                    self._reset()
                    self.cancelled += 1


def load_native(executable, shard, shader_dir=None, *, draft=False, context=CONTEXT, projector=None):
    from serve.native_tokenizer import tokenizer_from_metadata
    if type(context) is not int or not CONTEXT <= context <= 8192 or context % 256:
        raise ValueError("native context must be a multiple of 256 from 2048 through 8192")
    if projector is not None:
        projector = Path(projector).resolve(strict=True)
        image_path(projector)
        if not projector.is_file():
            raise ValueError("native projector must be a GGUF file")
    tokenizer = tokenizer_from_metadata(native_metadata(shard))
    command = [str(executable), "--qwen4-worker"]
    if shader_dir is not None:
        command.append(str(shader_dir))
    command.append(str(shard))
    if context != CONTEXT:
        command.append(str(context))
    if draft:
        command.append("--draft")
    return tokenizer, NativeEngine(command, context=context, projector=projector)


def native_service(executable, shard, shader_dir=None, *, draft=False, context=CONTEXT, projector=None):
    tok, engine = load_native(executable, shard, shader_dir, draft=draft, context=context, projector=projector)
    vision = None
    try:
        if projector is not None:
            vision = NativeVision({"engine_bin": str(executable)})
            vision.attach(engine)
        dialect = tok.dialect
        return Service(engine, tok, dialect.template(None), model_name=MODEL,
                       dialect=dialect, vision=vision, grammar=False, grammar_engine=False,
                       sampling_defaults={"temperature": 0})
    except BaseException:
        engine.close()
        if vision is not None:
            vision.close()
        raise


def main():
    from serve.handler import serve
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable")
    parser.add_argument("shard")
    parser.add_argument("--shader-dir", help="Vulkan SPIR-V directory")
    parser.add_argument("--draft", action="store_true", help="enable one-token speculative decoding")
    parser.add_argument("--context", type=int, default=CONTEXT, help="native FP32 KV capacity")
    parser.add_argument("--projector", help="Qwen4 F16 GGUF image projector")
    parser.add_argument("--port", type=int, default=18086)
    args = parser.parse_args()
    try:
        service = native_service(args.executable, args.shard, args.shader_dir, draft=args.draft,
                                 context=args.context, projector=args.projector)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    try:
        server = serve(service, port=args.port)
        try:
            print(f"Native Qwen4 listening on http://127.0.0.1:{server.server_port}", flush=True)
            while service.engine.alive():
                time.sleep(1)
            raise EngineDied("native worker exited")
        except KeyboardInterrupt:
            pass
        finally:
            server.shutdown()
            server.server_close()
    finally:
        service.engine.close()
        if service.vision is not None:
            service.vision.close()


if __name__ == "__main__":
    main()
