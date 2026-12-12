"""ProcessEngine: one resident `basalt --serve` child process, driven over stdin and stdout.

Protocol (one line each):
  * start: stdout `INFO k=v ...` lines, then `READY <ctx> [stop]` (stop: STOP is honoured mid-request). A session state that
    grows with its conversations says how far in its INFO facts: `kv_room=<target>:<bytes>:<tokens>`, the VRAM the state on
    <target> (`cuda<N>`) can still take beyond what the load's `basalt load: kv` lines backed there, and the tokens its
    sessions hold together then (the ceiling of the start's `kv` line).
  * solo: `GEN <max_new> [k=v ...] <ids>` (GENI with embeddings) -> `T <id>`, `PP <read> <total> ...`,
    `RESUME <n>`, then `DONE ...` (its last field: the run's decode windows); `STOP` ends it early. With `logprobs=K` each `T` line follows its
    `P <id> <lp> [<id>:<lp> ...]` line (the pick's log probability and the K likeliest tokens). `ERR ...` is a failure; a prompt that does not fit the
    context is `ERR <context_overflow|context_no_room> prompt=N [max_new=N] context=N [slot=N]: <message>`, one the KV
    pool cannot back with nothing running that could give room back `ERR context_kv_room prompt=N: <message>` (the
    message ends with the pool's reason); the server answers each as a request over the context (a 400).
  * any time after READY: `CONV parked=N bytes=N evictions=N refused=N [restored=N restored_ms=X] [disk_*]`, the
    conversation cache's figures after a park or a restore (never a reply line, like INFO).  With a disk tier the
    `disk_*` words carry its own figures since the start, kept apart from the RAM tier's: `disk_files`, `disk_bytes`,
    `disk_counted` (what the budget holds) and `disk_budget`, totals `disk_written`, `disk_written_bytes`,
    `disk_whole_bytes`, `disk_read_bytes`, `disk_restored`, `disk_evicted`, `disk_dropped`, the streamed-path subset
    `disk_streamed`, `disk_streamed_bytes` and `disk_kv_in_files`, and the gate refusals `disk_refused_budget`,
    `disk_refused_volume` and `disk_refused_queue`.
  * solo, text (INFO text_prompt=1): `GENT <max_new> [k=v ...] <nbytes> [plain=a:b,...] [cut=c,...]`, a newline, then
    nbytes of raw UTF-8: the engine tokenizes (control literals on; `plain` byte spans are text; pre-tokenizing starts
    afresh at each `cut` byte offset, an encoder's segment boundary) and answers like a GEN, with
    `PT <n> <max_new>` before the first PP line. `clip=1` cuts max_new to the room the context leaves after the prompt.
    The slot and batch forms are SGENT and BGENT; the server uses only GENT.
  * held prompts (--batch): `PROMPT <nbytes> [plain=a:b,...] [cut=c,...]` + text (the engine tokenizes) or `PROMPTI [img] <ids>` ->
    `PROMPT <handle> <n>` at once, even while a request runs (or `PROMPT ERR <why>`). `PMATCH <handle>` -> `PMATCH
    <handle> <match>:<held> ...`, one pair per slot: the tokens of the prompt the slot's idle conversation continues
    (its reply the client sent back, cut into other pieces, still counts; another conversation sharing a head does not)
    and the tokens it holds.
    `BGEN`/`SGEN` then name the prompt where the ids go: `#<handle>[+<id>,...]` (the ids a request that ran in several
    engine runs adds after it); `PFREE <handle>` drops it.
  * batch slots: `BGEN <slot> ...` -> `BADM <slot> <continues>`, `BT <slot> <id>`, `BDONE <slot> <n> <finish> <ms> [<drafts accepted> <drafts offered> [<windows> [<expert hits> <expert lookups> <offloaded>]]]`
    (finish `room`: the KV pool had no room for the slot to go on); `BWAIT <slot>` instead of BADM: the KV pool has no
    room for the request now, it waits for a slot's BDONE and asks again; with
    `logprobs=K`, one `BP <slot> <id> <lp> [...]` line per kept pick ahead of its `BT` line;
    `BSTOP <slot>`; `BYIELD <slot>` makes a long prompt read give way (answered by `YIELDED <slot> <n>`);
    `more=1` on a BGEN: another request waits to be admitted, so the engine waits briefly for its lines before its next round.
  * solo in a slot (INFO solo_any_slot=1): `SGEN <slot> <max_new> [k=v ...] <ids>` (SGENI with embeddings) is a GEN on
    that slot's own state, answered like a GEN.
  * `VRAM [mib]` -> `VRAM k=v ...`; `QUIT` ends the engine.
  * `TRACE` -> `TRACE path=<file>` with a flight recorder dump (`--trace-ring`), or `TRACE ERR <why>` (a dump
    is being written, the recorder is off, the dump did not finish).  At any time, also while a request decodes;
    one TRACE at a time, one that comes while a dump has not finished is dropped.  A long decode gap
    (`--trace-gap-ms MS`) dumps the recorder on its own too, at most once a minute.
  * `ENC <image> <out> [<image> <out> ...]` (--vision): one `ENC OK <n> <nx> <ny> <ms>` per image, or `ENC ERR`;
    `ENCM`, advertised by `INFO media_cache=1`, also returns a `media=<handle>` for the engine-owned rows.
    A GENI embeddings file may then contain `SVM1` and one handle per image, each on its own line.
    Missing handles return `ERR media cache miss` before consuming any prompt cells.
    `ENCV <video> <out> [k=v ...]`: one `ENC OK <groups> <nx> <ny> <ms> <time,...>`, or `ENC ERR`. At start a
    `VIDEO on|off ...` line says whether the encoder reads video.
  * Requests share one pipe, serialized by the service FIFO (batch: by the `ctl` lock).
"""
from __future__ import annotations

import os

import io
import json
import math
import os
import queue
import re
import signal
import subprocess
import threading
import time
from pathlib import Path

from serve.api.grammar import GPROMPT_KEY, REQUEST_KEY as GRAMMAR_KEY, engine_key as grammar_key, gprompt_key


_WAKE = object()


class WakeEvent(threading.Event):
    """A threading.Event that notifies registered callbacks when set so waiters wake without polling."""

    def __init__(self) -> None:
        super().__init__()
        self._cb_lock = threading.Lock()
        self._callbacks: list = []

    def add_callback(self, fn) -> None:
        with self._cb_lock:
            already = self.is_set()
            if not already:
                self._callbacks.append(fn)
        if already:
            fn()

    def remove_callback(self, fn) -> None:
        with self._cb_lock:
            try:
                self._callbacks.remove(fn)
            except ValueError:
                pass

    def set(self) -> None:
        with self._cb_lock:
            super().set()
            cbs = list(self._callbacks)
            self._callbacks.clear()
        for fn in cbs:
            try:
                fn()
            except Exception:
                pass


def _attach_wake(ev, q: queue.Queue):
    """If `ev` supports callbacks, push _WAKE to `q` when `ev` is set; returns a detach callable."""
    if ev is None or not hasattr(ev, "add_callback"):
        return lambda: None
    cb = lambda: q.put(_WAKE)
    ev.add_callback(cb)
    return lambda: ev.remove_callback(cb)
from serve.api.logit_bias import REQUEST_KEY as BIAS_KEY, engine_key as bias_key
from serve.api.logprobs import REQUEST_KEY as LOGPROBS_KEY, engine_key as logprobs_key, parse_line as logprob_line, \
    token as logprob_token
from serve.engine import lifeline, suspend
from serve.engine.console import LINES as CONSOLE_LINES, ConsoleLines
from serve.engine.flags import flag_value
from serve.engine.errors import EngineDied, EngineError, EngineSilent, EngineStartError, EngineStuck, WakeBlocked, split_err
from serve.engine.slots import AdmissionQueue
from serve.prompt import REPLY_KEY, PromptText, kv_room_error, room_error
from serve.util import vram
from serve.util.console import tagged
from serve.util.loglevel import STAMP_FORMAT, unstamp
from serve.engine.progress import narrate_start, server_line, start_errors, start_failure_hint, start_last_line


# A running request whose engine prints nothing for this long is out of step: the engine is ended and the request
# fails. ProcessEngine.silence_s overrides it (0: wait forever).
ENGINE_SILENCE_S = 300.0
# While a prompt is read the allowance grows: before the first PP line by the chunk's tokens at PP_FLOOR_TOK_S,
# afterwards a chunk may take PP_SLACK x the previous one's time.
PP_CHUNK_MAX = 32768
SLOT_MARGIN = 8       # tokens the engine keeps free in a slot's context beyond prompt and answer
# A prompt that shares at least this many tokens with an idle slot's conversation (up to a checkpoint, as a common
# system prompt) goes to that slot rather than an empty one, though it does not continue all the slot holds.
SHARED_HEAD_MIN = 1024
PP_FLOOR_TOK_S = 50.0
PP_SLACK = 3.0
# The read of the engine's READY line has a timeout: a blocking read that never returns would hold the request turn
# for good (the engine sits idle, so no watchdog fires). Generous: a cold model load is not a hang. A process that
# says nothing for this long is ended, and the next request starts it again.
ENGINE_READY_S = 900.0
QUIT_S = 20.0            # an engine's time to end after QUIT
QUIT_DISK_S = 300.0      # ... with a disk tier: it writes the conversations it holds first


def conversation_facts(line: str) -> dict:
    """The facts of a `CONV` line (`CONV parked=N bytes=N evictions=N refused=N[ restored=N restored_ms=X][ disk_*]`): the
    cache's figures after a park or, with restored and restored_ms, after a restore; the disk tier's own figures, when it
    is on, as the `disk_*` keys."""
    facts = {}
    for kv in line.split()[1:]:
        k, _, v = kv.partition("=")
        try:
            facts[k] = float(v) if k.endswith("_ms") else int(v)
        except ValueError:
            pass
    return facts


def engine_line(line: str) -> str:
    """Drop the `\r` a text-mode stream puts before a line's final `\n`; the line keeps its `\n`."""
    return line[:-2] + "\n" if line.endswith("\r\n") else line


def info_facts(line: str) -> dict:
    """The key=value facts of an `INFO` line, integers as ints."""
    facts = {}
    for kv in line.split()[1:]:
        k, _, v = kv.partition("=")
        facts[k] = int(v) if v.lstrip("-").isdigit() else v
    return facts


def info_kv_rooms(line: str) -> list:
    """(target, bytes, tokens) of each `kv_room=<target>:<bytes>:<tokens>` word of an `INFO` line."""
    rooms = []
    for word in line.split()[1:]:
        k, _, v = word.partition("=")
        f = v.split(":")
        if k == "kv_room" and len(f) == 3 and f[0] and f[1].isdigit() and f[2].isdigit():
            rooms.append((f[0], int(f[1]), int(f[2])))
    return rooms


AUTO_FLAGS = "auto flags: "
# the console's names: short ones, and `resident` is only the experts held in RAM, not the model
AUTO_NAMES = {"peer-exclusive": "peer-excl", "pool-workers": "pool", "resident": "ram-experts"}


def relay_auto_flags(line: str) -> bool:
    """Print the engine's auto-picked flags as a server line; False when the line is not that line."""
    if not line.startswith(AUTO_FLAGS):
        return False
    pairs = []
    for item in line.rstrip("\n")[len(AUTO_FLAGS):].split(", "):
        name, _, value = item.partition(" ")
        pairs.append(f"{AUTO_NAMES.get(name, name)}={value.replace(' ', '')}" if value else name)
    server_line(tagged("auto", " ".join(pairs)))
    return True


# First words of the stdout lines the server reads (or knowingly ignores); any other line is the engine talking to
# its log, such as a device-side trap message.
PROTOCOL_LINES = (AUTO_FLAGS, "INFO ", "CONV ", "READY", "T ", "P ", "PP ", "PL ", "PT ", "RESUME ", "REUSED ", "DONE", "ERR",
                  "PROMPT ", "PMATCH ", "BADM ", "BWAIT ", "BT ", "BP ", "BDONE ", "YIELDED ", "VRAM ", "TRACE ", "ENC ", "VIDEO ") + CONSOLE_LINES


def log_unparsed(line: str, log) -> None:
    """Write an engine stdout line the server does not parse to the engine log, as it came."""
    if line.startswith(PROTOCOL_LINES) or not line.strip() or not hasattr(log, "write"):
        return
    try:
        log.write(line if line.endswith("\n") else line + "\n")
        log.flush()
    except (OSError, ValueError):                       # the log is gone (the engine is being replaced)
        pass


def frame_pipes(proc, stderr_pipe: bool) -> None:
    """Frame a child's pipes on `\n` alone, both directions: the text-mode default for a pipe writes `\r\n` on
    Windows, and ends a line at a `\r` that belongs to the line rather than ending it.  Only Popen's own text
    wrappers carry that default; a stream the caller made is left as it is."""
    if isinstance(proc.stdin, io.TextIOWrapper):
        proc.stdin.reconfigure(newline="\n", write_through=True, line_buffering=True)
    if isinstance(proc.stdout, io.TextIOWrapper):
        proc.stdout.reconfigure(newline="\n")
    if stderr_pipe and isinstance(proc.stderr, io.TextIOWrapper):
        proc.stderr.reconfigure(newline="\n")


def pump_lines(stream, sink) -> None:
    """Pass each line of a child's pipe to `sink` until it closes."""
    try:
        for line in stream:
            sink(engine_line(line))
    except (OSError, ValueError):
        pass
    finally:
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass


def stamped_writer(log):
    """The sink that writes each engine stderr line to `log` after the local time it arrived, `MM-DD HH:MM:SS `."""
    def write(line: str) -> None:
        try:
            log.write(time.strftime(STAMP_FORMAT) + line)
            log.flush()
        except (OSError, ValueError):                   # the log is gone (the engine is being replaced)
            pass
    return write


REQUEST_LINES = False    # --request-lines: echo each request's DONE figures on stdout
PENALTY_LAST_N_DEFAULT = 64  # the penalty window of a request that sets a penalty but no penalty_last_n


def _number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
# Engine lines for an unrecoverable verifier: the process may stay alive and print DONE, but must take no more requests.
FATAL_PREFIXES = ("ERR verify: timed out at layer ", "ERR verify batch: timed out at layer ",
                  "ERR verify: an earlier window never finished", "ERR verify batch: an earlier window never finished")
# Engine ERR texts that are the request's fault (a 400); any other ERR of a request is an engine failure (a 500).
REQUEST_ERRS = ("prompt (", "bad request:", "sampling ", "logit_bias:", "grammar:", "ppl:",
                "a token id is outside the vocabulary", "this engine was started without --vision",
                "the prompt cannot end in an image")


def request_err(err: str, shown: str | None = None) -> ValueError:
    """The exception for a request's ERR text, raised with `shown` when given: ValueError when the request caused it,
    else EngineError. A prompt the KV pool cannot back is worded as the API words a prompt over the context, on every
    path (a slot's admission has no text prompt to explain it)."""
    code, _, message = split_err(err)
    if shown is None and code == "context_kv_room":
        shown = str(kv_room_error(message))
    return (ValueError if message.startswith(REQUEST_ERRS) else EngineError)(message if shown is None else shown)


class ProcessEngine:
    """The resident engine process. Per-request sampling goes as `k=v` keys between max_new and the ids;
    an absent or zero temperature is greedy and not forwarded."""
    silence_s = ENGINE_SILENCE_S         # kept across restart()
    silent_note = None                   # why the server ended a silent engine
    last_err = None                      # an ERR that was the last stdout line
    slot_drafts = {}                     # batch slot -> (accepted, offered, time) of its last BDONE, counts None when absent
    batch = 0                            # --batch: the engine's batch slots (0: one request at a time)
    side_slot = None                     # INFO side_slot: the side slot (--side-context) among the batch slots, if any
    slot_ctx: tuple = ()                 # INFO slot_contexts: each batch slot's context, when they differ
    side_queued = 0                      # side-routed requests waiting for the side slot
    takes_text = True                    # generate() accepts a PromptText (sent as GENT when the engine can tokenize)
    stderr_sink = None                   # callable(line): engine stderr when there is no log file
    quit_s = QUIT_S

    # `last`: figures of the last DONE line; per thread with batch slots, since requests run concurrently.
    @property
    def last(self):
        if self.batch:
            tl = self.__dict__.setdefault("_tl", threading.local())
            if not hasattr(tl, "last"):
                tl.last = {}
            return tl.last
        return self.__dict__.get("_last", {})

    @last.setter
    def last(self, value):
        self.__dict__["_last"] = value
        if self.batch:
            tl = self.__dict__.setdefault("_tl", threading.local())
            tl.last = value

    # The batch windows of the engine run in progress on this thread: (windows, tokens in them), counted from its
    # `BT` lines. Only the live figure of the status page; a finished request's windows are the engine's own (`windows`
    # on DONE and BDONE), which also cover its solo runs and every pass.
    def window_stats(self) -> tuple[int, int]:
        tl = self.__dict__.setdefault("_wtl", threading.local())
        return getattr(tl, "windows", 0), getattr(tl, "tokens", 0)

    def _count_window(self, tokens: int) -> None:
        tl = self.__dict__.setdefault("_wtl", threading.local())
        tl.windows, tl.tokens = getattr(tl, "windows", 0) + 1, getattr(tl, "tokens", 0) + tokens

    def _reset_windows(self) -> None:
        tl = self.__dict__.setdefault("_wtl", threading.local())
        tl.windows = tl.tokens = 0

    # `read_ms`: prompt-read time of the request in progress, summed over its engine runs (per thread with batch slots).
    @property
    def read_ms(self) -> float:
        if self.batch:
            return getattr(self.__dict__.setdefault("_tl", threading.local()), "read_ms", 0.0)
        return self.__dict__.get("_read_ms", 0.0)

    @read_ms.setter
    def read_ms(self, value: float):
        self.__dict__["_read_ms"] = value
        if self.batch:
            self.__dict__.setdefault("_tl", threading.local()).read_ms = value

    # The prompt read of the request in progress on this thread (`progress` is the last line of any request):
    # {"read", "total", "ms"} from its PP/PL lines and "cache" from its RESUME line.
    def prompt_progress(self) -> dict:
        return dict(getattr(self.__dict__.setdefault("_ptl", threading.local()), "state", None) or {})

    def _note_read(self, f: list[str]) -> None:
        """A `PP`/`PL <position> <total> <ms> <tok/s>` line: this thread's read, as well as `progress`."""
        self.progress = (int(f[1]), int(f[2]))
        tl = self.__dict__.setdefault("_ptl", threading.local())
        state = dict(getattr(tl, "state", None) or {})
        state.update(read=int(f[1]), total=int(f[2]))
        try:
            state["ms"] = float(f[3])
        except (IndexError, ValueError):
            pass
        tl.state = state

    def _note_resume(self, line: str) -> None:
        """A `RESUME <n>` line: the prompt tokens this request does not read again."""
        try:
            n = int(line.split()[1])
        except (IndexError, ValueError):
            return
        tl = self.__dict__.setdefault("_ptl", threading.local())
        tl.state = {**(getattr(tl, "state", None) or {}), "cache": n}

    def _reset_read(self) -> None:
        self.__dict__.setdefault("_ptl", threading.local()).state = None

    def __init__(self, engine_bin: str, args: list[str], cwd: str | None = None, log: str | None = None,
                 env: dict | None = None, lazy: bool = False):
        self.spawn = (engine_bin, list(args), cwd, log, env)   # to start it again
        self.model_path = flag_value(args, "--model") or ""
        self.quit_s = QUIT_DISK_S if (flag_value(args, "--conversation-cache-disk-mib") or "0") != "0" else QUIT_S
        self.log_path = log
        if "slot_cv" not in self.__dict__:               # restart() wakes waiters even when the start failed
            self.slot_cv = threading.Condition()
        with self.slot_cv:
            self.proc = None
        self.pump, self.err_pump, self.log = None, None, None
        if "sleep_lock" not in self.__dict__:            # sleep, wake and close never overlap, across restarts too
            self.sleep_lock = threading.RLock()
        self.ended, self.unloaded = True, True
        if "loading" not in self.__dict__:               # restart() holds these across its __init__ calls
            self.loading, self.load_status = False, {}
        self.asleep = False              # its GPU state suspended by the driver (sleep/wake)
        self.parked = None               # the VRAM that state held on each card ({gpu: MiB}) from NVML at the sleep; None: unknown
        self.restore_s = 0.0             # the driver's part of the last wake
        self.max_context = int(flag_value(args, "--max-context") or 0)   # the engine's own at READY
        self.configured_ctx = self.max_context          # configured --max-context, kept across start() before first READY
        self.can_stop = False            # READY <ctx> stop
        self.last = {}
        self.slot_drafts = {}
        self.info = {}                   # INFO key=value facts
        self.video = None                # the in-engine encoder's VIDEO line: "on ..." or "off <reason>"
        self.conversation = {}           # the cache's figures from the engine's CONV lines; this process's only
        self.conversation_totals = None  # cumulative restore counts/tokens/ms from CONV restore lines; this process's only
        self.prefill_tok_s_mean = None
        self.progress = None             # (read, total) prompt tokens, from PP lines
        self.silent_note = None
        self.last_err = None
        try:                            # a release's BUILD.json gives its version
            self.info["version"] = json.loads((Path(engine_bin).parent / "BUILD.json").read_text()).get("version")
        except (OSError, ValueError):
            self.info["version"] = None
        if lazy:
            return
        self.unloaded = False            # `ended` stays True until READY
        if log:
            Path(log).parent.mkdir(parents=True, exist_ok=True)   # open() creates the file, not its folder: a deleted cache dir must not wedge the start
            self._rotate_log(log)
        self.log = open(log, "a", encoding="utf-8") if log else subprocess.DEVNULL
        loading = threading.Event()                     # set once READY: stops the narrator
        kv_rooms: list = []                             # INFO kv_room words, all in before READY: the narrator's kv line
        log_start = os.path.getsize(log) if log else 0  # where this start's log lines begin
        self.log_start = log_start
        if log:
            visible = (env or os.environ).get("CUDA_VISIBLE_DEVICES", "")
            gpus = [int(x) for x in visible.split(",") if x.strip().isdigit()]
            narrator = threading.Thread(target=narrate_start, args=(log, os.path.getsize(log), loading),
                                        kwargs={"gpus": gpus, "on_progress": self._note_load, "kv_rooms": kv_rooms},
                                        daemon=True)
            narrator.start()
        sink = None if log else ProcessEngine.stderr_sink
        stamped = log and self.log
        self.max_context = 0                            # before the new process is visible: never its predecessor's
        try:
            proc = lifeline.popen([engine_bin, "--serve", *args], cwd=cwd, stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE if sink or stamped else self.log,
                                  text=True, encoding="utf-8", errors="replace", bufsize=1, env=env)
            with self.slot_cv:
                self.proc = proc
        except OSError as e:                            # missing or not executable: nothing started, so this is a start error
            loading.set()                               # the narrator stops and the log handle goes back
            if log and self.log not in (None, subprocess.DEVNULL):
                try:
                    self.log.close()
                except OSError:
                    pass
                self.log = None
            raise EngineStartError(f"the engine could not be started: {e}", log) from e
        frame_pipes(self.proc, sink is not None or bool(stamped))
        proc = self.proc
        self.err_pump = None
        if sink:
            self.err_pump = threading.Thread(target=pump_lines, args=(proc.stderr, sink), daemon=True)
            self.err_pump.start()
        elif stamped:                                   # the engine's stderr reaches its log with the time of each line
            self.err_pump = threading.Thread(target=pump_lines, args=(proc.stderr, stamped_writer(self.log)), daemon=True)
            self.err_pump.start()
        # the lines come from a thread up to READY, so the read can time out and the rest of the stream stays for _pump
        ready_q: queue.Queue = queue.Queue()
        ready_pump = threading.Thread(target=self._ready_pump, args=(self.proc, ready_q, self.log), daemon=True)
        self.pump = ready_pump
        ready_pump.start()
        ready_deadline = time.monotonic() + ENGINE_READY_S
        timed_out = False
        while True:
            left = ready_deadline - time.monotonic()
            if left <= 0:
                timed_out = True
                break
            try:
                line = ready_q.get(timeout=left)
            except queue.Empty:
                continue
            if line is None:
                break
            if relay_auto_flags(line):
                continue
            if line.startswith("INFO "):
                self.info.update(info_facts(line))
                kv_rooms.extend(info_kv_rooms(line))
            if line.startswith("VIDEO "):                # whether the in-engine encoder reads video
                self.video = line[6:].strip()
            if line.startswith("READY"):
                f = line.split()
                self.max_context = int(f[1])
                self.can_stop = "stop" in f[2:]
                break
        loading.set()
        if log:
            narrator.join(2)                            # its lines precede what follows READY
            try:
                self.log_ready_pos = os.path.getsize(log)
            except OSError:
                self.log_ready_pos = 0
        if self.max_context <= 0:
            if timed_out:                               # still loading, or hung: end it so the turn is not held
                try:
                    self.proc.kill()
                except OSError:
                    pass
            try:
                self.proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                pass
            ready_pump.join(timeout=2)
            if self.err_pump is not None:               # the last lines, a crash's among them, reach the log first
                self.err_pump.join(timeout=2)
            ready_alive = ready_pump.is_alive()
            err_alive = self.err_pump is not None and self.err_pump.is_alive()
            streams = [self.proc.stdin]
            if not ready_alive:
                streams.append(self.proc.stdout)
            if not err_alive:
                streams.append(self.proc.stderr)
            if self.log not in (None, subprocess.DEVNULL) and not ready_alive and not err_alive:
                streams.append(self.log)
            for stream in streams:
                if stream is not None:
                    try:
                        stream.close()
                    except (OSError, ValueError):
                        pass
            self.log = None
            if timed_out:
                reason = f"the engine did not report READY within {ENGINE_READY_S:.0f} s"
            elif errors := start_errors(log, log_start):   # the engine's own reason
                reason = "; ".join(dict.fromkeys(errors))
            else:
                reason = start_last_line(log, log_start) or "the engine exited before it was ready"
            raise EngineStartError(reason + start_failure_hint(log, log_start), log)
        self.known_ctx = self.max_context   # survives a failed restart
        # an engine's own version (INFO engine=) beats the BUILD.json fallback
        if self.info.get("engine"):
            self.info["version"] = str(self.info["engine"])
        self.ended = False                              # READY: alive from here
        # stdout is pumped on a thread so requests can wait with a timeout
        self.lines: queue.Queue = queue.Queue()
        self.prompt_q: queue.Queue = queue.Queue()      # the engine's answers to held prompts
        self.trace_q: queue.Queue = queue.Queue()       # the flight recorder's TRACE answers, never a reply line
        # the engine reports the slots it actually runs (INFO batch_slots=N), possibly fewer than asked
        asked = int(flag_value(args, "--max-running") or 0)
        self.batch = int(self.info.get("batch_slots") or 0)
        if asked and self.batch != asked:
            print(f"[server] warning: {asked} running requests asked, the engine runs {self.batch or 'one'}", flush=True)
        side = self.info.get("side_slot")
        self.side_slot = side if isinstance(side, int) and 0 <= side < self.batch else None
        ctxs = [int(x) for x in str(self.info.get("slot_contexts") or "").split(",") if x.isdigit()]
        self.slot_ctx = tuple(ctxs) if len(ctxs) == self.batch else ()
        self.slot_order = list(range(self.batch))
        self.slot_q = [queue.Queue() for _ in range(self.batch)]
        self.slot_busy = [False] * self.batch
        # tokens each slot holds (the engine's count, kept up to date as requests end), when it was last used, and a
        # count of its changes: what a prompt's held prefix said of the slot is stale once the slot changed
        self.slot_held: list[int] = [0] * self.batch
        self.slot_used = [0.0] * self.batch
        self.slot_epoch = [0] * self.batch
        self.slot_cancelled = [False] * self.batch
        self.slot_ends = 0                              # BDONE lines so far: a request that got BWAIT waits for the next
        self.batch_progress = 0.0                       # batch replies can advance while a slot or admission waits
        # session identity (a load-balancer header) -> the slots its conversations run in, one owner per slot: a
        # conversation stays in the slot where its K/V sits, so its next turn continues it instead of being admitted
        # wherever and copied in.  A session may hold several slots: parallel agents of one session (a subagent
        # sends its parent's header), a retry while the first request runs.
        self.slot_owner: dict[int, str] = {}
        # the request thread that last took each slot: the slot table shows a running request on its own slot
        self.slot_thread: list[int | None] = [None] * self.batch
        # admission state outlives engine processes: restart() re-runs this while requests wait on it
        if "ctl" not in self.__dict__:
            self.waiting = 0                            # requests waiting for ctl
            self.admitting = 0
            self.wait_lens: list[list[int]] = []        # their prompt lengths
            self.ctl_epoch = 0                          # times ctl was taken
            self.ctl = threading.Lock()                 # one admission or solo request at a time
            self.admission = AdmissionQueue()           # requests waiting for a free slot
            self.prompt_lock = threading.Lock()         # one held prompt asked at a time: its answers come in order
            self.trace_lock = threading.Lock()          # one TRACE command at a time, across a restart
        self.gen = self.__dict__.get("gen", 0) + 1      # which engine process this is
        self._yielded = None                            # (slot, tokens read) of a read that gave way
        self._ctl_erred = False                         # the control lines ended on an ERR
        self.wlock = threading.Lock()                   # serializes stdin writes
        self.console = ConsoleLines()                   # this process's XSLOT and XMAP figures
        self.conversation_totals = None
        self.pump = threading.Thread(target=self._pump, daemon=True)
        self.pump.start()
        with self.wlock:                                # the console's figures from now on
            try:
                self.proc.stdin.write("STATS\n")
                self.proc.stdin.flush()
            except OSError:
                pass

    def _note_load(self, status: dict) -> None:
        self.load_status = status

    @staticmethod
    def _ready_pump(proc, out: queue.Queue, log=None) -> None:
        """The engine's first lines up to READY, for a read that can time out; None when its output closed first."""
        done = False
        try:
            for line in proc.stdout:
                line = engine_line(line)
                log_unparsed(line, log)
                out.put(line)
                if line.startswith("READY"):
                    done = True
                    return
        except (OSError, ValueError):                   # the pipe closed under us (the engine was killed)
            pass
        finally:
            if not done:
                out.put(None)

    def _pump(self):
        proc, lines, log = self.proc, self.lines, self.log   # a restart replaces all three
        slot_q, prompt_q, trace_q = self.slot_q, self.prompt_q, self.trace_q
        line = None
        try:
            for line in proc.stdout:
                line = engine_line(line)
                log_unparsed(line, log)
                if line.startswith(AUTO_FLAGS):             # printed once, before READY; never a reply line
                    continue
                if line.startswith("INFO "):                # a fact the engine updates as it runs; never a reply line
                    if self.proc is proc:
                        self.info.update(info_facts(line))
                    continue
                if line.startswith(CONSOLE_LINES):          # the console's figures (STATS); never a reply line
                    if self.proc is proc:
                        self.console.feed(line)
                    continue
                if line.startswith("CONV "):                # the conversation cache's figures; never a reply line
                    if self.proc is proc:
                        facts = conversation_facts(line)
                        self.conversation = {**self.conversation, **facts}
                        if "restored" in facts:
                            ct = dict(self.conversation_totals or {"restores": 0, "restored_tokens": 0, "restored_ms": 0.0})
                            ct["restores"] += 1
                            ct["restored_tokens"] += int(facts["restored"])
                            ct["restored_ms"] += float(facts.get("restored_ms") or 0.0)
                            self.conversation_totals = ct
                    continue
                if line.startswith("TRACE "):               # the flight recorder's answer; never a reply line
                    if self.proc is proc:
                        trace_q.put(line)
                    continue
                if line.startswith(FATAL_PREFIXES):         # before batch routing
                    if self.proc is proc:
                        self.silent_note = "unrecoverable verification failure: " + line[4:].strip()
                        self.ended = True
                    try:
                        proc.terminate()
                    except OSError:
                        pass
                    break                                   # publish EOF, never the trailing DONE
                if line.startswith("PROMPT "):              # the answer to a held prompt, for whoever sent it
                    prompt_q.put(line)
                    continue
                if slot_q and self.proc is proc:
                    self.batch_progress = time.monotonic()
                if line.startswith(("BT ", "BP ", "BDONE ")) and slot_q:   # a batch slot's own lines (BT <slot> <id> [<id> ..])
                    try:
                        slot_q[int(line.split()[1])].put(line)
                        if line.startswith("BDONE "):       # a request that waits for KV room asks again
                            with self.slot_cv:
                                if self.proc is proc and self.slot_q is slot_q:
                                    self.slot_ends += 1
                                    self.slot_cv.notify_all()
                        continue
                    except (IndexError, ValueError):
                        pass
                lines.put(line)
        except (OSError, ValueError):                       # pipe closed under us (killed or closed)
            pass
        finally:
            if self.proc is proc:                           # a killed engine's pump must not mark its successor
                self.ended = True                           # output closed: it is gone
                if line and line.startswith("ERR"):         # why it exited, when no request read it
                    self.last_err = line[4:].strip()
            lines.put(None)
            prompt_q.put(None)
            trace_q.put(None)
            for q in slot_q:
                q.put(None)

    _NT_CRASH_CODES = {
        0x40000015: "STATUS_FATAL_APP_EXIT",
        0xC0000005: "STATUS_ACCESS_VIOLATION",
        0xC0000006: "STATUS_IN_PAGE_ERROR",
        0xC000001D: "STATUS_ILLEGAL_INSTRUCTION",
        0xC0000094: "STATUS_INTEGER_DIVIDE_BY_ZERO",
        0xC00000FD: "STATUS_STACK_OVERFLOW",
        0xC0000135: "STATUS_DLL_NOT_FOUND",
        0xC000013A: "STATUS_CONTROL_C_EXIT",
        0xC0000374: "STATUS_HEAP_CORRUPTION",
        0xC0000409: "STATUS_STACK_BUFFER_OVERRUN",
        0xE06D7363: "C++ exception",
    }

    @staticmethod
    def _rotate_log(path: str, max_bytes: int = 10 << 20) -> None:
        try:
            if os.path.getsize(path) >= max_bytes:
                os.replace(path, path + ".1")
        except OSError:
            pass

    @classmethod
    def _format_exit_status(cls, rc: int | None) -> str:
        """Human-readable exit status, decoding POSIX signals and Windows NTSTATUS crash codes."""
        if rc is None:
            return "the engine ended (no exit status)"
        if rc < 0:
            try:
                return f"the engine was killed by {signal.Signals(-rc).name}"
            except ValueError:
                return f"the engine was killed by signal {-rc}"
        if rc in cls._NT_CRASH_CODES:
            return f"the engine crashed (0x{rc:08X} {cls._NT_CRASH_CODES[rc]})"
        if rc >= 0x80000000:
            return f"the engine crashed (0x{rc:08X})"
        return f"the engine exited (code {rc})"

    def _died(self) -> EngineDied:
        return EngineDied(self.death_note())

    def death_note(self) -> str:
        """What is known of why the engine ended: its exit code or signal and its last error line, never a guess."""
        if getattr(self, "silent_note", None):          # the server ended it
            return self.silent_note
        tail = ""
        try:
            with open(self.log_path, "rb") as f:
                f.seek(0, 2)
                size = f.tell()
                start = getattr(self, "log_start", None)
                if isinstance(start, bool) or not isinstance(start, int):
                    start = max(0, size - 4096)      # no boundary recorded: the bounded tail
                if 0 <= start <= size:               # a boundary outside the file is not this run's: nothing to attribute
                    f.seek(max(start, size - 4096))
                    tail = f.read(4096).decode("utf-8", "replace")
        except (OSError, TypeError):
            pass
        for line in reversed(tail.splitlines()):
            if "issue #29" in line:
                return "the engine's watchdog stopped it: " + line.strip()
        proc = self.proc                                 # None between restart's close and start
        if proc is None:
            proc = getattr(self, "_reaped", None)        # a reaped child keeps its exit status
        rc = proc.poll() if proc is not None else None
        if rc is None and proc is not None and getattr(self, "ended", False):
            try:                                         # its output closed: the exit status follows at once
                rc = proc.wait(timeout=2)
            except (subprocess.TimeoutExpired, AttributeError):
                pass
        status = self._format_exit_status(rc)
        if (rc is None or rc >= 0) and self.last_err:    # its last stdout words
            return f"{status} after it reported: {self.last_err}"
        raw_lines = [unstamp(x) for x in tail.splitlines()]
        err_idx = next((i for i in range(len(raw_lines) - 1, -1, -1)
                        if ": error: " in raw_lines[i] or raw_lines[i].lstrip().startswith("ERR")), None)
        if err_idx is not None:
            block = [raw_lines[err_idx].strip()]
            for nxt in raw_lines[err_idx + 1:]:
                if nxt.startswith(("  ", "\t")) and nxt.strip():
                    block.append(nxt.strip())
                else:
                    break
            return f"{status}, last error in its log: {' | '.join(block)}"
        lines = [x.strip() for x in raw_lines]
        last = next((x for x in reversed(lines) if x.startswith("basalt")), "")
        return f"{status}, last log line: {last}" if last else f"{status}, nothing in its log"

    def alive(self) -> bool:
        proc = self.proc                                 # read once: restart()/close() may clear it
        return proc is not None and not getattr(self, "ended", False) and proc.poll() is None

    def exit_code(self):
        if self.proc is None:
            return None
        try:
            return self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            return None

    def unload(self):
        """Release GPU/RAM between requests, retaining the spawn config for automatic reloading."""
        self.close()
        self.unloaded = True

    def discard(self):
        """End the engine without giving a sleeping one its GPU state back: the VRAM it left is in use by another model,
        so it is killed where it sleeps and its RAM-only conversations are lost."""
        with self.sleep_lock:
            if self.asleep and self.proc is not None:
                self.asleep = False
                try:
                    self.proc.kill()
                    self.proc.wait(timeout=20)
                except (OSError, subprocess.TimeoutExpired):
                    pass
        self.unload()

    def held_mib(self) -> int | None:
        """The RAM this engine's process holds besides file-backed pages: anonymous and shared memory from
        /proc/PID/status; None where that is unreadable."""
        try:
            with open(f"/proc/{self.proc.pid}/status", encoding="ascii") as f:
                kb = {k: int(v.split()[0]) for k, _, v in (line.partition(":") for line in f)
                      if k in ("RssAnon", "RssShmem")}
        except (OSError, AttributeError, ValueError, IndexError):
            return None
        return sum(kb.values()) >> 10 if len(kb) == 2 else None

    RESTART_RETRY_S = 15.0   # between restart() tries, for VRAM to be released

    def restart(self, tries: int = 3):
        """Start the engine again after it died; a start that exits before READY is retried."""
        info = dict(self.info)
        with self.slot_cv:
            self.starting = True                 # prepare() answers 503 meanwhile
        self.loading, self.load_status = True, {}
        try:
            self.close()
            for i in range(tries):
                # not alive until READY, so no request sees a half-started engine; __init__ clears `ended`
                self.ended = True
                try:
                    self.__init__(*self.spawn)
                    break
                except EngineStartError:
                    if self.proc is None:               # the program could not be started: a retry cannot help
                        raise
                    try:
                        self.proc.wait(timeout=60)
                    except (subprocess.TimeoutExpired, OSError):
                        pass
                    if self.proc.poll() is None:
                        raise EngineStuck("the engine is still releasing GPU/RAM; retry starting after it exits") from None
                    if i == tries - 1:
                        raise
                    print(f"[server] warning: the engine did not start (try {i + 1} of {tries}), retrying in "
                          f"{self.RESTART_RETRY_S:g} s", flush=True)
                    time.sleep(self.RESTART_RETRY_S)
        finally:
            self.loading = False
            with self.slot_cv:                   # wake the requests that waited through the restart
                self.starting = False
                self.slot_cv.notify_all()
        self.info = {**info, **self.info}

    def _parse_done(self, line):
        f = line.split()
        self.read_ms = getattr(self, "read_ms", 0.0) + float(f[3])
        self.last = {"generated": int(f[1]), "prompt_tokens": int(f[2]), "prompt_ms": float(f[3]),
                     "decode_ms": float(f[4]), "finish": f[5]}
        if len(f) >= 9:                                   # conversation cache fields
            self.last.update(drafts_accepted=int(f[6]), drafts_offered=int(f[7]), reused=int(f[8]))
        if len(f) >= 11:                                  # decode hit rate
            self.last.update(hits=int(f[9]), lookups=int(f[10]))
        if len(f) >= 13:                                  # decode lookups read from the expert file
            self.last.update(file_reads=int(f[12]))
        if len(f) >= 15:                                  # prompt tokens actually read
            self.last.update(prompt_read=int(f[14]))
        if len(f) >= 16:                                  # experts read over PCIe
            self.last.update(offloaded=int(f[15]))
        if len(f) >= 17:                                  # decode windows of this run
            self.last.update(windows=int(f[16]))
        if REQUEST_LINES:
            self._echo_request()

    def _echo_request(self) -> None:
        """--request-lines: one stdout line for the request the last DONE ended."""
        d = self.last
        read, gen = d.get("prompt_read", 0), d["generated"]
        print("[server] request prompt %d cached %d output %d prompt_read %.0f ms total %.0f ms prefill %.1f tok/s "
              "decode %.1f tok/s" % (d["prompt_tokens"], d.get("reused", 0), gen, d["prompt_ms"],
                                     d["prompt_ms"] + d["decode_ms"],
                                     1000.0 * read / d["prompt_ms"] if d["prompt_ms"] > 0 else 0.0,
                                     1000.0 * gen / d["decode_ms"] if d["decode_ms"] > 0 else 0.0), flush=True)

    def vram(self, reserve_mib: int | None, timeout: float = 120.0) -> dict:
        """Resize the expert cache to leave `reserve_mib` free (None: the starting reserve); returns the engine's
        figures. Caller holds the service FIFO. ValueError carries the engine's refusal."""
        return self._vram_command("VRAM" + ("" if reserve_mib is None else f" {int(reserve_mib)}"), timeout)

    def can_sleep(self) -> bool:
        return suspend.available()

    def sleep(self, ram_check=None, timeout: float = 120.0) -> dict:
        """SLEEP: the engine gives its expert cache's VRAM back (its experts stay in RAM), then the driver moves the
        rest of its GPU state to host memory and releases the VRAM. `ram_check()`, asked once the cache is down, says
        why the rest would not fit in RAM (None: it fits). Caller holds the service FIFO and the control lines.
        ValueError: not asleep (the engine is as it was)."""
        with self.sleep_lock:
            out = self._vram_command("SLEEP", timeout)
            why = ram_check() if ram_check is not None else None
            held = None
            if why is None:
                held = vram.process_by_gpu(self.proc.pid)   # what the driver is about to move out of VRAM, per card
                why = suspend.suspend(self.proc.pid)
            if why is not None:
                self._vram_command("WAKE", timeout)
                raise why if isinstance(why, ValueError) else ValueError(why)    # a RamShort keeps its numbers
            self.parked = held
            self.asleep = True
            return out

    def wake(self, timeout: float = 120.0, vram_check=None) -> dict:
        """The driver puts the GPU state back, then WAKE refills the expert cache from RAM. `vram_check(parked)`,
        asked first, says why the VRAM the state needs is not free (None: it is); WakeBlocked then, the engine untouched
        and still asleep. EngineDied when the GPU state or the caches cannot come back: the engine is ended here, its
        death note the failed wake, so the caller's load starts it again at once."""
        with self.sleep_lock:
            why = vram_check(self.parked) if vram_check is not None else None
            if why is not None:
                raise WakeBlocked(why)
            t = time.time()
            why = suspend.resume(self.proc.pid)
            self.restore_s = time.time() - t
            if why is None:
                self.asleep = False
                try:
                    return self._vram_command("WAKE", timeout)
                except ValueError as e:                 # its caches could not come back: start it again
                    why = str(e)
            self.asleep = False
            self.silent_note = f"waking the model failed ({why})"
            self.ended = True
            self._kill_silent(self.proc)
            raise EngineDied(why)

    def eos_ids(self) -> set[int]:
        """The ids the engine ends a reply on (INFO eos_ids=a,b)."""
        return {int(i) for i in str(self.info.get("eos_ids") or "").split(",") if i}

    def _vram_command(self, command: str, timeout: float) -> dict:
        """Send a VRAM, SLEEP or WAKE command and read its VRAM line."""
        if not self.alive():
            raise EngineDied("the engine is not running")
        what = command.split()[0]
        try:
            self._send(command)
        except EngineDied:
            self._retire(f"the {what} command failed")
            raise
        deadline = time.monotonic() + timeout
        while True:
            try:
                line = self.lines.get(timeout=max(0.1, deadline - time.monotonic()))
            except queue.Empty:
                self._retire(f"the {what} command timed out")
                raise EngineDied(f"the engine did not answer the {what} command") from None
            if line is _WAKE:
                continue
            if line is None:
                raise EngineDied("the engine ended")
            line = line.strip()
            if line.startswith("ERR"):
                raise ValueError(line[4:].strip() or f"the engine refused the {what} command")
            if line.startswith("VRAM "):
                out = {}
                for kv in line.split()[1:]:
                    k, _, v = kv.partition("=")
                    out[k] = int(v) if v.lstrip("-").isdigit() else v
                self.info.update({k: out[k] for k in ("expert_slots", "vram_free_mib") if k in out})
                self.info["vram"] = out
                return out
            if time.monotonic() > deadline:
                self._retire(f"the {what} command timed out")
                raise EngineDied(f"the engine did not answer the {what} command")

    def trace(self, timeout: float = 15.0) -> dict:
        """TRACE: a flight recorder dump (--trace-ring), {"path": the file}. Asked any time, also while a request
        decodes: the line goes over stdin like STOP and the pump takes the answer to trace_q, so neither the
        service FIFO nor the control lines are waited for. One at a time. The engine's refusal (the recorder is
        off, a dump is being written, the dump did not finish) comes back as its ValueError; TimeoutError when
        it did not answer in time. Stale answers are drained before the send, but an earlier call that timed out
        can still have its dump finish during this one: the engine drops a TRACE while one is outstanding, so this
        call then returns that earlier dump's path - a fresh dump all the same."""
        if not self.alive():
            raise EngineDied("the engine is not running")
        with self.trace_lock:
            q = self.trace_q   # one queue serves the whole call: the None a restart's old pump puts reaches this
                               # waiter through the queue it took before the send (EngineDied, not a timeout)
            while True:                                   # an earlier call's late answer is not this one's
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
            self._send("TRACE")
            deadline = time.monotonic() + timeout
            while True:
                left = deadline - time.monotonic()
                if left <= 0:
                    raise TimeoutError("the engine did not answer the TRACE command")
                try:
                    line = q.get(timeout=left)
                except queue.Empty:
                    raise TimeoutError("the engine did not answer the TRACE command") from None
                if line is None:
                    raise EngineDied("the engine ended")
                line = line.strip()
                if line.startswith("TRACE ERR"):
                    raise ValueError(line[len("TRACE ERR"):].strip() or "the engine refused the trace dump")
                if line.startswith("TRACE path="):
                    return {"path": line[len("TRACE path="):]}

    ENC_TIMEOUT_S = 300.0

    def encode_images(self, jobs: list, timeout: float | None = None, *, register: bool = False) -> list[str]:
        """ENC: the engine's in-process image encoder reads each (image file, output file) of `jobs` and answers one
        `OK <n> <nx> <ny> <ms>` line per image. Caller holds the service FIFO; with batch slots the control lines are
        taken here too (a decoding slot pauses for the encode). ValueError carries the engine's refusal."""
        return self._encode(("ENCM " if register else "ENC ") + " ".join(f"{img} {out}" for img, out in jobs), len(jobs), "image", timeout)

    def encode_video(self, video, out, words: str = "", timeout: float | None = None) -> str:
        """ENCV: the engine's in-process encoder reads the video file and writes one record per group to `out`; its
        `OK <groups> <nx> <ny> <ms> <time,...>` line. As encode_images otherwise."""
        return self._encode(f"ENCV {video} {out} {words}".rstrip(), 1, "video", timeout)[0]

    def _retire(self, why: str) -> None:
        """End the engine after an encode timeout: a late reply leaves the command stream unsafe to
        reuse, so the next request restarts a fresh one; the child is stopped now, not left holding
        the VRAM the restart needs."""
        self.ended = True
        proc = self.proc
        if proc is not None and proc.poll() is None and not self.silent_note:   # a live child: retirement is the cause
            self.silent_note = why + "; the engine was retired"
            try:
                proc.kill()
                proc.wait(timeout=20)                   # restart()/close() handles one still exiting
            except (OSError, subprocess.TimeoutExpired):
                pass

    def _encode(self, command: str, replies: int, what: str, timeout: float | None) -> list[str]:
        if not self.alive():
            raise EngineDied("the engine is not running")
        timeout = self.ENC_TIMEOUT_S if timeout is None else timeout
        have_ctl = False
        if self.batch:
            turn = self._take_control(threading.Event(), 1)
            try:
                while True:
                    next(turn)
            except StopIteration:
                have_ctl = True
        try:
            self._send(command)
            deadline = time.monotonic() + timeout
            got: list[str] = []
            while len(got) < replies:
                try:
                    line = self.lines.get(timeout=max(0.1, deadline - time.monotonic()))
                except queue.Empty:
                    self._retire(f"the {what} command timed out")
                    raise EngineDied(f"the engine did not answer the {what} command") from None
                if line is _WAKE:
                    continue
                if line is None:
                    raise EngineDied("the engine ended")
                line = line.strip()
                if line.startswith("ENC ERR"):
                    raise ValueError(f"the {what} could not be read: " + (line[8:].strip() or "the engine refused it"))
                if line.startswith("ENC OK "):
                    got.append(line[4:])
                elif time.monotonic() > deadline:
                    self._retire(f"the {what} command timed out")
                    raise EngineDied(f"the engine did not answer the {what} command")
            return got
        finally:
            if have_ctl:
                self._release_control()

    @staticmethod
    def sampling_keys(sampling: dict) -> str:
        """The GEN line's sampling keys, each value as sent (the handler refused what is out of range,
        config.checked_sampling); a field left out is not sent.  A temperature of 0 is greedy, as an absent one;
        penalties that change nothing (repetition 1, frequency and presence 0) are not sent."""
        keys = ""
        t = sampling.get("temperature")
        if _number(t) and float(t) > 0.0:
            keys += f" temperature={float(t)!r}"
        tp = sampling.get("top_p")
        if _number(tp):
            keys += f" top_p={float(tp)!r}"
        tk = sampling.get("top_k")
        if _number(tk) and tk == int(tk):
            keys += f" top_k={int(tk)}"
        mp = sampling.get("min_p")
        if _number(mp):
            keys += f" min_p={float(mp)!r}"
        rp = sampling.get("repetition_penalty")
        rp_on = _number(rp) and float(rp) != 1.0
        pf = sampling.get("frequency_penalty")
        pf_on = _number(pf) and float(pf) != 0.0
        pp = sampling.get("presence_penalty")
        pp_on = _number(pp) and float(pp) != 0.0
        if rp_on:
            keys += f" penalty_repeat={float(rp)!r}"
        if pf_on:
            keys += f" penalty_freq={float(pf)!r}"
        if pp_on:
            keys += f" penalty_present={float(pp)!r}"
        if rp_on or pf_on or pp_on:
            # the window the penalties count over: the request's, else llama.cpp's default
            pln = sampling.get("penalty_last_n")
            keys += f" penalty_last_n={int(pln) if _number(pln) else PENALTY_LAST_N_DEFAULT}"
        tt = sampling.get("thinking_temperature")
        tc = sampling.get("think_close")
        if _number(tt) and _number(tc) and float(tt) >= 0.0 and int(tc) >= 0:
            keys += f" think_temp={float(tt)!r} think_close={int(tc)}"
            seq = sampling.get("think_close_seq")
            if seq:
                keys += f" think_close_seq={seq}"
        seed = sampling.get("seed")
        if _number(seed) and seed == int(seed):
            keys += f" seed={int(seed)}"
        # the horde/koboldcpp filters and the dynamic temperature + smoothing (the engine refuses a list
        # filter or a dynamic temperature on the wide path; config.checked_sampling validates the ranges)
        z = sampling.get("tfs")
        if _number(z) and 0.0 < float(z) < 1.0:
            keys += f" tfs={float(z)!r}"
        ty = sampling.get("typical")
        if _number(ty) and 0.0 < float(ty) < 1.0:
            keys += f" typ={float(ty)!r}"
        ta = sampling.get("top_a")
        if _number(ta) and float(ta) > 0.0:
            keys += f" top_a={float(ta)!r}"
        xp = sampling.get("xtc_probability")
        if _number(xp) and float(xp) > 0.0:
            keys += f" xtc_p={float(xp)!r}"
            xt = sampling.get("xtc_threshold")
            if _number(xt) and float(xt) > 0.0:
                keys += f" xtc_t={float(xt)!r}"
        lo, hi = sampling.get("dynatemp_min"), sampling.get("dynatemp_max")
        if _number(lo) and _number(hi) and float(lo) != float(hi):
            keys += f" dyna_lo={float(lo)!r} dyna_hi={float(hi)!r}"
            ex = sampling.get("dynatemp_exponent")
            if _number(ex) and float(ex) > 0.0:
                keys += f" dyna_exp={float(ex)!r}"
        sf = sampling.get("smoothing_factor")
        if _number(sf) and float(sf) > 0.0:
            keys += f" sm_f={float(sf)!r}"
            sc = sampling.get("smoothing_curve")
            if _number(sc):
                keys += f" sm_c={float(sc)!r}"
        # relaxed_drafting: this request's --relaxed-drafting threshold, 0 or false for exact sampling
        rd = sampling.get("relaxed_drafting")
        if rd is False:
            keys += " relax=0"
        elif _number(rd):
            keys += f" relax={float(rd)!r}"
        gram = grammar_key(sampling.get(GRAMMAR_KEY))
        gp = gprompt_key(sampling.get(GPROMPT_KEY)) if gram else ""
        reply = sampling.get(REPLY_KEY)
        rk = f" reply={int(reply)}" if _number(reply) and int(reply) > 0 else ""   # the ids past it are the reply so far
        sf_mode = sampling.get("script_filter")
        sfk = f" script_filter={sf_mode}" if sf_mode in ("off", "auto", "ban-cjk") else ""
        return keys + ProcessEngine.projection_key(sampling) + bias_key(sampling.get(BIAS_KEY)) \
            + gram + gp + rk + sfk + logprobs_key(sampling.get(LOGPROBS_KEY))

    @staticmethod
    def projection_key(sampling: dict) -> str:
        """`cvec=0|1` key for the speed-projection control vector (ignored by engines without one)."""
        on = sampling.get("experimental_speed_projection")
        return f" cvec={int(on)}" if isinstance(on, bool) else ""

    def _send(self, text: str, *, target=None):
        try:
            proc, lock = (self.proc, self.wlock) if target is None else target
            with lock:
                proc.stdin.write(text + "\n")
                proc.stdin.flush()
        except (OSError, ValueError, AttributeError):    # the pipe is gone
            raise self._died() from None

    def _batch_timeout(self, proc, what: str) -> EngineDied:
        """Retire the process whose reply timed out, even if another request is restarting the engine."""
        with self.slot_cv:
            if self.proc is not proc or not self.alive():
                return EngineDied("the engine ended while the server waited for its reply")
            self._mark_silent()
        self._kill_silent(proc)
        return EngineSilent(f"{what}; the server ended the engine")

    def _control(self, cancel, on_token, stop_when=None, idle=None, stop_soon=None, prompt_len=0):
        """Read the control lines of a GEN/BGEN, yielding None as heartbeat and False per token (on_token gets the id).
        Ends at DONE (solo) or BADM; `stop_when()` true sends STOP once, and so does `stop_soon` once set (checked
        as well whenever the consumer comes back). `idle()` runs whenever no line came for 0.5 s: a prompt read
        beside the slots' windows sends no progress line."""
        stopped = False
        proc, lines = getattr(self, "proc", None), self.lines
        silence = float(self.silence_s or 0)
        allow = silence + min(prompt_len, PP_CHUNK_MAX) / PP_FLOOR_TOK_S if silence else 0.0
        heard = beat = time.monotonic()
        read_to = 0
        lp = None                                        # the P line of the next T line (logprobs)
        detach_cancel = _attach_wake(cancel, lines)
        detach_stop = _attach_wake(stop_soon, lines)
        try:
            while True:
                if not stopped and stop_soon is not None and stop_soon.is_set() and self._ctl_mode == "solo":
                    self._send("STOP")
                    stopped = True
                if cancel.is_set() and not stopped:
                    self._send("STOP")
                    stopped = True
                try:
                    # polls the cancel event every 0.5 s when cancel is a plain Event; WakeEvent wakes at once
                    last = max(heard, getattr(self, "batch_progress", 0.0))
                    wait = 0.5 if not allow else max(0.0, min(0.5, last + allow - time.monotonic()))
                    line = lines.get(timeout=wait)
                except queue.Empty:
                    if allow and time.monotonic() >= max(heard, getattr(self, "batch_progress", 0.0)) + allow:
                        self._ctl_erred = True
                        raise self._batch_timeout(proc, "the engine stopped answering a batch admission or solo run")
                    if cancel.is_set() and not stopped:
                        self._send("STOP")
                        stopped = True
                    if idle is not None:
                        idle()
                    if time.monotonic() - beat >= 10.0:
                        beat = time.monotonic()
                        yield None
                    continue
                if line is _WAKE:
                    continue
                heard = beat = time.monotonic()
                if line is None:
                    raise self._died()
                if line.startswith("P "):
                    lp = logprob_line(line.split()[1:])
                    continue
                if line.startswith("T "):
                    allow = silence
                    on_token(logprob_token(int(line[2:]), lp))
                    lp = None
                    if not stopped and (cancel.is_set() or (stop_when is not None and stop_when())):
                        self._send("STOP")
                        stopped = True
                    yield False                              # a token (not a heartbeat)
                elif line.startswith("PP "):
                    f = line.split()
                    if len(f) >= 3 and f[1].isdigit() and f[2].isdigit():
                        self._note_read(f)
                        self.prefill_tok_s_mean = float(f[4]) if len(f) >= 5 else None
                        rate, chunk = self.prefill_tok_s_mean or 0.0, int(f[1]) - read_to
                        read_to = int(f[1])
                        if silence and rate > 0 and chunk > 0:
                            allow = max(silence, PP_SLACK * chunk / rate)
                    if not stopped and cancel.is_set():
                        # stop during the prompt read, not after the first token
                        self._send("STOP")
                        stopped = True
                    yield None
                elif line.startswith("PL "):
                    self._note_live(line)
                    if not stopped and cancel.is_set():
                        self._send("STOP")
                        stopped = True
                    yield None
                elif line.startswith("RESUME "):
                    self._note_resume(line)
                    f = line.split()
                    if len(f) > 1 and f[1].isdigit():
                        read_to = int(f[1])
                elif line.startswith("DONE"):
                    self._parse_done(line)
                    self._last_done = line
                elif line.startswith("BWAIT "):             # no KV room for the admission now: nothing ran
                    self._ctl_result = ("wait",)
                    return
                elif line.startswith("BADM "):
                    f = line.split()
                    # BADM <slot> 1: continues, the admission's token already sent; 2: continues, no token yet (the slot's
                    # first window makes it); 0: done
                    self._ctl_result = ("badm", len(f) >= 3 and f[2] in ("1", "2"), len(f) >= 3 and f[2] == "2")
                    return
                elif line.startswith("YIELDED "):            # <slot> <tokens read> after BYIELD
                    f = line.split()
                    if len(f) >= 3 and f[1].lstrip("-").isdigit() and f[2].isdigit():
                        self._yielded = (int(f[1]), int(f[2]))
                elif line.startswith("ERR"):
                    self._ctl_erred = True                   # the engine refused it and is idle: no DONE follows
                    raise request_err(line[4:].strip())
                if line.startswith("DONE") and self._ctl_mode == "solo":
                    self._ctl_result = ("done", None)
                    return
        finally:
            detach_cancel()
            detach_stop()

    def _drain_control(self, until: str | tuple[str, ...], born: int | None = None):
        """Drain through the reply, retiring the child if the control stream goes quiet before its terminator."""
        proc, lines = self.proc, self.lines
        silence = float(self.silence_s or 0)
        heard = time.monotonic()
        while True:
            if born is not None and (self.gen != born or not self.alive()):
                return None
            try:
                wait = 1.0 if not silence else max(0.0, min(1.0, heard + silence - time.monotonic()))
                line = lines.get(timeout=wait)
            except queue.Empty:
                if silence and time.monotonic() >= heard + silence:
                    raise self._batch_timeout(proc, f"the engine stopped answering while waiting for {until}")
                continue
            if line is _WAKE:
                continue
            if line is None:
                return None
            heard = time.monotonic()
            if line.startswith("DONE"):
                self._parse_done(line)
            if line.startswith(until) or line.startswith("ERR"):
                return line

    def _release_slot_when_done(self, slot: int, prompt_size: int | None = None, wait_s: float = 0.0, cancel=None,
                                born: int | None = None):
        """BSTOP a slot whose consumer left and free it at BDONE. Waits up to `wait_s` (or, while `cancel` is unset, until the
        slot finishes or `cancel` fires) and returns its fields (None when it has not come: the rest is freed in the
        background)."""
        with self.slot_cv:
            if getattr(self, "starting", False) or (born is not None and self.gen != born) or slot >= len(self.slot_q):
                return None
            slots = self.slot_q
            target = (self.proc, self.wlock)
        try:
            self._send(f"BSTOP {slot}", target=target)
        except EngineDied:
            pass
        proc, q = target[0], slots[slot]
        silence = float(self.silence_s or 0)
        heard = time.monotonic()

        def drain(end, stop_ev=None):   # "done" (fields) | "gone" (engine ended) | "wait" (not yet)
            nonlocal heard
            while time.monotonic() < end:
                if self.slot_q is not slots or getattr(self, "starting", False):
                    return "gone", None
                if stop_ev is not None and stop_ev.is_set():
                    return "wait", None
                step = 0.2 if stop_ev is not None else 5.0
                wait = min(step, end - time.monotonic())
                if silence:
                    wait = min(wait, heard + silence - time.monotonic())
                try:
                    line = q.get(timeout=max(0.0, wait))
                except queue.Empty:
                    if silence and time.monotonic() >= heard + silence:
                        self._batch_timeout(proc, f"the engine stopped answering BSTOP for slot {slot}")
                        return "gone", None
                    if stop_ev is not None and not self.alive():
                        return "gone", None
                    continue
                if line is None:
                    return "gone", None
                heard = time.monotonic()
                if line.startswith("BDONE "):
                    f = line.split()
                    return "done", f
            return "wait", None

        def free(fields):
            with self.slot_cv:
                if self.slot_q is not slots or getattr(self, "starting", False):
                    return None
                if fields is not None:
                    self._note_bdone(slot, fields)
                cancelled = bool(cancel is not None and cancel.is_set())
                # BDONE counts the whole slot run even when the consumer closed partway through a BT line.
                generated = int(fields[2]) if fields and len(fields) > 2 and fields[2].isdigit() else 0
                self._hold(slot, prompt_size + generated - 1 if prompt_size is not None and generated else 0,
                           cancelled=cancelled)
                self.slot_busy[slot] = False
                self.slot_cv.notify_all()
                return fields

        if cancel is not None and not cancel.is_set():
            state, fields = drain(float("inf"), stop_ev=cancel)
        else:
            state, fields = drain(time.monotonic() + wait_s) if wait_s > 0 else ("wait", None)
        if state != "wait":
            return free(fields)

        def wait():
            _, fields = drain(float("inf"))
            free(fields)
        threading.Thread(target=wait, daemon=True).start()
        return None

    def _note_bdone(self, slot: int, f: list[str]):
        """Keep a slot's draft counts from its BDONE line (optional trailing accepted, offered; None when absent)."""
        known = len(f) >= 7 and f[5].isdigit() and f[6].isdigit()
        self.slot_drafts[slot] = (int(f[5]) if known else None, int(f[6]) if known else None, time.time())

    def _bdone_last(self, f: list[str]):
        """This thread's `last` after a BDONE: finish, decode ms and the request's own draft counts and windows
        (optional trailing accepted, offered, windows; without them they are unknown, never an earlier run's)."""
        if len(f) < 5 or not isinstance(self.last, dict):
            return
        prev = {k: v for k, v in self.last.items() if k not in ("drafts_accepted", "drafts_offered", "windows", "hits", "lookups", "offloaded")}
        counts = {"drafts_accepted": int(f[5]), "drafts_offered": int(f[6])} \
            if len(f) >= 7 and f[5].isdigit() and f[6].isdigit() else {}
        if len(f) >= 8 and f[7].isdigit():
            counts["windows"] = int(f[7])
        if len(f) >= 11 and all(x.isdigit() for x in f[8:11]):   # the request's expert lookups (none counted: all zero)
            counts.update(hits=int(f[8]), lookups=int(f[9]), offloaded=int(f[10]))
        self.last = {**prev, **counts, "finish": f[3], "decode_ms": float(f[4]),
                     "generated": int(f[2]) if f[2].isdigit() else self.last.get("generated")}

    def _carry_drafts(self, carry: list[int], final: bool):
        """Draft counts and windows of a request that ran in several engine runs (solo, then a slot, ...): the run
        just read adds to `carry`; at the request's last run `carry` joins its counts."""
        last = self.last
        if not isinstance(last, dict):
            last = {}
        drafts = last.get("drafts_offered") is not None and last.get("drafts_accepted") is not None
        windows = last.get("windows") is not None
        if final:
            if drafts:
                last["drafts_accepted"] += carry[0]
                last["drafts_offered"] += carry[1]
            if windows:
                last["windows"] += carry[2]
            carry[:] = [0, 0, 0]
        else:
            if drafts:
                carry[0] += last["drafts_accepted"]
                carry[1] += last["drafts_offered"]
            if windows:
                carry[2] += last["windows"]

    def _note_live(self, line: str):
        """A `PL <position> <total> <ms> <tok/s>` line: the display's position and speed inside a chunk."""
        f = line.split()
        if len(f) >= 5 and f[1].isdigit() and f[2].isdigit():
            self._note_read(f)
            try:
                self.prefill_tok_s_mean = float(f[4])
            except ValueError:
                pass

    def _note_first_reused(self, first: list, last0):
        """Keep the reused-prefix count of the request's first engine run: later runs of the same request (solo, then
        a slot; a read that gave way) find its own prompt and tokens in the slot, which is not an earlier cache."""
        last = self.last
        if not first and isinstance(last, dict) and last is not last0 and last.get("reused") is not None:
            first.append(last["reused"])

    def _carry_run(self, carry: list[int], first: list, last0, final: bool):
        """After an engine run: carry the draft counts and, at the request's last run, report the first run's reuse
        and the prompt-read time of all its runs (a later run only re-reads the token the slot lacks)."""
        self._note_first_reused(first, last0)
        last = self.last
        if final and isinstance(last, dict) and last is not last0:
            if first:
                last["reused"] = first[0]
            if self.read_ms > 0:
                # the read count of the whole request belongs beside the read time of all its runs, else a later run
                # that re-reads almost nothing reports a stamp-sized prompt_ms for the whole prompt
                last["prompt_ms"] = self.read_ms
            first.clear()
        self._carry_drafts(carry, final)

    BDONE_WAIT_S = 2.0   # a leaving consumer waits this long for its slot's BDONE (the request's draft counts)

    YIELDS_MAX = 2   # times one prompt read may give way to a shorter waiting one

    def _take_control(self, cancel, plen: int, after_epoch: int | None = None):
        """Wait for the control lines, yielding None heartbeats; False when cancelled. `after_epoch`: let requests
        already waiting go first."""
        entry = [plen]
        with self.slot_cv:
            self.waiting += 1
            self.wait_lens.append(entry)
        beat = time.monotonic()
        acquired = False
        try:
            while True:
                if not self.alive() and not getattr(self, "starting", False):
                    # engine gone and not restarting: end now rather than wait for lines nobody will answer
                    raise EngineDied("the engine stopped while this request waited; it was not sent")
                with self.slot_cv:
                    turn = after_epoch is None or self.ctl_epoch > after_epoch or self.waiting <= 1
                if turn and self.ctl.acquire(timeout=0.5):
                    # a much shorter waiting request goes first: a decoder asking again is not held behind long reads
                    with self.slot_cv:
                        shorter = any(e is not entry and e[0] * 2 <= plen for e in self.wait_lens)
                    if self.alive() and not shorter:
                        acquired = True
                        break
                    self.ctl.release()                  # died or restarting while acquiring, or a shorter one goes first
                    turn = False
                if not turn:
                    with self.slot_cv:
                        self.slot_cv.wait(timeout=0.5)
                if cancel.is_set():
                    return False
                if time.monotonic() - beat >= 10.0:     # heartbeat every 10 s
                    beat = time.monotonic()
                    yield None
        finally:
            with self.slot_cv:
                self.waiting = max(0, self.waiting - 1)
                if entry in self.wait_lens:
                    self.wait_lens.remove(entry)
                if acquired:
                    self.admitting = getattr(self, "admitting", 0) + 1
                    self.ctl_epoch += 1
                    self.slot_cv.notify_all()
        return True

    def _release_control(self):
        with self.slot_cv:
            self.admitting = max(0, getattr(self, "admitting", 0) - 1)
            self.slot_cv.notify_all()
        self.ctl.release()

    SOLO_AGAIN_MAX = 2      # times a request alone in a slot returns to the solo path
    SOLO_AGAIN_MIN_LEFT = 32  # ... and only with this many tokens still allowed

    def _may_go_solo(self, left: int, times: int, embeddings) -> bool:
        """Whether a request alone in a slot should go back to the solo path (needs INFO slot_cache=1; never on a
        continuous engine, whose lone slot runs the solo window where it is)."""
        if (embeddings or times >= self.SOLO_AGAIN_MAX or left < self.SOLO_AGAIN_MIN_LEFT or
                not (self.info or {}).get("slot_cache") or (self.info or {}).get("continuous") or
                ((self.info or {}).get("slot0_solo") and not (self.info or {}).get("solo_any_slot"))):
            return False
        with self.slot_cv:
            return (sum(1 for b in self.slot_busy if b) == 1 and self.waiting == 0
                    and getattr(self, "admitting", 0) == 0 and len(self.admission) == 0
                    and not getattr(self.admission, "room", None))

    def _shorter_waiting(self, plen: int, free: int = 1) -> bool:
        """A waiting prompt under half this length is worth giving way to, when `free` slots are free (the one it
        will run in, and the one the read waits in if it holds none yet)."""
        with self.slot_cv:
            return (sum(1 for b in self.main_slots() if not self.slot_busy[b]) >= free and
                    any(e[0] * 2 <= plen for e in self.wait_lens))

    def generate_batched(self, ids, max_new, sampling, cancel, embeddings=None, session=None, stop_soon=None, side=False,
                         pin_session=False):
        """--batch: run solo (GEN) while alone, move to a batch slot (BGEN) when others arrive, and return to solo
        when left alone. Prompt reads and admissions take the control lines one at a time; a long read may give way
        to a much shorter waiting one (BYIELD). An early-leaving consumer is STOPped/BSTOPped and drained. The prompt
        goes to the engine once, as a text it tokenizes or as ids, and every run of the request names it by handle."""
        if not self.alive():
            raise EngineDied("the engine is unavailable; this request was not sent")
        self.progress = None
        self._reset_read()
        self._reset_windows()
        handle, n = self._hold_prompt(ids, embeddings)
        held = {"handle": handle, "gen": self.gen}      # the prompt on this engine process (a restart loses it)
        try:
            if isinstance(ids, PromptText):     # counted: an over-long prompt is refused here, before the stream starts
                max_new = ids.settle(n, int(max_new), self.max_context)
                yield None
            yield from self._generate_batched(ids, held, n, max_new, sampling, cancel, embeddings, session, stop_soon, side,
                                              pin_session=pin_session)
        finally:
            if held["gen"] == self.gen and self.alive():
                try:
                    self._send(f"PFREE {held['handle']}")       # the engine drops the held prompt
                except EngineDied:
                    pass

    def _generate_batched(self, ids, held, n, max_new, sampling, cancel, embeddings, session, stop_soon, side=False,
                          pin_session=False):
        keys = self.sampling_keys(sampling or {})
        out: list[int] = []
        pending: list[int] = []
        left = int(max_new)
        extra: list[int] = []         # the tokens an earlier run of this request generated: the held prompt, then these
        meet, epoch = [], []          # per slot: the tokens of the prompt it covers, and the slot's epoch when it said so
        handle = held["handle"]

        def attach(match: bool = True) -> None:       # the control lines are held: the prompt on this engine, and what its slots cover of it
            nonlocal handle, meet, epoch
            if held["gen"] != self.gen:             # the engine restarted while this request waited: hold it again
                handle, _ = self._hold_prompt(ids, embeddings)
                held.update(handle=handle, gen=self.gen)
                meet, epoch = [], []
            if match and (not meet or epoch != self.slot_epoch):
                snap = list(self.slot_epoch)
                meet = self._meet(handle, self.gen)
                epoch = snap

        def gen_keys() -> str:      # a run that continues after tokens were generated tells the grammar where the prompt ends
            return keys + (f" gprompt={n}" if out and " grammar=" in keys and " gprompt=" not in keys else "")

        def can_yield() -> bool:
            return not embeddings or self.info.get("prefill_yield_media") == 1

        def size() -> int:
            return n + len(extra)

        def ref() -> str:           # where a GEN line has its ids
            return f"#{handle}" + ("+" + ",".join(str(int(t)) for t in extra) if extra else "")

        def meets() -> list[int]:   # what each slot still covers of the prompt: nothing once the slot changed
            return [m if e == self.slot_epoch[b] else 0 for b, (m, e) in enumerate(zip(meet, epoch))]

        def note(slot: int) -> None:     # the slot now holds a start of the prompt: its own run's tokens
            meet[slot], epoch[slot] = self.slot_held[slot], self.slot_epoch[slot]
        ok = yield from self._take_control(cancel, size())
        if not ok:
            return
        holding, born = True, self.gen                  # born: engine generation holding the control lines
        slot, slot_gen, gen0, reserved, reserved_gen = None, None, None, None, None
        solo_slot, run0, run_size, ctl_epoch = None, 0, 0, 0
        phase = "none"            # solo -> admit -> slot; "none" once the engine is done with it
        stop_sent = False
        place = self.admission.arrive()   # this request's place in the line for KV room
        yields, solo_again = (self.YIELDS_MAX if side else 0), 0     # a call in the side slot does not give way
        carry = [0, 0, 0]         # draft counts (accepted, offered) and windows of the runs before the current one
        first, last0 = [], self.last   # reused prefix of the first run; `last` before this request's first DONE
        self.read_ms = 0.0             # the prompt-read time of every run this request makes
        try:
            attach()
            while True:   # loops when a request alone in a slot returns to solo
                if not holding:
                    ok = yield from self._take_control(cancel, size())
                    if not ok:
                        return
                    holding, born = True, self.gen
                    attach()
                solo_slot = None
                with self.slot_cv:
                    # With slot 0 as the solo session, a solo run on another slot's state is only possible when the
                    # engine runs it there (solo_any_slot); else every conversation stays in its own slot (a solo run
                    # would copy its conversation into slot 0 over the one that slot holds) and a lone request is a
                    # batch of one.
                    any_slot = bool(self.info.get("solo_any_slot"))
                    # a continuous engine runs every request in a slot (a lone one's window is the solo window)
                    alone = not any(self.slot_busy) and self.waiting == 0 and (any_slot or not self.info.get("slot0_solo")) \
                        and not self.info.get("continuous")
                    if side and not any_slot:
                        alone = False                            # a call for the side slot never runs in the solo session
                    if alone and left > 1 and any_slot:
                        solo_slot = self._pick(meets(), size(), session, pin_session, side)   # the slot holding the longest start, else a free one
                        if solo_slot is None:
                            alone = False
                        else:
                            self.slot_busy[solo_slot] = True
                            self.claim_slot(solo_slot, session)
                            reserved, reserved_gen = solo_slot, self.gen
                if alone and left > 1:
                    if solo_slot is not None:
                        head = f"SGENI {solo_slot} {left}{gen_keys()} {embeddings}" if embeddings else \
                            f"SGEN {solo_slot} {left}{gen_keys()}"
                    else:
                        head = f"GENI {left}{gen_keys()} {embeddings}" if embeddings else f"GEN {left}{gen_keys()}"
                    self._send(f"{head} {ref()}")
                    run0, run_size, yield_sent = len(out), size(), False
                    if solo_slot is not None:
                        self._hold(solo_slot, 0)                # the run overwrites what the slot held
                    phase = "solo"
                    self._ctl_mode, self._ctl_result, self._yielded = "solo", None, None
                    self._ctl_erred = False
                    def others():       # a request waiting moves this one into a slot, if one can ever hold it
                        with self.slot_cv:
                            return self.waiting > 0
                    for x in self._control(cancel, pending.append, stop_when=others, stop_soon=stop_soon,
                                           prompt_len=size()):
                        while pending:
                            t = pending.pop(0)
                            out.append(t)
                            yield t
                        if x is None:                       # heartbeat
                            if (not yield_sent and not out and can_yield() and yields < self.YIELDS_MAX and
                                    self._shorter_waiting(size(), 2 if solo_slot is None else 1)):
                                if solo_slot is None:
                                    with self.slot_cv:      # slot the partial read will wait in
                                        reserved = self.pick_slot(meets(), size(), session, pin_session)
                                        if reserved is not None:
                                            self.slot_busy[reserved] = True
                                            self.claim_slot(reserved, session)
                                            reserved_gen = self.gen
                                if reserved is not None:    # (a solo run in a slot parks its read in that slot)
                                    self._send(f"BYIELD {reserved}")
                                    yield_sent = True
                            yield None
                    phase = "none"                          # DONE was read
                    self._note_first_reused(first, last0)
                    while pending:
                        t = pending.pop(0)
                        out.append(t)
                        yield t
                    if self._yielded is not None and reserved is not None and self._yielded[0] == reserved:
                        slot, slot_gen, reserved, reserved_gen = reserved, reserved_gen, None, None
                    elif reserved is not None:              # did not give way: release the slot
                        if self.gen == reserved_gen:
                            self._solo_kept(solo_slot, run_size, out[run0:], cancelled=cancel.is_set())
                            if solo_slot is not None:
                                note(solo_slot)
                            with self.slot_cv:
                                self.slot_busy[reserved] = False
                                self.slot_cv.notify_all()
                        reserved, reserved_gen = None, None
                    if slot is None:
                        finish = (self.last or {}).get("finish") if isinstance(self.last, dict) else None
                        left = int(max_new) - len(out)
                        soft = stop_soon is not None and stop_soon.is_set()
                        if cancel.is_set() or soft or left <= 0 or finish in ("stop", "length", "error") or (out and out[-1] in self.eos_ids()):
                            self._carry_run(carry, first, last0, True)
                            return
                        self._carry_run(carry, first, last0, False)
                        extra = list(out)                   # continues in a batch slot
                ticket = None
                if side:
                    with self.slot_cv:
                        self.side_queued += 1
                try:
                    while True:
                        if slot is None:
                            # prefer the slot holding this prompt's start, else the longest unused; a call for the side
                            # slot waits for its own slot alone, outside the conversations' admission order
                            refresh = False
                            with self.slot_cv:
                                while True:
                                    if any(not self.slot_busy[b] and self.slot_held[b] > 0
                                           and (b >= len(epoch) or epoch[b] != self.slot_epoch[b])
                                           for b in self.slot_order):
                                        refresh = True
                                        break
                                    # a request not yet entitled to ask for room holds no place in the slot line
                                    if side:
                                        pass
                                    elif self.admission.room_may_ask(place, self.slot_ends, not any(self.slot_busy)):
                                        if ticket is None:
                                            ticket = self.admission.join(session if pin_session else None)
                                    elif ticket is not None:
                                        self.admission.leave(ticket)
                                        ticket = None
                                    cur_meets = meets()
                                    slot = self._pick(cur_meets, size(), session, pin_session, side)
                                    if slot is not None and (side or ticket is not None):
                                        busy_sessions = {self.slot_owner[b] for b in self.slot_order
                                                         if self.slot_busy[b] and b in self.slot_owner}
                                        if side or self.admission.may_go(ticket, busy_sessions):
                                            self.slot_busy[slot] = True
                                            self.claim_slot(slot, session)
                                            slot_gen = self.gen
                                            if ticket is not None:
                                                self.admission.leave(ticket)
                                            ticket = None
                                            self.slot_cv.notify_all()
                                            break
                                    slot = None
                                    if holding:
                                        # never wait for a slot holding the control lines: a read that gave way
                                        # waits in its slot for them, and only its end frees that slot
                                        self.admitting = max(0, getattr(self, "admitting", 0) - 1)
                                        self.ctl.release()
                                        holding = False
                                        self.slot_cv.notify_all()
                                    self.slot_cv.wait(timeout=10.0)
                                    if cancel.is_set():
                                        return
                            if refresh:
                                if not holding:
                                    ok = yield from self._take_control(cancel, size())
                                    if not ok:
                                        return
                                    holding, born = True, self.gen
                                attach()
                                continue
                        if not holding:                         # waited for the slot: take the control lines again
                            ok = yield from self._take_control(cancel, size())
                            if not ok:
                                return
                            holding, born = True, self.gen
                            attach(match=slot_gen != born)
                            if slot_gen != born:                # engine restarted while waiting: re-pick on new gen
                                slot, slot_gen = None, None
                                self._yielded = None
                                continue
                        if self._yielded is not None:           # gave way: waiting requests go first
                            self._hold(slot, self._yielded[1])
                            note(slot)
                            self._yielded = None
                            yields += 1
                            self._release_control()
                            holding = False
                            with self.slot_cv:
                                ctl_epoch = self.ctl_epoch
                            ok = yield from self._take_control(cancel, size(), after_epoch=ctl_epoch)
                            if not ok:
                                return
                            holding, born = True, self.gen
                            attach(match=slot_gen != born)
                            if slot_gen != born:                # engine restarted while waiting: re-pick on new gen
                                slot, slot_gen = None, None
                                continue
                        slot_ctx = self.slot_context(slot)
                        room = slot_ctx - size() - SLOT_MARGIN
                        if left < 1 or room < 1:
                            if out or left < 1:
                                self._carry_run(carry, first, last0, True)
                                return
                            raise room_error(size(), slot_ctx)
                        left = min(left, room)                  # the slot's room
                        while not self.slot_q[slot].empty():
                            self.slot_q[slot].get_nowait()
                        with self.slot_cv:              # another request waits to be admitted: the engine waits for it
                            more = " more=1" if self.waiting > 0 else ""   # before its next round (BGEN more=1)
                        head = (f"BGENI {slot} {left}{gen_keys()}{more} {embeddings}" if embeddings
                                else f"BGEN {slot} {left}{gen_keys()}{more}")
                        self._send(f"{head} {ref()}")
                        self._hold(slot, 0)                     # admission overwrites the slot
                        phase = "admit"
                        self._ctl_mode, self._ctl_result, self._yielded = "batch", None, None
                        self._ctl_erred = False
                        asked = False

                        def ask_yield():    # a shorter request waits: the read gives way at its next chunk boundary
                            nonlocal asked
                            if (not asked and can_yield() and yields < self.YIELDS_MAX and
                                    self._shorter_waiting(size())):
                                self._send(f"BYIELD {slot}")
                                asked = True
                        for x in self._control(cancel, pending.append, idle=ask_yield, prompt_len=size()):
                            while pending:
                                t = pending.pop(0)
                                out.append(t)
                                yield t
                            if x is None:
                                ask_yield()
                                yield None
                        if self._ctl_result and self._ctl_result[0] == "wait":
                            # no KV room for it now: the slot goes back and the request asks again once a slot ends
                            phase = "none"
                            with self.slot_cv:
                                ends = self.slot_ends
                                self.admission.room_refused(place, ends)
                                self.slot_busy[slot] = False
                                self.slot_cv.notify_all()
                            slot, slot_gen = None, None
                            self._release_control()
                            holding = False
                            beat = time.monotonic()
                            while not cancel.is_set():
                                with self.slot_cv:
                                    if self.admission.room_may_ask(place, self.slot_ends, not any(self.slot_busy)):
                                        break
                                    self.slot_cv.wait(timeout=1.0)
                                if time.monotonic() - beat >= 10.0:
                                    beat = time.monotonic()
                                    yield None
                            if cancel.is_set():
                                return
                            if held["gen"] == self.gen:
                                # the engine holds a bounded number of prompts and newer requests' may have pushed this
                                # one out while it waited: it is held again before the request asks again
                                self._send(f"PFREE {handle}")
                                handle, _ = self._hold_prompt(ids, embeddings)
                                held["handle"] = handle
                            continue
                        self._note_first_reused(first, last0)
                        cont = bool(self._ctl_result and self._ctl_result[1])
                        phase = "slot" if cont else "none"
                        while pending:
                            t = pending.pop(0)
                            out.append(t)
                            yield t
                        if not cont and self._yielded is not None and self._yielded[0] == slot and not cancel.is_set():
                            continue                            # gave way: retry after the shorter request
                        break
                finally:
                    with self.slot_cv:
                        if ticket is not None:
                            self.admission.leave(ticket)
                        self.admission.room_leave(place)
                        if side:
                            self.side_queued -= 1
                        self.slot_cv.notify_all()
                self._release_control()
                holding = False
                if not cont:
                    self._carry_run(carry, first, last0, True)
                    return
                notok = bool(self._ctl_result and len(self._ctl_result) > 2 and self._ctl_result[2])
                gen0 = len(out) if notok else len(out) - 1  # the admission's token, if any; the slot feeds it first
                going_solo = False
                slot_lp: list = []                       # BP lines waiting for their BT line
                proc, q = self.proc, self.slot_q[slot]
                silence = float(self.silence_s or 0)
                heard = beat = time.monotonic()
                while True:
                    if not stop_sent and not going_solo and stop_soon is not None and stop_soon.is_set():
                        self._send(f"BSTOP {slot}")             # the windows under way still come, then BDONE
                        stop_sent = True
                    try:
                        last = max(heard, getattr(self, "batch_progress", 0.0))
                        wait = 0.5 if not silence else max(0.0, min(0.5, last + silence - time.monotonic()))
                        line = q.get(timeout=wait)
                    except queue.Empty:
                        if silence and time.monotonic() >= max(heard, getattr(self, "batch_progress", 0.0)) + silence:
                            phase = "none"
                            raise self._batch_timeout(proc, f"the engine stopped answering batch slot {slot}")
                        if cancel.is_set() and not stop_sent:
                            self._send(f"BSTOP {slot}")
                            stop_sent = True
                        if time.monotonic() - beat >= 10.0:
                            beat = time.monotonic()
                            yield None
                        continue
                    heard = beat = time.monotonic()
                    if line is None:
                        phase = "none"
                        raise self._died()
                    if line.startswith("BP "):                  # a kept pick's logprobs, ahead of its BT line
                        slot_lp.append(logprob_line(line.split()[2:]))
                        continue
                    if line.startswith("BT "):
                        self._count_window(len(line.split()) - 2)
                        lps, slot_lp[:] = list(slot_lp), []
                        for k, t in enumerate(int(x) for x in line.split()[2:]):   # a window's tokens for this slot, in order
                            t = logprob_token(t, lps[k] if k < len(lps) else None)
                            out.append(t)
                            if cancel.is_set():
                                if not stop_sent:
                                    self._send(f"BSTOP {slot}")
                                    stop_sent = True
                                continue
                            yield t
                        if not going_solo and not stop_sent and not cancel.is_set() and \
                                self._may_go_solo(int(max_new) - len(out), solo_again, embeddings):
                            self._send(f"BSTOP {slot}")         # alone now: continue solo
                            going_solo = True
                    elif line.startswith("BDONE "):
                        phase = "none"
                        f = line.split()
                        self._note_bdone(slot, f)
                        self._bdone_last(f)
                        # the slot holds the prompt and every token fed (all but the last)
                        self._hold(slot, size() + len(out) - gen0 - 1 if len(out) > gen0 else 0,
                                   cancelled=cancel.is_set())
                        note(slot)
                        again = (going_solo and f[3:4] == ["cancel"] and not cancel.is_set() and len(out) < int(max_new)
                                 and not (out and out[-1] in self.eos_ids())
                                 and not (stop_soon is not None and stop_soon.is_set()))
                        self._carry_run(carry, first, last0, not again)
                        if again:
                            # continue on the solo path
                            if self.gen == slot_gen:
                                self.slot_used[slot] = time.time()
                                with self.slot_cv:
                                    self.slot_busy[slot] = False
                                    self.slot_cv.notify_all()
                            slot, slot_gen, gen0 = None, None, None
                            extra, left = list(out), int(max_new) - len(out)
                            solo_again += 1
                            break
                        return
        finally:
            # consumer left early or errored: keep engine and server in step
            try:
                if phase in ("solo", "admit") and (self.gen != born or not self.alive()):
                    phase = "none"                      # engine gone: nothing to drain
                if phase in ("solo", "admit") and self._ctl_erred:
                    phase = "none"                      # it ended on the engine's ERR: no DONE to wait for
                drained = phase in ("solo", "admit")    # this run's DONE is read below
                if phase == "solo":
                    self._send("STOP")
                    self._drain_control("DONE", born=born)
                elif phase == "admit":
                    self._send("STOP")
                    line = self._drain_control(("BADM", "BWAIT"), born=born)
                    if line and line.startswith("BADM ") and line.split()[2:3] in (["1"], ["2"]):
                        phase = "slot"
                if drained and phase != "slot":
                    self._carry_run(carry, first, last0, True)     # a request that ran in earlier runs too
            except EngineDied:
                pass
            if holding:
                self._release_control()
            if reserved is not None and self.gen == reserved_gen:
                if reserved == solo_slot:
                    self._solo_kept(solo_slot, run_size, out[run0:], cancelled=cancel.is_set())
                with self.slot_cv:
                    self.slot_busy[reserved] = False
                    self.slot_cv.notify_all()
            if slot is not None and self.gen == slot_gen:
                self.slot_used[slot] = time.time()
                if phase == "slot":
                    self._hold(slot, 0)
                    f = self._release_slot_when_done(slot, size(), wait_s=self.BDONE_WAIT_S, cancel=cancel,
                                                     born=slot_gen)
                    if f is not None:
                        self._bdone_last(f)
                        self._carry_run(carry, first, last0, True)
                    elif isinstance(self.last, dict):
                        # the BDONE is still to come: the counts of the DONE before it are not this request's
                        for k in ("drafts_accepted", "drafts_offered", "windows"):
                            self.last.pop(k, None)
                        carry[:] = [0, 0, 0]
                else:
                    with self.slot_cv:
                        self.slot_busy[slot] = False
                        self.slot_cv.notify_all()

    def _hold(self, slot: int, count: int, *, cancelled: bool = False) -> None:
        """`slot` now holds `count` tokens (the epoch moves: what a prompt's held prefix said of it is stale)."""
        self.slot_held[slot] = max(0, int(count))
        self.slot_epoch[slot] += 1
        sc = getattr(self, "slot_cancelled", None)
        if sc is not None and slot < len(sc):
            sc[slot] = bool(cancelled)

    def _solo_kept(self, slot, run_size: int, gen: list[int], *, cancelled: bool = False) -> None:
        """A solo run in `slot` ended: the engine keeps its prompt (`run_size` tokens) and every token it fed (all but
        the last) there."""
        if slot is None:
            return
        self._hold(slot, run_size + len(gen) - 1 if gen else 0, cancelled=cancelled)
        self.slot_used[slot] = time.time()

    def _hold_prompt(self, ids, embeddings):
        """Hand the engine the prompt once: its text to tokenize, or its ids (a picture's request, a continued one).
        The engine answers at once, whatever it is doing. Returns (handle, tokens)."""
        with self.prompt_lock:                  # the answers come in the order the prompts were sent
            try:
                with self.wlock:
                    q, gen, proc = self.prompt_q, self.gen, self.proc
                    if isinstance(ids, PromptText):
                        body = ids.text
                        self.proc.stdin.write(f"PROMPT {len(body.encode('utf-8'))}{ids.header_words()}\n{body}")
                    else:
                        self.proc.stdin.write("PROMPTI" + (" img" if embeddings else "") + " " +
                                              ",".join(str(int(t)) for t in ids) + "\n")
                    self.proc.stdin.flush()
            except (OSError, AttributeError):
                raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})") from None
            silence = float(self.silence_s or 0)
            end = time.monotonic() + silence if silence else float("inf")
            while True:
                try:
                    line = q.get(timeout=max(0.0, min(1.0, end - time.monotonic())))
                    break
                except queue.Empty:
                    if self.gen != gen or not self.alive():
                        raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})") from None
                    if time.monotonic() >= end:
                        raise self._batch_timeout(proc, "the engine did not answer the held prompt") from None
        if line is None:
            raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})")
        f = line.split()
        if f[1:2] == ["ERR"]:
            err = line[len("PROMPT ERR "):].strip()
            raise request_err(err, ids.explain(err) if isinstance(ids, PromptText) else None)
        try:
            return int(f[1]), int(f[2])
        except (IndexError, ValueError):
            raise EngineError(f"the engine's reply to a prompt was not understood: {line}") from None

    def _meet(self, handle: int, born: int) -> list[int]:
        """Per slot, the tokens of the held prompt its idle conversation covers (the engine's matching); the caller
        holds the control lines. The engine's counts of what each idle slot holds also correct ours."""
        self._send(f"PMATCH {handle}")
        line = self._drain_control("PMATCH", born=born)
        if line is None:
            raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})")
        if line.startswith("ERR"):
            raise request_err(line[4:].strip())
        meet = [0] * self.batch
        try:
            for b, w in enumerate(line.split()[2:self.batch + 2]):
                match, held = (int(v) for v in w.split(":"))
                meet[b] = match
                if not self.slot_busy[b]:
                    self.slot_held[b] = held
        except ValueError:
            raise EngineError(f"the engine's reply to a prompt was not understood: {line}") from None
        return meet

    def queue_depth(self) -> int:
        """Requests waiting for the engine or a free slot."""
        with self.slot_cv:
            return self.waiting + len(self.admission) + self.side_queued

    def main_slots(self) -> list[int]:
        """The slots ordinary requests run in: every batch slot but the side slot."""
        return [b for b in range(self.batch) if b != self.side_slot]

    def slot_context(self, slot: int) -> int:
        """The tokens a prompt and its answer may take in `slot`."""
        if 0 <= slot < len(self.slot_ctx):
            return self.slot_ctx[slot]
        return int((getattr(self, "info", None) or {}).get("slot_context") or 0) or self.max_context

    def side_context(self) -> int:
        """The side slot's context; 0 when the engine has none."""
        return self.slot_context(self.side_slot) if self.side_slot is not None else 0

    def _route_side(self, ids, max_new: int, sampling: dict | None, clip: bool) -> tuple[bool, int]:
        """(whether a request asking for the side slot goes there, its max_new). It stays out of it, for the ordinary
        slots, when the engine has none or the prompt and the answer do not fit its context."""
        asked = (sampling or {}).get("cache_slot") == "side"
        room = self.side_context() - SLOT_MARGIN - len(ids)
        if not asked or self.side_slot is None or room < 1 or not (clip or max_new <= room):
            return False, max_new
        return True, min(max_new, room)

    def _pick(self, meet, size, session, pin_session, side):
        """pick_slot, naming the side slot only for a side call (a caller of pick_slot passes four arguments)."""
        return self.pick_slot(meet, size, session, pin_session, side=True) if side else self.pick_slot(meet, size, session, pin_session)

    def pick_slot(self, meet: list[int], size: int, session: str | None = None, pin_session: bool = False,
                  side: bool = False) -> int | None:
        """A free slot for a prompt of `size` tokens (caller holds slot_cv; `meet`: the tokens of it each slot's idle
        conversation covers, as the engine matched them): one of this session's own slots whose conversation this
        prompt continues first (the longest held prefix - a conversation stays where its K/V sits), then an unowned
        slot (the longest held prefix, else an empty one, then the least recently used), then the session's other
        own slot, and only then another session's: that owner lost its conversation.  None when none is free.
        With `pin_session` (per-request `x-session-conversations: 1`), the session stays on its own slot: waits if
        that slot is busy and reuses it on a new conversation rather than taking an unowned slot.
        A prompt continues a slot's conversation only when it covers everything that slot holds: one that shares a
        head with a longer idle conversation saves a few tokens and would cost that conversation its K/V.
        With `side`, only the side slot, which no other request takes.
        Read-only: `claim_slot` records the choice."""
        if side:
            return self.side_slot if self.side_slot is not None and not self.slot_busy[self.side_slot] else None
        if pin_session and session is not None:
            if any(self.slot_busy[b] and self.slot_owner.get(b) == session for b in self.slot_order):
                return None
        free = [b for b in self.slot_order if not self.slot_busy[b] and b != self.side_slot]
        if not free:
            return None

        cancelled = getattr(self, "slot_cancelled", None)

        def is_cancelled(b):
            return bool(cancelled and b < len(cancelled) and cancelled[b])

        def held_prefix(b):
            # all of what the slot holds, or nothing: a prompt that shares a head with a longer idle conversation would
            # read a few tokens less and cost that conversation its K/V, so the slot holding nothing goes first
            m = meet[b]
            return m if 0 < m < size and m >= self.slot_held[b] else 0

        def shared_head(b):
            # a start the prompt shares with a slot's idle conversation without continuing all of it (a system prompt
            # both start with, or a cancelled turn's checkpoint after the client drops the aborted reply)
            m = meet[b]
            return m if 0 < m < size and (m >= SHARED_HEAD_MIN or is_cancelled(b)) else 0

        def best(pool: list[int]) -> int:
            top = max(pool, key=held_prefix)
            if held_prefix(top) > 0:
                return top
            head = max(pool, key=lambda b: (shared_head(b), is_cancelled(b), -self.slot_used[b]))
            if shared_head(head) > 0:
                return head
            return min(pool, key=lambda b: (self.slot_held[b] > 0, self.slot_used[b]))

        mine = [b for b in free if session is not None and self.slot_owner.get(b) == session]
        if mine:
            top = best(mine)
            if pin_session or held_prefix(top) > 0 or (is_cancelled(top) and shared_head(top) > 0) or self.slot_held[top] == 0:
                return top
        unowned = [b for b in free if b not in self.slot_owner]   # slot_owner is keyed by slot
        if unowned:
            return best(unowned)
        return best(mine or free)

    def claim_slot(self, slot: int, session: str | None) -> None:
        """Bind `slot` to `session` (caller holds slot_cv), dropping whoever held it: one slot, one owner.  A session
        keeps every slot it took: its agents' conversations may run in several at once."""
        self.slot_thread[slot] = threading.get_ident()
        if session is None:
            return
        self.slot_owner[slot] = session

    def slot_view(self) -> list[dict]:
        """Per batch slot: the thread whose request runs in it (None when idle) and the tokens it holds for the
        next turn."""
        if not self.batch:
            return []
        with self.slot_cv:
            return [{"owner": self.slot_thread[b] if self.slot_busy[b] else None, "held": self.slot_held[b]}
                    for b in range(self.batch)]

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None, stop_soon=None,
                 pin_session=False):
        """Yield token ids, and None as a 10 s heartbeat while the engine is quiet. An early-leaving consumer or
        `cancel` makes the engine STOP. `stop_soon` (an Event), once set, makes it STOP too, but the tokens of the
        windows already under way still come and the generator ends at the DONE: the engine holds exactly the prompt
        and every token yielded but the last, so a next request that extends them reads only its new tokens."""
        fallback = getattr(embeddings, "legacy_path", None)
        if fallback is None:
            yield from self._generate_once(ids, max_new, sampling, cancel, embeddings, session, stop_soon, pin_session)
            return
        emitted = False
        try:
            for token in self._generate_once(ids, max_new, sampling, cancel, embeddings, session, stop_soon, pin_session):
                emitted |= token is not None
                yield token
        except EngineError as e:
            if emitted or str(e) != "media cache miss":
                raise
            if not cancel.is_set():
                yield from self._generate_once(ids, max_new, sampling, cancel, fallback(), session, stop_soon, pin_session)

    def _generate_once(self, ids, max_new, sampling, cancel, embeddings, session, stop_soon, pin_session):
        if not self.alive():
            raise EngineDied("the engine is unavailable; this request was not sent")
        text = ids if isinstance(ids, PromptText) else None
        if text is not None and (embeddings or not self.info.get("text_prompt")):
            ids, max_new = text.resolve(int(max_new), self.max_context)    # this engine takes ids
            text = None
        if getattr(self, "batch", 0):
            side = (sampling or {}).get("cache_slot") == "side" and self.side_slot is not None
            if side:
                asked, clip = text, bool(text is not None and text.clip)
                if isinstance(ids, PromptText):     # the side slot's room is checked on the prompt's tokens
                    ids, max_new = ids.resolve(int(max_new), self.max_context)
                side, max_new = self._route_side(ids, int(max_new), sampling, clip)
                if side and asked is not None:
                    asked.set_counted(len(ids), max_new)
            yield from self.generate_batched(ids, max_new, sampling, cancel, embeddings, session, stop_soon, side=side,
                                             pin_session=pin_session)
            return
        self.progress = None
        self._reset_read()
        self.prefill_tok_s_mean = None
        head = f"GENI {int(max_new)}{self.sampling_keys(sampling or {})} {embeddings}" if embeddings else \
            f"GEN {int(max_new)}{self.sampling_keys(sampling or {})}"
        try:
            if text is not None:
                body = text.text
                clip = " clip=1" if text.clip else ""
                self.proc.stdin.write(f"GENT {int(max_new)}{self.sampling_keys(sampling or {})}{clip} "
                                      f"{len(body.encode('utf-8'))}{text.header_words()}\n{body}")
            else:
                self.proc.stdin.write(f"{head} {','.join(str(int(t)) for t in ids)}\n")
            self.proc.stdin.flush()
        except OSError:                                  # the pipe is gone: the engine died
            raise self._died() from None
        done = False
        # silence allowance: silence_s plus the first chunk's read time; each PP line resets it to its chunk's time
        silence = float(self.silence_s or 0)
        allow = silence + min(len(ids), PP_CHUNK_MAX) / PP_FLOOR_TOK_S if silence > 0 else 0.0
        heard, read_to = time.monotonic(), 0
        beat = heard
        soft_sent = False
        lp = None                                         # the P line of the next T line (logprobs)
        detach_cancel = _attach_wake(cancel, self.lines)
        detach_stop = _attach_wake(stop_soon, self.lines)
        try:
            while True:
                if not soft_sent and stop_soon is not None and stop_soon.is_set():
                    if not self.can_stop:
                        return                            # an engine that cannot stop early: STOP and drain below
                    try:
                        self.proc.stdin.write("STOP\n")
                        self.proc.stdin.flush()
                    except OSError:
                        pass
                    soft_sent = True
                if cancel.is_set():
                    return
                wait = 10.0
                if allow > 0:
                    wait = min(wait, allow - (time.monotonic() - heard))
                    if wait <= 0:
                        done = True                       # nothing is listening: no STOP, no drain
                        raise self._silent(f"the engine said nothing for {time.monotonic() - heard:.0f} s during "
                                           "the request")
                try:
                    line = self.lines.get(timeout=min(wait, 0.5))     # polls plain Event; WakeEvent wakes at once
                except queue.Empty:
                    if cancel.is_set():
                        return
                    if allow > 0 and time.monotonic() - heard >= allow:
                        continue                          # enforce the expired deadline before another heartbeat
                    if time.monotonic() - beat >= 10.0:
                        beat = time.monotonic()
                        yield None                        # 10 s heartbeat
                    continue
                if line is _WAKE:
                    continue
                if line is None:
                    done = True
                    raise self._died()
                heard = time.monotonic()                  # any line counts as output
                beat = heard
                if line.startswith("P "):
                    lp = logprob_line(line.split()[1:])
                    continue
                if line.startswith("T "):
                    allow = silence
                    if cancel.is_set():
                        return
                    yield logprob_token(int(line[2:]), lp)
                    lp = None
                elif line.startswith("PT ") and text is not None:   # the engine tokenized the text
                    f = line.split()
                    if len(f) >= 3 and f[1].isdigit() and f[2].lstrip("-").isdigit():
                        text.set_counted(int(f[1]), int(f[2]))
                        allow = silence + min(int(f[1]), PP_CHUNK_MAX) / PP_FLOOR_TOK_S if silence > 0 else 0.0
                    yield None
                elif line.startswith("PP "):
                    f = line.split()
                    if len(f) >= 3 and f[1].isdigit() and f[2].isdigit():
                        self._note_read(f)
                        self.prefill_tok_s_mean = float(f[4]) if len(f) >= 5 else None
                        rate, chunk = self.prefill_tok_s_mean or 0.0, int(f[1]) - read_to
                        read_to = int(f[1])
                        if silence > 0 and rate > 0 and chunk > 0:   # the next chunk, as long as this one
                            allow = max(silence, PP_SLACK * chunk / rate)
                    if cancel.is_set():
                        return
                    yield None                            # PP lines reset the 10 s wait, so heartbeat here
                elif line.startswith("PL "):              # live progress inside a chunk: only the display moves
                    self._note_live(line)
                    if cancel.is_set():
                        return
                    yield None
                elif line.startswith("RESUME "):          # reused tokens: the first chunk starts after them
                    self._note_resume(line)
                    try:
                        read_to = int(line.split()[1])
                    except (IndexError, ValueError):
                        pass
                elif line.startswith("DONE"):
                    self._parse_done(line)
                    done = True
                    return
                elif line.startswith("ERR"):
                    done = True
                    err = line[4:].strip()
                    raise request_err(err, text.explain(err) if text is not None else None)
        finally:
            detach_cancel()
            detach_stop()
            if not done:                                  # consumer left early: STOP and drain to DONE
                if self.can_stop:
                    try:
                        self.proc.stdin.write("STOP\n")
                        self.proc.stdin.flush()
                    except OSError:
                        pass
                # never wait untimed: this holds the request FIFO. With STOP the whole drain gets the current
                # allowance; without it the engine runs to max_new, so each line only has to come in time.
                heard = time.monotonic()
                while True:
                    left = allow - (time.monotonic() - heard) if allow > 0 else None
                    try:
                        if left is not None and left <= 0:
                            raise queue.Empty
                        line = self.lines.get(timeout=left)
                    except queue.Empty:
                        raise self._silent("the engine did not finish the request after it was stopped (STOP) "
                                           f"within {allow:.0f} s") from None
                    if line is _WAKE:
                        continue
                    if line is None or line.startswith("ERR"):
                        break
                    if line.startswith("DONE"):
                        self._parse_done(line)
                        break
                    if not self.can_stop:
                        heard = time.monotonic()

    def _silent(self, what: str) -> EngineSilent:
        """Kill an engine that lost step with the server so the next request restarts it."""
        self._mark_silent()
        self._kill_silent(self.proc)
        return EngineSilent(f"{what}; the server ended the engine")

    def _mark_silent(self) -> None:
        self.silent_note = "the engine and the server lost step (engine_silence_s, 0 = wait forever)"
        self.ended = True                               # the next request restarts it

    @staticmethod
    def _kill_silent(proc) -> None:
        try:
            proc.kill()
            proc.wait(timeout=20)                       # restart()/close() handles one still exiting
        except (OSError, AttributeError, subprocess.TimeoutExpired):
            pass

    def reap(self) -> None:
        """Close the child of an engine that already ended (a retirement, a stall, a crash): it may still be
        releasing GPU/RAM, and the load path's free-VRAM check would otherwise blame another program and
        keep rejecting the restart that cleans it up. The child is kept for death_note: close() clears
        self.proc, which would turn a crash's exit status into "no exit status"."""
        if getattr(self, "proc", None) is not None and not self.alive():
            self._reaped = self.proc                     # its returncode survives the close
            self.close()   # EngineStuck here means it is genuinely still exiting: the honest answer

    def close(self):
        """End the engine: QUIT, then terminate, then kill, 20 s each; EngineStuck if it still runs."""
        if self.proc is None:
            return
        with self.sleep_lock:                        # a sleep in progress ends first
            if self.asleep:                          # its GPU state back first: QUIT runs CUDA calls
                self.asleep = False
                if suspend.resume(self.proc.pid) is not None:   # it cannot run, so QUIT would never be answered
                    try:
                        self.proc.kill()
                        self.proc.wait(timeout=20)
                    except (OSError, subprocess.TimeoutExpired):
                        pass
        exited = self.proc.poll() is not None
        try:
            if not exited:
                try:
                    self.proc.stdin.write("QUIT\n")
                    self.proc.stdin.flush()
                    self.proc.stdin.close()  # the engine must see EOF before shutdown
                    self.proc.wait(timeout=self.quit_s)
                except (OSError, ValueError, subprocess.TimeoutExpired):
                    try:
                        self.proc.terminate()
                    except OSError:
                        # On Windows, TerminateProcess raises PermissionError (WinError 5) when a child is already
                        # stuck in ExitProcess (STATUS_PROCESS_IS_TERMINATING) or exited concurrently; still wait.
                        pass
                    self.proc.wait(timeout=20)
        except (subprocess.TimeoutExpired, OSError):
            try:
                self.proc.kill()
            except OSError:
                pass
            try:
                self.proc.wait(timeout=20)
            except (subprocess.TimeoutExpired, OSError):
                pass
        finally:
            if self.proc is not None and not exited:
                exited = self.proc.poll() is not None
            if exited:
                if self.pump is not None:
                    self.pump.join(timeout=2)
                if self.err_pump is not None:
                    self.err_pump.join(timeout=2)
                pump_alive = self.pump is not None and self.pump.is_alive()
                err_alive = self.err_pump is not None and self.err_pump.is_alive()
                streams = [self.proc.stdin]
                if not pump_alive:
                    streams.append(self.proc.stdout)
                if not err_alive:
                    streams.append(getattr(self.proc, "stderr", None))
                if self.log not in (None, subprocess.DEVNULL) and not pump_alive and not err_alive:
                    streams.append(self.log)
                for stream in streams:
                    if stream is not None and hasattr(stream, "close"):
                        try:
                            stream.close()              # buffered data may flush after exit
                        except (OSError, ValueError):
                            pass
                self.log = None
                with self.slot_cv:
                    self.proc = None
                    self.ended = True
                self.progress, self.last, self.conversation, self.conversation_totals = None, {}, {}, None
        if not exited and self.proc is not None:
            raise EngineStuck("the engine is still releasing GPU/RAM; retry unloading after it exits")
