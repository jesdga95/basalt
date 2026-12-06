"""GPU integration: --ram-budget-mib on, end to end -- the two serve-level behaviors that never ran on real hardware.

The memory-budget feature (`--vram-budget-mib`, `--ram-budget-mib`) adds `--ram-budget-mib`, which flips the
engine's RAM planning from "the machine's free RAM" to "budget minus what the engine already holds"
(`platform::ram_budget()`), and puts the load watchdog's 1 GiB floor on the budget's remaining while serving
(docs/running.md).  Its plan's "Tests Needed" lists one serve-level behavior for it -- "serve start with
`--ram-budget-mib`: guard sheds at `budget - reserve`; a load past the budget stops via the watchdog" -- and
the RAM side had unit + parse-refusal coverage but no serve-level test, an asymmetric gap against the VRAM
side's test_vram_budget_integration.py.  This test does the two deterministic halves on real hardware:

    1. A load past the budget stops via the watchdog: start `bin/basalt serve --model FILE
       --ram-budget-mib 4096` on an idle machine (4 GiB sits above the engine's baseline RSS, so the load
       actually starts and the engine announces the budget, but below any real model's RAM footprint --
       weights, the resident copy, CUDA state, the expert tiers -- so the load exhausts it).  The watchdog,
       which serve mode starts with its 1 GiB floor on the budget's remaining (src/program/startup.cpp:173,
       src/program/serve/runtime.cpp), then halts the engine mid-load with
       `basalt error: RAM ran out loading (N MiB left in the RAM budget); raise --ram-budget-mib`
       (src/platform/memory.cpp::ram_exhausted_message's budget branch) and exit code 1.  The test asserts
       the engine announced the budget at start ("RAM budget: 4096 MiB for the engine",
       src/program/generate/configure.cpp) and that its log carries the watchdog's budget line with the
       raise direction.
    2. A budget that fits reaches ready: start the same server with `--ram-budget-mib` at 90% of the
       machine's RAM (90% of the machine's RAM can never exceed it, so the engine's over-machine RAM refusal
       cannot fire, and the headroom leaves room for the model beside the reserve margin -- the same trick as
       test_vram_budget_integration.py's 90%-of-free-VRAM), wait for the engine to reach its ready/loaded
       state (poll GET /health until "loaded": true; the server's own READY deadline is 15 minutes,
       serve/engine/process.py ENGINE_READY_S), and assert the engine announced its budget at start.

What this test deliberately does not drive is the guard-shed half ("guard sheds at budget - reserve"): the
RAM guard watches the engine's OWN RSS (guarded_ram_room = budget - own), and no external test can inflate
that safely -- the parking-refusal consequence (Runtime::capture_admit's conversation admission, whose
budget branch and refusal text are asserted in tests/core/conversation_memory_test.cpp) and the
request-stop consequence (ram_stop_message's budget branch, pinned by tests/platform/memory_test.cpp's
"ram stop (budget on, engine grew)") are the guard's two serve-level effects, and both are covered at the
pure-function level where they can be asserted exactly.  There is also no off-mode control run here: it
would mean a second full model load to re-execute the host-RAM semantics that shipped with the RAM feature
itself, while the budget path is the one that never ran.

Run it where the CI runner has an NVIDIA RTX Pro 6000 (Blackwell sm_120, 96 GB) and a built bin/basalt;
everywhere else it skips cleanly (no built engine, no visible CUDA GPU -- probed with `nvidia-smi -L` --
or no model file).  The model to load comes from BASALT_TEST_MODEL, or, when unset, the newest *.basalt
file under $HOME/models (the documented default location).  Any model file works here: unlike the VRAM
test there is no architecture gate, because neither behavior depends on ExpertTier.

The machine must be idle: no other program may use the GPU (or much of the RAM) -- the watchdog test's
budget is small, but a neighbor's RAM use would change when the budget exhausts, and the ready test's
90% budget assumes the machine's RAM is the constraint, not a neighbor.
"""
from __future__ import annotations

import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # the repo root, so `serve` imports stand-alone

ROOT = Path(__file__).resolve().parents[2]

SMALL_BUDGET_MIB = 4096     # above the engine's baseline RSS (the load starts), below any real model's RAM footprint (it exhausts)
LOAD_WAIT_S = 15 * 60       # the server's own READY deadline (ENGINE_READY_S, serve/engine/process.py): longer means nothing
WATCH_STOP_WAIT_S = 10 * 60  # how long the budget's exhaustion may take to reach the watchdog's stop
TOTAL_DEADLINE_S = 40 * 60   # the hard deadline over the whole test
STOP_WAIT_S = 60            # how long SIGTERM's graceful stop (the engine's QUIT) may take
MIN_READY_BUDGET_MIB = 16384  # below this, the 90%-of-machine-RAM budget is too small to trust for a model load


def free_port() -> int:
    """A TCP port nothing is using, from the OS's point of view."""
    s = socket.socket()
    try:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]
    finally:
        s.close()


def cuda_visible() -> bool:
    """Whether a CUDA GPU is visible here: nvidia-smi lists at least one card."""
    try:
        r = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return False
    return r.returncode == 0 and bool(re.search(r"^GPU \d+:", r.stdout, re.MULTILINE))


def machine_ram_mib() -> int | None:
    """The machine's total RAM in MiB from /proc/meminfo's MemTotal; None where unreadable (Linux only)."""
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) // 1024   # kB -> MiB
    except (OSError, ValueError):
        return None
    return None


def model_file() -> Path | None:
    """The model to load: BASALT_TEST_MODEL, or the newest *.basalt under $HOME/models when unset."""
    given = os.environ.get("BASALT_TEST_MODEL", "").strip()
    if given:
        p = Path(given).expanduser()
        return p if p.is_file() else None
    default = Path.home() / "models"
    if not default.is_dir():
        return None
    files = sorted(default.glob("*.basalt"), key=lambda p: p.stat().st_mtime, reverse=True)
    return files[0] if files else None


class RamBudgetServe(unittest.TestCase):
    """Two real-hardware runs: the budget that the load exhausts (watchdog stop) and the one that fits (ready)."""

    # ---- process plumbing (mirrors test_vram_budget_integration.py) ------------------

    def _pump_lines(self, proc, stop: threading.Event) -> None:
        for line in proc.stdout:
            with self._lines_lock:
                self._lines.append(line)
            if stop.is_set():
                break

    def _server_output(self) -> str:
        with self._lines_lock:
            return "".join(self._lines)

    def _engine_log_path(self, proc, deadline: float) -> Path:
        """The engine's log file, from the server's own line: `[server] engine log: <path>`."""
        wait_until = time.time() + min(300.0, max(1.0, deadline - time.time()))
        while time.time() < wait_until:
            if proc.poll() is not None and not re.search(r"\[server\] engine log: (\S+)", self._server_output()):
                # the server ended before naming its log: that is the failure the test reports, not a wait
                break
            m = re.search(r"\[server\] engine log: (\S+)", self._server_output())
            if m:
                p = Path(m.group(1))
                for _ in range(30):                          # the engine creates it when it starts
                    if p.is_file():
                        return p
                    time.sleep(1)
            time.sleep(1)
        self.fail("the server never said where its engine log is; its output:\n" + self._server_output())

    def _wait_loaded(self, proc, port: int, deadline: float) -> None:
        """Poll GET /health until the engine has reached READY ("loaded": true)."""
        while time.time() < deadline:
            if proc.poll() is not None:
                self._fail_died(proc)
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=60) as resp:
                    status, body = resp.status, json.loads(resp.read().decode() or "{}")
            except (urllib.error.URLError, OSError, ValueError):
                time.sleep(2)                                # the server is not listening yet
                continue
            if status == 200 and body.get("loaded") is True:
                return
            time.sleep(2)
        self.fail(f"the engine did not reach its ready state within {LOAD_WAIT_S // 60} minutes; "
                  "the last server lines:\n" + self._server_output()[-2000:])

    def _fail_died(self, proc) -> None:
        """The server process ended; fail with what it said and whatever its engine log holds."""
        output = self._server_output()
        try:
            m = re.search(r"\[server\] engine log: (\S+)", output)
            if m and Path(m.group(1)).is_file():
                tail = Path(m.group(1)).read_text(encoding="utf-8", errors="replace")[-4000:]
                output += "\n-- the engine log's last lines --\n" + tail
        except OSError:
            pass
        self.fail(f"the server ended (exit code {proc.returncode}) before the test finished; its output:\n{output}")

    def _stop_server(self, proc, stop: threading.Event) -> None:
        """End the server and its engine, however the test finished: SIGTERM (the server's own graceful
        path -- QUIT to the engine), then SIGKILL.  There is no HTTP stop endpoint: SIGTERM is how a
        container stop ends the server (serve/server.py)."""
        try:
            proc.send_signal(signal.SIGTERM)
        except OSError:
            pass                                             # the server is already gone
        deadline = time.time() + STOP_WAIT_S
        while proc.poll() is None and time.time() < deadline:
            time.sleep(1)
        if proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                pass
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
        stop.set()
        # the engine child ends with the server on every platform (Linux: PR_SET_PDEATHSIG, Windows: the
        # job object), so no stray basalt process outlives this

    def _start(self, extra_flags: list[str]) -> tuple[subprocess.Popen, threading.Event]:
        """Start the server with the given engine flags; return (process, stop-event-with-its-pump-thread)."""
        engine_bin = ROOT / "bin" / "basalt"
        model = model_file()
        port = free_port()
        self._lines, self._lines_lock = [], threading.Lock()
        # --gpu 0 pins the engine's primary card to the card nvidia-smi numbers 0 (the server numbers cards
        # as nvidia-smi does)
        cmd = [str(engine_bin), "serve", "--model", str(model), *extra_flags,
               "--gpu", "0", "--host", "127.0.0.1", "--port", str(port)]
        proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace")
        stop = threading.Event()
        threading.Thread(target=self._pump_lines, args=(proc, stop), daemon=True).start()
        self.addCleanup(self._stop_server, proc, stop)
        return proc, stop

    # ---- the tests --------------------------------------------------------------------

    def test_a_load_past_the_budget_stops_via_the_watchdog(self):
        engine_bin = ROOT / "bin" / "basalt"
        if not engine_bin.is_file():
            self.skipTest("no built bin/basalt")
        if not cuda_visible():
            self.skipTest("no visible CUDA GPU (nvidia-smi -L lists no card): the test needs a real card, "
                          "e.g. the CI runner's RTX Pro 6000")
        if model_file() is None:
            self.skipTest("no model file: set BASALT_TEST_MODEL or put a model under $HOME/models")

        proc, _stop = self._start(["--ram-budget-mib", str(SMALL_BUDGET_MIB)])
        started_at = time.time()
        total_deadline = started_at + TOTAL_DEADLINE_S
        log_path = self._engine_log_path(proc, total_deadline)

        # Poll the engine log for the watchdog's budget line: `RAM ran out loading (N MiB left in the RAM
        # budget); raise --ram-budget-mib` -- its budget branch (src/platform/memory.cpp::ram_exhausted_message),
        # written right before the engine's _exit(1).  The watchdog reads every 100 ms, so once the load's
        # RSS crosses budget - 1 GiB the stop is within a tick.
        stop_line = ""
        deadline = min(started_at + WATCH_STOP_WAIT_S, total_deadline)
        while time.time() < deadline:
            log_text = log_path.read_text(encoding="utf-8", errors="replace")
            m = re.search(r"RAM ran out loading \((\d+) MiB left in the RAM budget\); raise --ram-budget-mib",
                          log_text)
            if m:
                stop_line = m.group(0)
                break
            if proc.poll() is not None and "RAM ran out loading" not in log_text:
                # the server ended before the budget exhausted: the load died for another reason
                self.fail("the server ended before the budget's exhaustion reached the watchdog; "
                          "its output:\n" + self._server_output()
                          + "\n-- the engine log's last lines --\n" + log_text[-4000:])
            time.sleep(2)
        if not stop_line:
            log_text = log_path.read_text(encoding="utf-8", errors="replace")
            self.fail(f"the watchdog never stopped the load within {WATCH_STOP_WAIT_S // 60} minutes; "
                      "the engine log's last lines:\n" + log_text[-4000:])

        # the announcement proves the flag reached the engine's budget path, not just serve's plumbing
        log_text = log_path.read_text(encoding="utf-8", errors="replace")
        self.assertIn(f"RAM budget: {SMALL_BUDGET_MIB} MiB for the engine", log_text,
                      "the engine did not announce its RAM budget at start; its log:\n" + log_text[-4000:])
        self.assertLessEqual(int(re.search(r"\((\d+) MiB left", stop_line).group(1)), SMALL_BUDGET_MIB,
                             f"the watchdog's remaining reading should sit inside the budget: {stop_line!r}")

    def test_a_budget_that_fits_reaches_ready(self):
        engine_bin = ROOT / "bin" / "basalt"
        if not engine_bin.is_file():
            self.skipTest("no built bin/basalt")
        if not cuda_visible():
            self.skipTest("no visible CUDA GPU (nvidia-smi -L lists no card): the test needs a real card, "
                          "e.g. the CI runner's RTX Pro 6000")
        if model_file() is None:
            self.skipTest("no model file: set BASALT_TEST_MODEL or put a model under $HOME/models")
        machine = machine_ram_mib()
        if machine is None:
            self.skipTest("cannot read the machine's RAM (/proc/meminfo): the 90% budget cannot be computed")
        budget = int(machine * 0.9)
        if budget < MIN_READY_BUDGET_MIB:
            self.skipTest(f"the machine's 90% RAM budget is only {budget} MiB: too small for a model load")

        port = free_port()
        proc, _stop = self._start(["--ram-budget-mib", str(budget)])
        started_at = time.time()
        total_deadline = started_at + TOTAL_DEADLINE_S
        log_path = self._engine_log_path(proc, total_deadline)

        # the engine reaches its ready/loaded state with the budget on (poll; the server's own READY deadline
        # is 15 minutes)
        self._wait_loaded(proc, port, min(started_at + LOAD_WAIT_S, total_deadline))
        ready_line = next((l for l in self._server_output().splitlines() if l.startswith("[server] ready")), "")
        self.assertIn(f"127.0.0.1:{port}/v1", ready_line,
                      "the server never announced its ready URL; its output:\n" + self._server_output()[-2000:])

        # the engine announced the budget at start, with the reserve inside it
        log_text = log_path.read_text(encoding="utf-8", errors="replace")
        self.assertIn(f"RAM budget: {budget} MiB for the engine", log_text,
                      "the engine did not announce its RAM budget at start; its log:\n" + log_text[-4000:])


if __name__ == "__main__":
    unittest.main()
