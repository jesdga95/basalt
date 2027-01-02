"""serve/engine/lifeline.py: the engine ends with the server, however the server ends."""
import ctypes
import json
import os
import signal
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from serve import config
from serve.engine import lifeline, vision

ROOT = Path(__file__).resolve().parents[2]

SERVER = textwrap.dedent("""
    import json, os, subprocess, sys, threading, time
    sys.path.insert(0, {root!r})
    from serve.engine import lifeline
    sleeper = [sys.executable, "-c", "import time; time.sleep(600)"]
    box = []
    if sys.argv[1] == "thread":                 # started on a request thread that ends at once
        t = threading.Thread(target=lambda: box.append(lifeline.popen(sleeper)))
        t.start(); t.join()
    else:
        box.append(lifeline.popen(sleeper))
    print(json.dumps({{"server": os.getpid(), "child": box[0].pid, "group": os.getpgid(box[0].pid),
                       "server_group": os.getpgid(0)}}), flush=True)
    time.sleep(600)
""")


# A server with a hidden console of its own: it ends that console's host, then starts a child both ways.
ORPHAN = textwrap.dedent("""
    import ctypes, json, subprocess, sys
    from ctypes import wintypes
    sys.path.insert(0, {root!r})
    from serve.engine import lifeline
    k32, ntdll = ctypes.WinDLL("kernel32"), ctypes.WinDLL("ntdll")
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.TerminateProcess.argtypes = (wintypes.HANDLE, wintypes.UINT)
    k32.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    k32.SetErrorMode(3)    # no error dialog for the child that dies in its start-up
    child = ["cmd.exe", "/c", "exit 7"]
    before = lifeline.console_flags()
    host = ctypes.c_size_t()
    ntdll.NtQueryInformationProcess(wintypes.HANDLE(-1), 49, ctypes.byref(host), ctypes.sizeof(host), None)
    handle = k32.OpenProcess(0x100001, False, host.value & ~3)
    k32.TerminateProcess(handle, 1)
    k32.WaitForSingleObject(handle, 5000)
    joined = subprocess.run(child, creationflags=lifeline.NEW_PROCESS_GROUP, timeout=30).returncode & 0xFFFFFFFF
    print(json.dumps({{"before": before, "joined": joined, "started": lifeline.popen(child).wait(30)}}))
""")


@unittest.skipUnless(lifeline.WINDOWS, "Windows console")
class LostConsole(unittest.TestCase):
    def test_a_child_starts_after_the_console_host_is_gone(self):
        run = subprocess.run([sys.executable, "-c", ORPHAN.format(root=str(ROOT))], capture_output=True, text=True,
                             stdin=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW, timeout=60)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(json.loads(run.stdout), {"before": 0, "joined": 0xC0000142, "started": 7})


class Reap(unittest.TestCase):
    def test_reap_ends_a_child_that_ignores_terminate(self):
        stubborn = [sys.executable, "-c", "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(600)"]
        child = lifeline.popen(stubborn)
        time.sleep(0.5)
        self.assertGreaterEqual(lifeline.reap(grace=1.0), 1)
        self.assertIsNotNone(child.poll())
        self.assertEqual(lifeline.reap(grace=1.0), 0)


class Flags(unittest.TestCase):
    """What the Popen gets on each platform, without starting anything."""

    def test_windows_gets_a_process_group_and_a_job(self):
        with mock.patch.object(lifeline, "WINDOWS", True), mock.patch.object(lifeline, "_contain") as contain, \
                mock.patch.object(lifeline, "console_flags", return_value=0), \
                mock.patch.object(subprocess, "Popen") as popen:
            lifeline.popen(["x"], creationflags=0x8)
        self.assertEqual(popen.call_args.kwargs["creationflags"], 0x8 | lifeline.NEW_PROCESS_GROUP)
        self.assertNotIn("preexec_fn", popen.call_args.kwargs)
        contain.assert_called_once_with(popen.return_value)

    def test_windows_hides_the_child_only_without_a_live_console(self):
        for code_page, hidden in ((437, 0), (0, 0x08000000)):           # CREATE_NO_WINDOW
            with self.subTest(code_page=code_page), mock.patch.object(lifeline, "WINDOWS", True), \
                    mock.patch.object(ctypes, "WinDLL", create=True) as dll, mock.patch.object(lifeline, "_contain"), \
                    mock.patch.object(subprocess, "Popen") as popen:
                dll.return_value.GetConsoleCP.return_value = code_page
                lifeline.popen(["x"])
                self.assertEqual(popen.call_args.kwargs["creationflags"], lifeline.NEW_PROCESS_GROUP | hidden)
        with mock.patch.object(lifeline, "WINDOWS", False):
            self.assertEqual(lifeline.console_flags(), 0)

    def test_the_engine_checks_start_with_the_console_flags(self):
        done = subprocess.CompletedProcess([], 0, '--kv\n{"devices": "0"}\n', "")
        for check, *args in ((config.engine_flags_of, "/e/basalt"), (config.engine_build_of, "/e/basalt"),
                             (vision.model_plan, "/e/basalt", "/m.basalt", None, []),
                             (vision.flag_refused, "/e/basalt", "/m.basalt", ["--kv"]), (vision.gpu_card_name, 0)):
            with self.subTest(check=check.__name__), mock.patch.object(subprocess, "run", return_value=done) as run, \
                    mock.patch.object(lifeline, "console_flags", return_value=mock.sentinel.flags):
                check(*args)
                self.assertIs(run.call_args.kwargs["creationflags"], mock.sentinel.flags)

    def test_posix_starts_from_the_anchor_thread_in_its_own_group_without_a_preexec_fn(self):
        seen = {}

        def fake(args, **kw):
            seen["thread"], seen["args"], seen["kw"] = threading.current_thread().name, args, kw
            return mock.Mock()

        with mock.patch.object(lifeline, "WINDOWS", False), mock.patch.object(subprocess, "Popen", fake):
            lifeline.popen([sys.executable, "--serve"], cwd="/")
        self.assertEqual(seen["thread"], "engine-anchor")
        self.assertNotEqual(seen["thread"], threading.current_thread().name)
        self.assertEqual(seen["kw"]["cwd"], "/")
        self.assertEqual(seen["kw"]["process_group"], 0)
        self.assertNotIn("creationflags", seen["kw"])
        # a preexec_fn runs Python in the forked child of a threaded server and can deadlock on a lock another thread held
        self.assertNotIn("preexec_fn", seen["kw"])
        if lifeline._prctl is not None:
            self.assertEqual(seen["args"][-2:], [sys.executable, "--serve"])
            self.assertEqual(seen["args"][0], sys.executable)

    def test_runnable_searches_caller_env_path(self):
        with mock.patch.object(lifeline.shutil, "which", return_value="/custom/bin/my-engine") as which:
            self.assertTrue(lifeline._runnable(["my-engine"], None, env={"PATH": "/custom/bin"}))
            which.assert_called_with("my-engine", path="/custom/bin")
            self.assertTrue(lifeline._runnable(["my-engine"], None, env={}))
            which.assert_called_with("my-engine", path=os.defpath)
            self.assertTrue(lifeline._runnable(["my-engine"], None, env={b"PATH": b"/custom/bin"}))
            which.assert_called_with("my-engine", path="/custom/bin")

        def only_custom(prog, path=None):
            return "/custom/bin/my-engine" if prog == "my-engine" and path == "/custom/bin" else None

        with mock.patch.object(lifeline, "WINDOWS", False), \
                mock.patch.object(lifeline, "_prctl", object()), \
                mock.patch.object(lifeline.shutil, "which", side_effect=only_custom), \
                mock.patch.object(subprocess, "Popen") as popen:
            lifeline.popen(["my-engine", "--serve"], env={"PATH": "/custom/bin"})
        wrapped = popen.call_args.args[0]
        self.assertEqual(wrapped[0], sys.executable)
        self.assertEqual(wrapped[-2:], ["my-engine", "--serve"])

        # os.environ rejects bytes keys (TypeError in encodekey): popen() with env=None must not probe b"LC_CTYPE" on it.
        with mock.patch.object(lifeline, "WINDOWS", False), \
                mock.patch.object(lifeline, "_prctl", object()), \
                mock.patch.object(lifeline.shutil, "which", return_value="/usr/bin/my-engine"), \
                mock.patch.object(subprocess, "Popen") as popen:
            lifeline.popen(["my-engine", "--serve"])
        self.assertEqual(popen.call_args.args[0][0], sys.executable)

        # Relative and empty PATH entries resolve under cwd before shutil.which runs.
        with mock.patch.object(lifeline.shutil, "which", return_value="/work/bin/my-engine") as which:
            self.assertTrue(lifeline._runnable(["my-engine"], "/work", env={"PATH": "bin" + os.pathsep + ""}))
            want_path = os.pathsep.join((os.path.join("/work", "bin"), os.path.join("/work", "")))
            which.assert_called_with("my-engine", path=want_path)

        # A bytes-only mapping (matching POSIX os.environb) must never receive str key lookups.
        class BytesEnv(dict):
            def get(self, key, default=None):
                if isinstance(key, str):
                    raise TypeError("bytes expected, not str")
                return super().get(key, default)

            def __contains__(self, key):
                if isinstance(key, str):
                    raise TypeError("bytes expected, not str")
                return super().__contains__(key)

        benv = BytesEnv({b"PATH": b"/custom/bin", b"LC_CTYPE": b"C"})
        with mock.patch.object(lifeline, "WINDOWS", False), \
                mock.patch.object(lifeline, "_prctl", object()), \
                mock.patch.object(lifeline.shutil, "which", side_effect=only_custom), \
                mock.patch.object(subprocess, "Popen") as popen:
            lifeline.popen(["my-engine", "--serve"], env=benv)
        self.assertEqual(popen.call_args.args[0][0], sys.executable)
        self.assertEqual(popen.call_args.args[0][-3:], ["0", "my-engine", "--serve"])

    @unittest.skipUnless(os.supports_bytes_environ, "bytes environment")
    def test_bytes_environ_and_relative_path(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root, "bin")
            folder.mkdir()
            (folder / "my-engine").symlink_to(sys.executable)
            with mock.patch.dict(os.environb, {b"PATH": b"bin", b"LC_CTYPE": b"C"}), \
                    mock.patch.object(lifeline, "_prctl", object()), mock.patch.object(subprocess, "Popen") as popen:
                lifeline.popen(["my-engine"], cwd=root, env=os.environb)
                wrapped = popen.call_args.args[0]
                self.assertEqual(wrapped[0], sys.executable)
                self.assertEqual(wrapped[-2:], ["0", "my-engine"])

    def test_executable_override_is_not_wrapped(self):
        self.assertFalse(lifeline._runnable([sys.executable], None, executable="/bin/true"))
        with mock.patch.object(lifeline, "WINDOWS", False), \
                mock.patch.object(lifeline, "_prctl", object()), \
                mock.patch.object(subprocess, "Popen") as popen:
            lifeline.popen(["ignored"], executable="/bin/true")
        self.assertEqual(popen.call_args.args[0], ["ignored"])
        self.assertEqual(popen.call_args.kwargs["executable"], "/bin/true")

    @unittest.skipUnless(lifeline.LINUX, "Linux")
    def test_a_missing_binary_raises_from_popen_itself(self):
        with self.assertRaises(FileNotFoundError):
            lifeline.popen(["/no/such/engine", "--serve"])
        with tempfile.TemporaryDirectory() as d, self.assertRaises(FileNotFoundError):
            lifeline.popen(["./no-such-engine"], cwd=d)

    @unittest.skipUnless(lifeline.LINUX and lifeline._prctl is not None, "needs PR_SET_PDEATHSIG")
    def test_the_wrapper_sets_the_death_signal_and_becomes_the_command(self):
        code = "import ctypes, os; v = ctypes.c_int(); " \
               "ctypes.CDLL(None).prctl(2, ctypes.byref(v), 0, 0, 0); print(v.value, os.getpid())"
        out = subprocess.run(lifeline._with_death_signal([sys.executable, "-c", code], os.getpid()),
                             capture_output=True, text=True, timeout=30, check=True).stdout.split()
        self.assertEqual(out[0], "9")                       # PR_GET_PDEATHSIG: SIGKILL survived the exec

    @unittest.skipUnless(lifeline.LINUX and lifeline._prctl is not None and os.path.exists("/bin/sh"), "needs PR_SET_PDEATHSIG")
    def test_the_command_sees_the_callers_signals_environment_and_exit_status(self):
        # the wrapper is Python: its SIGPIPE/SIGXFSZ ignores and its LC_CTYPE coercion (C locale) must not reach the command
        script = 'grep SigIgn /proc/$$/status; echo "LC=${LC_CTYPE-unset} HOME=$HOME A=$1"; exit 7'
        env = {"PATH": os.environ["PATH"], "HOME": "/x y", "LANG": "C"}
        child = lifeline.popen(["/bin/sh", "-c", script, "sh", "a b \u00fc"], env=env, stdout=subprocess.PIPE, text=True)
        out = child.communicate(timeout=30)[0]
        self.assertEqual(child.returncode, 7)
        ignored = int(out.split("SigIgn:")[1].split()[0], 16)      # SIGINT may be ignored by the test runner's own shell
        self.assertEqual(ignored & (1 << (signal.SIGPIPE - 1) | 1 << (signal.SIGXFSZ - 1)), 0)
        self.assertIn("LC=unset HOME=/x y A=a b \u00fc", out)

    @unittest.skipUnless(lifeline.LINUX and lifeline._prctl is not None, "needs PR_SET_PDEATHSIG")
    def test_a_parent_that_already_died_kills_the_child(self):
        # In a container the unittest process may itself be PID 1.
        wrong_parent = 1 if os.getpid() != 1 else 2
        done = subprocess.run(lifeline._with_death_signal([sys.executable, "-c", "print('ran')"], wrong_parent),
                              capture_output=True, text=True, timeout=30)
        self.assertEqual(done.returncode, -signal.SIGKILL)
        self.assertEqual(done.stdout, "")

    def test_the_job_object_is_a_no_op_off_windows(self):
        if os.name == "nt":
            self.skipTest("Windows")
        self.assertFalse(lifeline._contain(mock.Mock()))

    def test_contain_closes_job_handle_when_set_information_fails(self):
        import ctypes
        from types import SimpleNamespace

        fake_wintypes = SimpleNamespace(HANDLE=ctypes.c_void_p, LPVOID=ctypes.c_void_p,
                                        LPCWSTR=ctypes.c_wchar_p, DWORD=ctypes.c_uint32)
        k32 = mock.Mock()
        k32.CreateJobObjectW.return_value = 12345
        k32.SetInformationJobObject.return_value = 0
        saved_job = lifeline._job
        lifeline._job = None
        try:
            with mock.patch.dict(sys.modules, {"ctypes.wintypes": fake_wintypes}), \
                    mock.patch.object(ctypes, "wintypes", fake_wintypes, create=True), \
                    mock.patch.object(ctypes, "WinDLL", return_value=k32, create=True):
                self.assertFalse(lifeline._contain(mock.Mock(_handle=99)))
            k32.CloseHandle.assert_called_once_with(12345)
            self.assertIsNone(lifeline._job)
        finally:
            lifeline._job = saved_job


@unittest.skipUnless(lifeline.LINUX and lifeline._prctl is not None, "needs PR_SET_PDEATHSIG")
class ServerKilled(unittest.TestCase):
    """A real server process starts a sleeping stand-in the same way the engine is started, then is SIGKILLed."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.script = Path(self.temp.name) / "server.py"
        self.script.write_text(SERVER.format(root=str(ROOT)), encoding="utf-8")
        self.pids = []
        self.addCleanup(self._reap)

    def _reap(self):
        for pid in self.pids:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass

    def launch(self, mode):
        proc = subprocess.Popen([sys.executable, str(self.script), mode], stdout=subprocess.PIPE, text=True)
        info = json.loads(proc.stdout.readline())
        self.pids += [info["server"], info["child"]]
        self.assertTrue(self.alive(info["child"]))
        return proc, info

    @staticmethod
    def alive(pid):
        try:
            with open(f"/proc/{pid}/stat") as f:
                return f.read().rsplit(")", 1)[1].split()[0] != "Z"
        except OSError:
            return False

    def gone_within(self, pid, seconds=3.0):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if not self.alive(pid):
                return True
            time.sleep(0.05)
        return False

    def test_the_child_dies_when_the_server_is_killed(self):
        for mode in ("main", "thread"):
            with self.subTest(mode=mode):
                proc, info = self.launch(mode)
                proc.kill()
                proc.wait()
                self.assertTrue(self.gone_within(info["child"]), "the child outlived the server")

    def test_the_child_has_its_own_process_group(self):
        proc, info = self.launch("main")
        self.assertEqual(info["group"], info["child"])
        self.assertNotEqual(info["group"], info["server_group"])
        proc.kill()
        proc.wait()
