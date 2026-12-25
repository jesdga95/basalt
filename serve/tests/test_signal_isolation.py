"""A test that installs a signal handler (server.main() does, for SIGTERM) must not leave it for the next test in the
same process: a multiprocessing.Pool forked later inherits it, its terminate() signals workers that handle the signal
and join()s them for ever, and the xdist controller waits on the orphaned workers' pipes until the job is cancelled.
conftest.py restores the handlers after every test. The first two tests below must run in this order, in one process."""
import importlib.util
import signal
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ORIGINAL = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}


def _load_root_conftest():
    path = Path(__file__).resolve().parents[2] / "conftest.py"
    spec = importlib.util.spec_from_file_location("basalt_root_conftest", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_a_a_handler_is_installed():
    signal.signal(signal.SIGTERM, lambda signum, frame: None)
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def test_b_the_next_test_finds_the_handlers_it_started_with():
    for s, handler in ORIGINAL.items():
        assert signal.getsignal(s) is handler, s


def test_restored_signals_skips_missing_posix_signals():
    root_conftest = _load_root_conftest()
    win_signal = SimpleNamespace(SIGTERM=15, SIGINT=2)
    posix_signal = SimpleNamespace(SIGTERM=15, SIGINT=2, SIGHUP=1, SIGPIPE=13)
    assert root_conftest._restored_signals(win_signal) == (15, 2)
    assert root_conftest._restored_signals(posix_signal) == (15, 2, 1, 13)


def test_worker_configure_and_unconfigure_without_sigusr1(tmp_path, monkeypatch):
    root_conftest = _load_root_conftest()
    calls = []
    fake_fh = SimpleNamespace(
        dump_traceback_later=lambda sec, **kw: calls.append(("dump", sec, kw)),
        cancel_dump_traceback_later=lambda: calls.append(("cancel",)),
    )
    fake_sig = SimpleNamespace(SIGTERM=15, SIGINT=2)
    monkeypatch.setenv("BASALT_TEST_STACK_DIR", str(tmp_path))
    cfg = SimpleNamespace(workerinput={"workerid": "gw0"})
    with mock.patch.dict("sys.modules", {"faulthandler": fake_fh}), mock.patch.object(root_conftest, "signal", fake_sig):
        root_conftest.pytest_configure(cfg)
        stack_file = cfg._stack_file
        try:
            assert not stack_file.closed
            assert (tmp_path / "gw0.stacks").is_file()
        finally:
            root_conftest.pytest_unconfigure(cfg)
    assert stack_file.closed
    assert cfg._stack_file is None
    assert len(calls) == 2 and calls[0][0] == "dump" and calls[1] == ("cancel",)


def test_worker_configure_and_unconfigure_with_sigusr1(tmp_path, monkeypatch):
    root_conftest = _load_root_conftest()
    events = []
    cfg = SimpleNamespace(workerinput={"workerid": "gw1"})

    def unregister(sig):
        assert not cfg._stack_file.closed
        events.append(("unregister", sig))

    fake_fh = SimpleNamespace(
        dump_traceback_later=lambda sec, **kw: events.append("dump"),
        cancel_dump_traceback_later=lambda: events.append("cancel"),
        register=lambda sig, **kw: events.append(("register", sig)),
        unregister=unregister,
    )
    fake_sig = SimpleNamespace(SIGTERM=15, SIGINT=2, SIGUSR1=10)
    monkeypatch.setenv("BASALT_TEST_STACK_DIR", str(tmp_path))
    with mock.patch.dict("sys.modules", {"faulthandler": fake_fh}), mock.patch.object(root_conftest, "signal", fake_sig):
        root_conftest.pytest_configure(cfg)
        stack_file = cfg._stack_file
        try:
            assert not stack_file.closed
        finally:
            root_conftest.pytest_unconfigure(cfg)
    assert stack_file.closed
    assert events == ["dump", ("register", 10), "cancel", ("unregister", 10)]


def test_controller_configure_and_unconfigure():
    root_conftest = _load_root_conftest()
    events = []
    cfg = SimpleNamespace()
    fake_fh = SimpleNamespace(
        dump_traceback_later=lambda sec, **kw: events.append(("dump", kw.get("exit"))),
        cancel_dump_traceback_later=lambda: events.append(("cancel",)),
        unregister=lambda sig: events.append(("unregister", sig)),
    )
    fake_sig = SimpleNamespace(SIGTERM=15, SIGINT=2, SIGUSR1=10)
    with mock.patch.dict("sys.modules", {"faulthandler": fake_fh}), mock.patch.object(root_conftest, "signal", fake_sig):
        root_conftest.pytest_configure(cfg)
        root_conftest.pytest_unconfigure(cfg)
    assert events == [("dump", True), ("cancel",)]
