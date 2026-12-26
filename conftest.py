"""Test-wide settings, read before any test module imports numpy."""
import os
import signal
import tempfile
from pathlib import Path

import pytest

# numpy's BLAS starts one spinning thread per CPU in every process. The suite runs a worker per CPU, and the converter
# tests also fork pools, so each process's threads fight every other's for the cores: one 1 s test took 50 s to 100 s
# and a run could stall for the rest of the job. The tests multiply small matrices; one BLAS thread each is the fast
# setting and the same results.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"


# A hang must end the run loudly. pytest-timeout (pytest.ini) ends one test that runs too long, but a worker that dies
# while a child it forked still holds its pipes is never noticed by the xdist controller (no EOF), so the controller
# waits for it forever. This watchdog covers the whole session, collection and teardown included: past the budget it
# prints every thread's stack and exits the controller non-zero.
SESSION_BUDGET_SECONDS = int(os.environ.get("BASALT_TEST_SESSION_BUDGET", "900"))
WORKER_DUMP_SECONDS = int(os.environ.get("BASALT_TEST_WORKER_DUMP", "600"))

# Signal handlers belong to the process, and a worker runs thousands of tests in one process. The tests that run
# server.main() in-process install its SIGTERM handler; processes forked later by an unrelated test inherit it. A
# multiprocessing.Pool's terminate() then signals workers that ignore it and joins them for ever (the converter tests
# fork pools), and the controller never learns, since the orphaned workers still hold the pipes.
_SIGNAL_NAMES = ("SIGTERM", "SIGINT", "SIGHUP", "SIGPIPE")


def _restored_signals(sig=signal):
    return tuple(getattr(sig, name) for name in _SIGNAL_NAMES if hasattr(sig, name))


_RESTORED = _restored_signals()


@pytest.fixture(autouse=True)
def _signal_handlers_stay_the_tests():
    before = {s: signal.getsignal(s) for s in _RESTORED}
    yield
    for s, handler in before.items():
        if signal.getsignal(s) is not handler:
            signal.signal(s, handler)


def pytest_configure(config):
    import faulthandler
    import sys
    if hasattr(config, "workerinput"):          # an xdist worker: pytest-timeout covers its tests
        # The controller sees nothing of a worker that is stuck, and a worker's stderr never reaches the job log, so
        # each worker writes its own threads' stacks to a file; the CI job prints the files after a failed run.
        directory = Path(os.environ.get("BASALT_TEST_STACK_DIR") or Path(tempfile.gettempdir()) / "basalt-pytest-stacks")
        directory.mkdir(parents=True, exist_ok=True)
        config._stack_file = open(directory / f"{config.workerinput['workerid']}.stacks", "w")
        faulthandler.dump_traceback_later(WORKER_DUMP_SECONDS, repeat=True, file=config._stack_file)
        if hasattr(faulthandler, "register") and hasattr(signal, "SIGUSR1"):
            faulthandler.register(signal.SIGUSR1, file=config._stack_file)    # kill -USR1 on a worker or its forked children
        return
    faulthandler.dump_traceback_later(SESSION_BUDGET_SECONDS, exit=True, file=sys.stderr)


def pytest_unconfigure(config):
    import faulthandler
    faulthandler.cancel_dump_traceback_later()
    stack_file = getattr(config, "_stack_file", None)
    if stack_file is not None:
        try:
            if hasattr(faulthandler, "unregister") and hasattr(signal, "SIGUSR1"):
                faulthandler.unregister(signal.SIGUSR1)
        finally:
            stack_file.close()
            config._stack_file = None
