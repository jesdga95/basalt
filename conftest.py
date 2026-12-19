"""Test-wide settings, read before any test module imports numpy."""
import os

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


def pytest_configure(config):
    if hasattr(config, "workerinput"):          # an xdist worker: pytest-timeout covers its tests
        return
    import faulthandler
    import sys
    faulthandler.dump_traceback_later(SESSION_BUDGET_SECONDS, exit=True, file=sys.stderr)


def pytest_unconfigure(config):
    if not hasattr(config, "workerinput"):
        import faulthandler
        faulthandler.cancel_dump_traceback_later()
