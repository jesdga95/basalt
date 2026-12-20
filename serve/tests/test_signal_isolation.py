"""A test that installs a signal handler (server.main() does, for SIGTERM) must not leave it for the next test in the
same process: a multiprocessing.Pool forked later inherits it, its terminate() signals workers that handle the signal
and join()s them for ever, and the xdist controller waits on the orphaned workers' pipes until the job is cancelled.
conftest.py restores the handlers after every test. The two tests below must run in this order, in one process."""
import signal

ORIGINAL = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}


def test_a_a_handler_is_installed():
    signal.signal(signal.SIGTERM, lambda signum, frame: None)
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def test_b_the_next_test_finds_the_handlers_it_started_with():
    for s, handler in ORIGINAL.items():
        assert signal.getsignal(s) is handler, s
