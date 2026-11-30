"""The replacement process handles Ctrl+C and returns its own exit status after cleanup."""
import ctypes
import os
import signal
import subprocess
import sys


def interrupt(pid):
    if os.name == "nt":
        # Attach only to the private console created for this test, away from the test runner.
        sender = subprocess.run([sys.executable, __file__, "--signal", str(pid)],
                                creationflags=subprocess.DETACHED_PROCESS, capture_output=True)
        assert sender.returncode == 0, sender.stderr
    else:
        os.kill(pid, signal.SIGINT)


def main(binary):
    options = {}
    if os.name == "nt":
        # Let both the launcher and its child receive Ctrl+C even if the runner ignores it.
        if not ctypes.windll.kernel32.SetConsoleCtrlHandler(None, False):
            raise ctypes.WinError()
        startup = subprocess.STARTUPINFO()
        startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        options.update(creationflags=subprocess.CREATE_NEW_CONSOLE, startupinfo=startup)
    child = """
import sys, time
try:
    print('ready', flush=True)
    while True:
        time.sleep(0.1)
except KeyboardInterrupt:
    time.sleep(0.3)
    sys.exit(7)
"""
    proc = subprocess.Popen([binary, "--exec", sys.executable, "-c", child], stdout=subprocess.PIPE, **options)
    try:
        assert proc.stdout.readline().strip() == b"ready"
        interrupt(proc.pid)
        status = proc.wait(timeout=10)
        assert status == 7, f"replacement exit status: expected 7, got {status}"
    finally:
        proc.kill()
        proc.wait()
        proc.stdout.close()


if __name__ == "__main__":
    if sys.argv[1] == "--signal":
        kernel = ctypes.windll.kernel32
        kernel.FreeConsole()  # a venv launcher may have given this helper its own console
        if not (kernel.AttachConsole(int(sys.argv[2])) and kernel.SetConsoleCtrlHandler(None, True)
                and kernel.GenerateConsoleCtrlEvent(0, 0)):
            raise ctypes.WinError()
    else:
        main(sys.argv[1])
