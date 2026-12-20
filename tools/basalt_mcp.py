#!/usr/bin/env python3
"""tools/basalt_mcp.py - an MCP server that lets an AI assistant manage a local Basalt server.

    claude mcp add basalt -- python /path/to/basalt/tools/basalt_mcp.py --base-url http://127.0.0.1:8190

Add it to Claude Code, Claude Desktop, Cursor, VS Code, Codex or any other MCP client, then ask in plain words:
"Is Basalt running?", "Start Basalt", "How busy is it?", "How fast is it on this machine?", "Why did it not start?"

It speaks MCP (JSON-RPC 2.0, one message per line) over stdin/stdout and uses the Python standard library only, so it
runs before `uv sync` has made .venv (Python 3.10 or newer).  The tools are:

    basalt_status        the loaded model, load progress, slots, queue, KV use and per-GPU memory
    basalt_models        the models this server answers for (/v1/models)
    basalt_health        the raw /health answer
    basalt_speed_test    one short request, its wall time and the engine's own tok/s
    basalt_logs          the tail of the service's journal or log file
    basalt_start         start the server (a systemd user unit when configured, else a background process)
    basalt_stop          stop the server this tool started (or the configured unit), never another program
    basalt_doctor        run `bin/basalt doctor` and return its output
    basalt_connect_info  the OpenAI/Anthropic addresses and the model name for connecting apps

Settings come from flags or the environment (tools/mcp-server.md has the table):

    --home DIR            the engine folder that holds bin/basalt(.exe)   (env BASALT_HOME)
    --config FILE         basalt_config.json to start                     (env BASALT_CONFIG)
    --base-url URL        the running server, default http://127.0.0.1:<port from the config, else 8080>
                                                                          (env BASALT_BASE_URL)
    --api-key KEY         sent as a bearer token; never printed            (env BASALT_API_KEY)
    --api-key-file FILE   the key read from a file                        (env BASALT_API_KEY_FILE)
    --systemd-unit NAME   a systemd user unit that runs the server        (env BASALT_SYSTEMD_UNIT)
    --log-file FILE       where a started process writes its output       (env BASALT_LOG_FILE)
    --state-dir DIR       this tool's process record, default <home>/.basalt-mcp  (env BASALT_STATE_DIR)

Safety: no tool takes a shell command or a free path, the start command is a fixed list, and stop only ends the
process this tool recorded (pid and start time) or the configured systemd unit.  The API key is never echoed.

Not to be confused with the MCP tool schemas a request may carry (the model calling tools): this file is an MCP
server for the assistant you already use, so it can run and inspect Basalt for you.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

VERSION = "0.1.0"
PROTOCOL = "2025-06-18"
PROTOCOLS = ("2025-06-18", "2025-03-26", "2024-11-05")   # the revisions this server answers in
WIN = os.name == "nt"
USER_AGENT = "basalt-mcp/" + VERSION
DEFAULT_TIMEOUT = 15.0
START_WAIT_S = 90.0
STOP_WAIT_S = 30.0

if WIN:
    import ctypes
    from ctypes import wintypes

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _k32.OpenProcess.restype = wintypes.HANDLE
    _k32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    _k32.GetProcessTimes.argtypes = (wintypes.HANDLE, *((ctypes.POINTER(wintypes.FILETIME),) * 4))
    _k32.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
    _k32.TerminateProcess.argtypes = (wintypes.HANDLE, wintypes.UINT)
    _k32.CloseHandle.argtypes = (wintypes.HANDLE,)
    _QUERY, _TERMINATE, _STILL_ACTIVE = 0x1000, 0x0001, 259
    _DETACHED_PROCESS, _CREATE_NO_WINDOW = 0x00000008, 0x08000000


def log(msg: str) -> None:
    """Diagnostics go to stderr: stdout carries only the protocol."""
    try:
        sys.stderr.write("[basalt-mcp] %s\n" % msg)
        sys.stderr.flush()
    except (OSError, ValueError):
        pass


# ----------------------------------------------------------------------------------------------- process identity
def proc_identity(pid) -> str | None:
    """A token for a RUNNING process (its start time, so a reused pid is not mistaken for ours), or None."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return None
    if pid <= 0:
        return None
    if WIN:
        h = _k32.OpenProcess(_QUERY, False, pid)
        if not h:
            return None
        try:
            code = wintypes.DWORD()
            if not _k32.GetExitCodeProcess(h, ctypes.byref(code)) or code.value != _STILL_ACTIVE:
                return None
            c, e, k, u = (wintypes.FILETIME() for _ in range(4))
            if not _k32.GetProcessTimes(h, ctypes.byref(c), ctypes.byref(e), ctypes.byref(k), ctypes.byref(u)):
                return None
            return "win:%d" % ((c.dwHighDateTime << 32) | c.dwLowDateTime)
        finally:
            _k32.CloseHandle(h)
    try:
        fields = Path("/proc/%d/stat" % pid).read_text().rsplit(")", 1)[1].split()
        if fields[0] in ("Z", "X"):
            return None
        return "linux:" + fields[19]
    except (OSError, IndexError):
        try:
            os.kill(pid, 0)
        except OSError:
            return None
        return "pid"


def proc_alive(pid, ident) -> bool:
    return bool(ident) and proc_identity(pid) == ident


def proc_terminate(pid, ident) -> bool:
    """End a process WE started.  POSIX: SIGTERM (the engine's clean path); Windows: TerminateProcess."""
    if not proc_alive(pid, ident):
        return False
    if WIN:
        h = _k32.OpenProcess(_TERMINATE | _QUERY, False, int(pid))
        if not h:
            return False
        try:
            return bool(_k32.TerminateProcess(h, 1))
        finally:
            _k32.CloseHandle(h)
    try:
        os.kill(int(pid), signal.SIGTERM)
        return True
    except OSError:
        return False


# --------------------------------------------------------------------------------------------------- settings
class Config:
    def __init__(self, home, config, base_url, key, key_file, unit, log_file, state_dir, timeout):
        self.home = home
        self.config = config
        self.base_url = base_url
        self.key = key
        self.key_file = key_file
        self.unit = unit
        self.log_file = log_file
        self.state_dir = state_dir
        self.timeout = timeout

    @property
    def binary(self):
        if not self.home:
            return None
        name = "basalt.exe" if WIN else "basalt"
        path = Path(self.home) / "bin" / name
        return path if path.is_file() else None

    @property
    def state_path(self):
        return Path(self.state_dir) / "server.json"


def _read_key_file(path):
    try:
        return Path(path).read_text(encoding="utf-8").strip()
    except OSError as e:
        raise SystemExit("cannot read --api-key-file %s: %s" % (path, e))


def _config_port(path):
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    server = data.get("server") or {}
    port = server.get("port")
    return int(port) if isinstance(port, int) and 0 < port < 65536 else None


def build_config(argv=None):
    ap = argparse.ArgumentParser(description="An MCP server for a local Basalt server (stdlib only).")
    ap.add_argument("--home", default=os.environ.get("BASALT_HOME"))
    ap.add_argument("--config", default=os.environ.get("BASALT_CONFIG"))
    ap.add_argument("--base-url", default=os.environ.get("BASALT_BASE_URL"))
    ap.add_argument("--api-key", default=os.environ.get("BASALT_API_KEY"))
    ap.add_argument("--api-key-file", default=os.environ.get("BASALT_API_KEY_FILE"))
    ap.add_argument("--systemd-unit", default=os.environ.get("BASALT_SYSTEMD_UNIT"))
    ap.add_argument("--log-file", default=os.environ.get("BASALT_LOG_FILE"))
    ap.add_argument("--state-dir", default=os.environ.get("BASALT_STATE_DIR"))
    ap.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    ap.add_argument("--version", action="version", version="basalt-mcp " + VERSION)
    a = ap.parse_args(argv)

    home = Path(a.home).resolve() if a.home else None
    if home is None:
        for cand in (Path(__file__).resolve().parent.parent, Path.cwd()):
            if (cand / "bin").is_dir():
                home = cand
                break
    config = Path(a.config).resolve() if a.config else (home / "basalt_config.json" if home else None)
    key = a.api_key
    if key is None and a.api_key_file:
        key = _read_key_file(a.api_key_file)
    base = a.base_url or "http://127.0.0.1:%d" % (_config_port(config) or 8080 if config else 8080)
    state_dir = Path(a.state_dir).resolve() if a.state_dir else (home / ".basalt-mcp" if home else Path.cwd() / ".basalt-mcp")
    return Config(home, config, base.rstrip("/"), key, Path(a.api_key_file).resolve() if a.api_key_file else None,
                  a.systemd_unit, Path(a.log_file).resolve() if a.log_file else state_dir / "server.log",
                  state_dir, max(1.0, a.timeout))


# ------------------------------------------------------------------------------------------------------- HTTP
class ApiError(RuntimeError):
    pass


def _http(cfg, method, path, body=None, timeout=None):
    url = cfg.base_url + path
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    if cfg.key:
        headers["Authorization"] = "Bearer " + cfg.key
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout or cfg.timeout) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")
    except urllib.error.URLError as e:
        raise ApiError("cannot reach %s: %s" % (url, getattr(e, "reason", e)))
    except OSError as e:
        raise ApiError("cannot reach %s: %s" % (url, e))


def _json(raw):
    try:
        return json.loads(raw)
    except ValueError:
        return None


def api_get(cfg, path, timeout=None):
    code, raw = _http(cfg, "GET", path, timeout=timeout)
    return code, _json(raw), raw


def reachable(cfg):
    try:
        _http(cfg, "GET", "/health", timeout=2.0)
        return True
    except ApiError:
        return False


def _key_hint(cfg, code):
    if code in (401, 403):
        return ("The server refused the key.  Pass --api-key-file (or set BASALT_API_KEY) with the key the server "
                "was started with.")
    return ""


def _gib(n):
    try:
        return float(n) / (1024.0 ** 3)
    except (TypeError, ValueError):
        return 0.0


# ----------------------------------------------------------------------------------------------------- tools
def status_text(cfg):
    try:
        hcode, health, _ = api_get(cfg, "/health")
    except ApiError as e:
        return ("Basalt is not reachable at %s.\n%s\nStart it with basalt_start; if a start fails, basalt_logs and "
                "basalt_doctor explain why." % (cfg.base_url, e)), False
    if not isinstance(health, dict):
        return "Basalt answered /health with HTTP %d and a body this tool cannot read." % hcode, False
    try:
        mcode, m, _ = api_get(cfg, "/metrics")
    except ApiError:
        m = None
    live = (m or {}).get("live") or {}
    pct = health.get("percent")
    if pct is None:
        pct = (live.get("load") or {}).get("percent")
    if health.get("loading"):
        state = "loading" + (" %.0f%%" % float(pct) if isinstance(pct, (int, float)) else "")
    else:
        state = "loaded" if health.get("loaded") else "not loaded"
    ctx = health.get("max_context")
    lines = ["Basalt at %s: %s" % (cfg.base_url, health.get("status", "?"))]
    lines.append("model: %s (%s%s%s)" % (health.get("model") or "?", state,
                                         ", context %s" % ctx if ctx else "",
                                         ", images" if health.get("images") else ""))
    if isinstance(m, dict):
        slots = live.get("slots") or {}
        if live.get("state") or slots:
            lines.append("now: %s, %s/%s slots active, %s queued" % (
                live.get("state") or "?", slots.get("active", "?"), slots.get("total", "?"), live.get("queued", 0)))
        if live.get("tok_s"):
            lines.append("decode: %.1f tok/s (2 s window)" % float(live["tok_s"]))
        kv = live.get("kv") or {}
        if kv.get("used_tokens") is not None:
            if kv.get("capacity_tokens"):
                lines.append("KV: %s of %s tokens%s" % (kv.get("used_tokens"), kv.get("capacity_tokens"),
                                                        ", %s preempted" % live["preempted"] if live.get("preempted") else ""))
            else:
                lines.append("KV: %s tokens used" % kv.get("used_tokens"))
        for g in (m.get("hardware") or {}).get("gpus") or []:
            lines.append("GPU%d: %.1f/%.1f GiB, %s%% util, %s C" % (g.get("index", 0), _gib(g.get("mem_used")),
                                                                    _gib(g.get("mem_total")), g.get("util", "?"),
                                                                    g.get("temp", "?")))
        eng = m.get("engine") or {}
        if eng.get("version"):
            lines.append("engine: %s (%s)" % (eng.get("version"), eng.get("commit", "")[:10]))
    if health.get("api_key"):
        lines.append("API key: the server requires one; this tool has %s." %
                     ("one" if cfg.key else "none (pass --api-key-file)"))
    return "\n".join(lines), False


def models_text(cfg):
    try:
        code, data, raw = api_get(cfg, "/v1/models")
    except ApiError as e:
        return str(e), True
    if code >= 400 or not isinstance(data, dict) or not isinstance(data.get("data"), list):
        return "GET /v1/models answered HTTP %d: %s\n%s" % (code, raw[:400], _key_hint(cfg, code)), True
    out = []
    for mo in data["data"]:
        meta = mo.get("meta") or {}
        status = (mo.get("status") or {}).get("value", "?")
        kv = (mo.get("kv") or {}).get("default", "?")
        efforts = ",".join((mo.get("reasoning") or {}).get("supported_efforts") or [])
        out.append("- %s: %s%s, context %s, kv default %s%s" % (mo.get("id", "?"), status,
                                                        ", asleep" if mo.get("asleep") else "",
                                                        meta.get("n_ctx", "?"), kv,
                                                        ", efforts " + efforts if efforts else ""))
    return "\n".join(out) or "The server lists no models.", False


def health_text(cfg):
    try:
        code, data, raw = api_get(cfg, "/health")
    except ApiError as e:
        return str(e), True
    return "HTTP %d\n%s" % (code, json.dumps(data, indent=1, ensure_ascii=False) if data is not None else raw[:2000]), False


def speed_test(cfg, prompt, max_tokens, model, thinking=False):
    if not model:
        try:
            code, data, _ = api_get(cfg, "/v1/models")
            model = data["data"][0]["id"] if code < 400 and isinstance(data, dict) and data.get("data") else None
        except (ApiError, KeyError, TypeError):
            model = None
        if not model:
            try:
                _, health, _ = api_get(cfg, "/health")
                model = health.get("model")
            except (ApiError, AttributeError):
                model = None
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": int(max_tokens), "temperature": 0}
    if model:
        body["model"] = model
    if not thinking:
        body["reasoning_effort"] = "none"
    t0 = time.time()
    try:
        code, raw = _http(cfg, "POST", "/v1/chat/completions", body, timeout=max(60.0, cfg.timeout))
        wall = time.time() - t0
    except ApiError as e:
        return str(e), True
    if code == 400 and "reasoning_effort" in body and \
            ("reasoning" in raw.lower() or "effort" in raw.lower()):
        body.pop("reasoning_effort", None)          # a model that does not take the field: ask plainly
        t0 = time.time()
        try:
            code, raw = _http(cfg, "POST", "/v1/chat/completions", body, timeout=max(60.0, cfg.timeout))
            wall = time.time() - t0
        except ApiError as e:
            return str(e), True
    data = _json(raw)
    if code >= 400 or not isinstance(data, dict):
        return "POST /v1/chat/completions answered HTTP %d: %s\n%s" % (code, raw[:400], _key_hint(cfg, code)), True
    choice = (data.get("choices") or [{}])[0]
    usage = data.get("usage") or {}
    timings = data.get("timings") or {}
    ct = usage.get("completion_tokens")
    text = (choice.get("message") or {}).get("content") or ""
    lines = ["%s: %s completion tokens in %.2f s wall (%s tok/s); finish %s" % (
        model or "model", ct if ct is not None else "?", wall,
        "%.1f" % (ct / wall) if ct and wall > 0 else "?",
        choice.get("finish_reason", "?"))]
    if timings.get("predicted_per_second"):
        lines.append("engine: %.1f tok/s decode, %s prefill tok/s" % (
            float(timings["predicted_per_second"]), timings.get("prompt_per_second", "?")))
    elif timings:
        lines.append("timings: " + json.dumps(timings, ensure_ascii=False)[:400])
    if usage:
        lines.append("prompt tokens: %s" % usage.get("prompt_tokens", "?"))
    if text:
        lines.append("answer: " + text[:300].replace("\n", " "))
    return "\n".join(lines), False


def logs_text(cfg, lines):
    lines = max(1, min(int(lines), 2000))
    if cfg.unit:
        if WIN:
            return "A systemd unit makes no sense on Windows; give the log file with --log-file.", True
        env = dict(os.environ)
        env.setdefault("XDG_RUNTIME_DIR", "/run/user/%d" % os.getuid())
        try:
            out = subprocess.run(["journalctl", "--user", "-u", cfg.unit, "-n", str(lines), "--no-pager"],
                                 env=env, capture_output=True, text=True, timeout=25)
        except (OSError, subprocess.TimeoutExpired) as e:
            return "journalctl failed: %s" % e, True
        text = (out.stdout + out.stderr).strip()
        return text[-20000:] or "journalctl returned nothing for unit %s." % cfg.unit, out.returncode != 0
    if cfg.log_file and Path(cfg.log_file).is_file():
        try:
            data = Path(cfg.log_file).read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError as e:
            return "cannot read %s: %s" % (cfg.log_file, e), True
        return "\n".join(data[-lines:])[-20000:] or "%s is empty." % cfg.log_file, False
    return ("No log source: set --systemd-unit (Linux) for journalctl, or --log-file for a process this tool started; "
            "a start writes %s by default." % cfg.log_file), True


def doctor_text(cfg):
    if not cfg.binary:
        return ("No engine found: set --home to the folder that holds bin/basalt(.exe).", True)
    cmd = [str(cfg.binary), "doctor"]
    if cfg.config and Path(cfg.config).is_file():
        cmd += ["--config", str(cfg.config)]
    try:
        out = subprocess.run(cmd, cwd=str(cfg.home), capture_output=True, text=True, timeout=180)
    except (OSError, subprocess.TimeoutExpired) as e:
        return "`basalt doctor` failed to run: %s" % e, True
    text = (out.stdout + out.stderr).strip()
    if out.returncode != 0 and reachable(cfg) and "not free" in text:
        text += ("\n(note: the server answers at %s, and doctor checks a start: its port check fails by design. "
                 "Stop it with basalt_stop and rerun doctor for a clean check.)" % cfg.base_url)
    return "exit code %d\n%s" % (out.returncode, text[-12000:]), False


def _read_state(cfg):
    try:
        return json.loads(cfg.state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _write_state(cfg, pid, ident):
    cfg.state_dir.mkdir(parents=True, exist_ok=True)
    cfg.state_path.write_text(json.dumps({"pid": pid, "identity": ident, "started": time.time()}), encoding="utf-8")


def _serve_command(cfg):
    if not cfg.binary:
        raise ApiError("no engine found: set --home to the folder that holds bin/basalt(.exe)")
    if not cfg.config or not Path(cfg.config).is_file():
        raise ApiError("no config found: set --config to an existing basalt_config.json (looked at %s)" % cfg.config)
    cmd = [str(cfg.binary), "serve", "--config", str(cfg.config)]
    if cfg.key_file and Path(cfg.key_file).is_file():
        cmd += ["--api-key-file", str(cfg.key_file)]
    return cmd


def _wait_up(cfg, deadline):
    while time.time() < deadline:
        if reachable(cfg):
            return True
        time.sleep(1.0)
    return reachable(cfg)


def _wait_down(cfg, deadline):
    while time.time() < deadline:
        if not reachable(cfg):
            return True
        time.sleep(1.0)
    return not reachable(cfg)


def _wait_loaded(cfg, deadline):
    while time.time() < deadline:
        try:
            _, health, _ = api_get(cfg, "/health", timeout=2.0)
            if isinstance(health, dict) and health.get("loaded"):
                return True
        except ApiError:
            pass
        time.sleep(1.0)
    return False


def start_text(cfg):
    if reachable(cfg):
        return "Basalt is already running at %s." % cfg.base_url, False
    if cfg.unit:
        if WIN:
            return "A systemd unit makes no sense on Windows; start the server yourself and point --base-url at it.", True
        env = dict(os.environ)
        env.setdefault("XDG_RUNTIME_DIR", "/run/user/%d" % os.getuid())
        try:
            out = subprocess.run(["systemctl", "--user", "start", cfg.unit], env=env, capture_output=True, text=True,
                                 timeout=30)
        except (OSError, subprocess.TimeoutExpired) as e:
            return "systemctl failed: %s" % e, True
        if out.returncode != 0:
            return "systemctl start %s failed (exit %d):\n%s\n%s" % (
                cfg.unit, out.returncode, out.stderr.strip()[-3000:], logs_text(cfg, 20)[0]), True
    else:
        try:
            cmd = _serve_command(cfg)
        except ApiError as e:
            return str(e), True
        cfg.state_dir.mkdir(parents=True, exist_ok=True)
        try:
            fh = open(str(cfg.log_file), "a", encoding="utf-8", errors="replace")
        except OSError as e:
            return "cannot write the log %s: %s" % (cfg.log_file, e), True
        kwargs = {"cwd": str(cfg.home), "stdin": subprocess.DEVNULL, "stdout": fh, "stderr": subprocess.STDOUT}
        if WIN:
            kwargs["creationflags"] = _DETACHED_PROCESS | _CREATE_NO_WINDOW
        else:
            kwargs["start_new_session"] = True
        try:
            proc = subprocess.Popen(cmd, **kwargs)
        except OSError as e:
            fh.close()
            return "cannot start %s: %s" % (cmd[0], e), True
        fh.close()
        ident = proc_identity(proc.pid)
        if not ident:
            return "the engine started but its process could not be recorded; check the log.", True
        _write_state(cfg, proc.pid, ident)
    deadline = time.time() + START_WAIT_S
    ok = _wait_up(cfg, deadline)
    loaded = ok and _wait_loaded(cfg, deadline)
    status, _ = status_text(cfg)
    if not ok:
        return "started, but %s does not answer yet.\n%s\n%s" % (cfg.base_url, status, logs_text(cfg, 20)[0]), True
    if not loaded:
        return "started; the model is still loading.\n" + status, False
    return "started.\n" + status, False


def stop_text(cfg):
    if cfg.unit:
        if WIN:
            return "A systemd unit makes no sense on Windows.", True
        env = dict(os.environ)
        env.setdefault("XDG_RUNTIME_DIR", "/run/user/%d" % os.getuid())
        try:
            out = subprocess.run(["systemctl", "--user", "stop", cfg.unit], env=env, capture_output=True, text=True,
                                 timeout=60)
        except (OSError, subprocess.TimeoutExpired) as e:
            return "systemctl failed: %s" % e, True
        if out.returncode != 0:
            return "systemctl stop %s failed (exit %d):\n%s" % (cfg.unit, out.returncode, out.stderr.strip()[-3000:]), True
        _wait_down(cfg, time.time() + STOP_WAIT_S)
        return "stopped unit %s; %s" % (cfg.unit, "it no longer answers" if not reachable(cfg) else
                                        "it still answers (another server may listen on this address)"), False
    state = _read_state(cfg)
    if not state or not proc_alive(state.get("pid"), state.get("identity")):
        return ("No server started by this tool is running.  If Basalt answers, stop it with the program that owns "
                "it (its systemd unit, or this tool with --systemd-unit)."), True
    if not proc_terminate(state.get("pid"), state.get("identity")):
        return "could not stop pid %s; inspect it before killing it by hand." % state.get("pid"), True
    gone = _wait_down(cfg, time.time() + STOP_WAIT_S)
    if gone:
        try:
            cfg.state_path.unlink()
        except OSError:
            pass
    return ("stopped pid %s; %s" % (state.get("pid"), "it no longer answers" if gone else
                                    "it still answers after %d s (it may be finishing a load; its record is kept)" % STOP_WAIT_S)), False


def connect_text(cfg):
    model = None
    requires_key = None
    try:
        _, health, _ = api_get(cfg, "/health")
        model = health.get("model")
        requires_key = health.get("api_key")
    except (ApiError, AttributeError):
        pass
    if not model:
        try:
            code, data, _ = api_get(cfg, "/v1/models")
            if code < 400 and isinstance(data, dict) and data.get("data"):
                model = data["data"][0].get("id")
        except ApiError:
            pass
    lines = ["OpenAI base URL:  %s/v1" % cfg.base_url,
             "Anthropic API:    %s  (POST /v1/messages)" % cfg.base_url,
             "Model:            %s" % (model or "<start the server to learn it>")]
    if requires_key:
        lines.append("API key:          required by the server; this tool has %s." %
                     "one" if cfg.key else "none (pass --api-key-file)")
    else:
        lines.append("API key:          not required." if requires_key is False else "API key:          unknown (server unreachable).")
    lines.append("Claude Code:      ANTHROPIC_BASE_URL=%s ANTHROPIC_AUTH_TOKEN=<the server's key>" % cfg.base_url)
    lines.append("OpenAI SDK:       base_url=\"%s/v1\", api_key=\"<the server's key or any text>\"" % cfg.base_url)
    return "\n".join(lines), False


TOOLS = [
    {"name": "basalt_status",
     "description": "Report the local Basalt server's state: loaded model, load progress, active slots, queue, KV use, "
                    "per-GPU memory and engine version.  Use it when asked whether Basalt is running or how busy it is.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "basalt_models",
     "description": "List the models the local Basalt server answers for (/v1/models), with state, context and KV type.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "basalt_health",
     "description": "Return the raw /health answer of the local Basalt server.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "basalt_speed_test",
     "description": "Send one short request and report its wall time and the engine's own decode rate.  Use it for "
                    "'how fast is it on this machine'.  Keep max_tokens small unless the user asks otherwise.",
     "inputSchema": {"type": "object", "properties": {
         "prompt": {"type": "string", "description": "the user message; a short one by default"},
         "max_tokens": {"type": "integer", "minimum": 1, "maximum": 512, "description": "answer tokens, default 64"},
         "model": {"type": "string", "description": "model id; the server's first model when left out"},
         "thinking": {"type": "boolean", "description": "let the model think first (slower); off by default so the "
                                                       "test measures decoding"}}}},
    {"name": "basalt_logs",
     "description": "Return the tail of the server's journal (a configured systemd user unit) or log file.",
     "inputSchema": {"type": "object", "properties": {
         "lines": {"type": "integer", "minimum": 1, "maximum": 2000, "description": "how many lines, default 80"}}}},
    {"name": "basalt_start",
     "description": "Start the local Basalt server: the configured systemd user unit, or a background process from "
                    "the engine folder with the config.  Waits for /health and reports the state.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "basalt_stop",
     "description": "Stop the Basalt server this tool started, or the configured systemd unit.  Never stops a "
                    "process it did not start.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "basalt_doctor",
     "description": "Run `bin/basalt doctor` on this machine and return its checks: driver, CUDA libraries, cards, "
                    "permissions.  Use it when a start fails.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "basalt_connect_info",
     "description": "Report the addresses and model name for connecting apps and agents (OpenAI and Anthropic APIs).  "
                    "Never prints the API key.",
     "inputSchema": {"type": "object", "properties": {}}},
]


def call_tool(cfg, name, args):
    try:
        if name == "basalt_status":
            return status_text(cfg)
        if name == "basalt_models":
            return models_text(cfg)
        if name == "basalt_health":
            return health_text(cfg)
        if name == "basalt_speed_test":
            prompt = str(args.get("prompt") or "Write one short sentence about the sea.")
            max_tokens = args.get("max_tokens", 64)
            try:
                max_tokens = max(1, min(int(max_tokens), 512))
            except (TypeError, ValueError):
                max_tokens = 64
            return speed_test(cfg, prompt, max_tokens, args.get("model"), bool(args.get("thinking", False)))
        if name == "basalt_logs":
            return logs_text(cfg, args.get("lines", 80))
        if name == "basalt_start":
            return start_text(cfg)
        if name == "basalt_stop":
            return stop_text(cfg)
        if name == "basalt_doctor":
            return doctor_text(cfg)
        if name == "basalt_connect_info":
            return connect_text(cfg)
        return "unknown tool: %s" % name, True
    except Exception as e:                       # a tool must answer, not end the session
        log("tool %s failed: %s" % (name, e))
        return "the tool failed: %s: %s" % (type(e).__name__, e), True


# -------------------------------------------------------------------------------------------------- protocol
def handle_message(cfg, msg):
    if not isinstance(msg, dict):
        return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "invalid request"}}
    mid = msg.get("id")
    method = msg.get("method")
    if method == "initialize":
        asked = (msg.get("params") or {}).get("protocolVersion")
        return {"jsonrpc": "2.0", "id": mid, "result": {
            "protocolVersion": asked if asked in PROTOCOLS else PROTOCOL,
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "basalt-mcp", "version": VERSION}}}
    if method in ("notifications/initialized", "initialized"):
        return None
    if method == "ping":
        return {"jsonrpc": "2.0", "id": mid, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": mid, "result": {"tools": TOOLS}}
    if method == "tools/call":
        params = msg.get("params") or {}
        name = params.get("name")
        args = params.get("arguments") or {}
        if not isinstance(args, dict):
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32602, "message": "arguments must be an object"}}
        text, is_error = call_tool(cfg, name, args)
        return {"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": text}], "isError": is_error}}
    return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": "method not found: %s" % method}}


def main(argv=None):
    cfg = build_config(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8", newline="\n")
        sys.stdin.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    log("ready: server %s, home %s" % (cfg.base_url, cfg.home))
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError as e:
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error: %s" % e}}
        else:
            try:
                resp = handle_message(cfg, msg)
            except Exception as e:
                log("message failed: %s" % e)
                resp = {"jsonrpc": "2.0", "id": (msg or {}).get("id") if isinstance(msg, dict) else None,
                        "error": {"code": -32603, "message": "internal error: %s" % e}}
        if resp is None:
            continue
        sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())