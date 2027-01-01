#!/usr/bin/env python3
"""Stage 1 Part B: Agentic Multi-Turn Coding Tasks (1-14: 8 Python + 6 C++20)."""
from __future__ import annotations

TASKS_A: list[dict] = [
    # ------------------------------------------------------------------
    # 1. Python: TTL-aware LRU Cache
    # ------------------------------------------------------------------
    {
        "id": "py_lru_ttl",
        "domain": "python",
        "title": "Thread-safe TTL LRU cache eviction & refresh bugs",
        "prompt": (
            "Inspect this repository and fix all bugs in `cache.py` so the TTL-aware LRU cache "
            "satisfies its specification:\n"
            "- `TTLLRUCache(capacity, clock=time.monotonic)`\n"
            "- `put(key, value, ttl)` stores `key` with expiration `clock() + ttl`. If `ttl <= 0`, "
            "the key must NOT be stored (and if it existed, it must be removed).\n"
            "- Updating an existing key moves it to most-recently-used and updates its value and expiry.\n"
            "- `get(key, default=None)` returns `default` if missing or expired (`clock() >= expires_at`); "
            "expired entries must be purged on read. Valid reads refresh LRU recency.\n"
            "- Before evicting a live LRU entry on `put` at full capacity, expired entries must be purged first "
            "so live entries are not evicted unnecessarily.\n"
            "- `len(cache)` and `keys()` must only reflect non-expired entries (purging expired ones).\n"
            "- All public methods must be thread-safe using a re-entrant lock (`RLock`).\n"
            "Run the tests to verify your fix."
        ),
        "files": {
            "cache.py": '''from collections import OrderedDict
import time


class TTLLRUCache:
    def __init__(self, capacity: int, clock=time.monotonic):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self._clock = clock
        self._store = OrderedDict()

    def get(self, key, default=None):
        if key not in self._store:
            return default
        value, exp = self._store[key]
        if self._clock() > exp:
            return default
        return value

    def put(self, key, value, ttl: float) -> None:
        exp = self._clock() + ttl
        if len(self._store) >= self.capacity:
            self._store.popitem(last=False)
        self._store[key] = (value, exp)

    def delete(self, key) -> bool:
        return self._store.pop(key, None) is not None

    def keys(self):
        return list(self._store.keys())

    def __len__(self) -> int:
        return len(self._store)
''',
            "test_cache.py": '''from cache import TTLLRUCache


class FakeClock:
    def __init__(self, t=0.0):
        self.t = t
    def __call__(self):
        return self.t
    def advance(self, dt):
        self.t += dt


def test_basic_lru_refresh():
    clk = FakeClock()
    c = TTLLRUCache(2, clock=clk)
    c.put("a", 1, 10)
    c.put("b", 2, 10)
    assert c.get("a") == 1  # refreshes a
    c.put("c", 3, 10)       # must evict b, not a
    assert c.get("a") == 1
    assert c.get("b") is None
    assert c.get("c") == 3


def test_expiry_before_eviction():
    clk = FakeClock()
    c = TTLLRUCache(2, clock=clk)
    c.put("a", 1, 5)
    c.put("b", 2, 20)
    clk.advance(5)  # a expired at t=5 (clock >= exp)
    c.put("c", 3, 20)
    assert c.get("b") == 2
    assert c.get("c") == 3
    assert len(c) == 2


def test_non_positive_ttl_removes():
    clk = FakeClock()
    c = TTLLRUCache(2, clock=clk)
    c.put("a", 1, 10)
    c.put("a", 2, 0)
    assert c.get("a") is None
    assert len(c) == 0
''',
        },
        "visible_cmd": "pytest -q test_cache.py",
        "hidden_files": {
            "test_hidden_cache.py": '''import threading
from cache import TTLLRUCache


class FakeClock:
    def __init__(self, t=100.0):
        self.t = t
    def __call__(self):
        return self.t
    def advance(self, dt):
        self.t += dt


def test_update_existing_at_capacity_no_eviction():
    clk = FakeClock()
    c = TTLLRUCache(2, clock=clk)
    c.put("a", 1, 10)
    c.put("b", 2, 10)
    c.put("a", 10, 50)
    assert len(c) == 2
    assert c.get("a") == 10
    assert c.get("b") == 2
    c.put("c", 3, 50)  # b is now LRU
    assert c.get("b") is None
    assert c.get("a") == 10


def test_keys_and_len_purge_expired():
    clk = FakeClock()
    c = TTLLRUCache(3, clock=clk)
    c.put("x", 1, 1)
    c.put("y", 2, 5)
    c.put("z", 3, 10)
    clk.advance(5)
    assert c.keys() == ["z"]
    assert len(c) == 1
    assert c.get("x", "miss") == "miss"
    assert c.get("y", "miss") == "miss"


def test_negative_ttl_on_missing_and_existing():
    clk = FakeClock()
    c = TTLLRUCache(2, clock=clk)
    c.put("nope", 1, -5)
    assert len(c) == 0
    c.put("k", 1, 10)
    c.put("k", 2, -1)
    assert c.get("k") is None
    assert c.keys() == []


def test_thread_safety():
    c = TTLLRUCache(32)
    errs = []
    def worker(tid):
        try:
            for i in range(200):
                k = f"k{(tid + i) % 40}"
                c.put(k, i, 60.0)
                _ = c.get(k)
                if i % 10 == 0:
                    _ = len(c)
                    _ = c.keys()
        except Exception as e:
            errs.append(e)
    threads = [threading.Thread(target=worker, args=(t,)) for t in range(6)]
    for t in threads: t.start()
    for t in threads: t.join()
    assert not errs
    assert len(c) <= 32
''',
        },
        "hidden_cmd": "pytest -q test_cache.py test_hidden_cache.py",
    },

    # ------------------------------------------------------------------
    # 2. Python: Priority DAG Scheduler with Parallel Waves & Cycle Error
    # ------------------------------------------------------------------
    {
        "id": "py_dag_sched",
        "domain": "python",
        "title": "DAG task scheduler priority ordering, waves, and cycle detection",
        "prompt": (
            "Fix `scheduler.py` so it passes all requirements:\n"
            "- `Task(id: str, deps: list[str], priority: int = 0)` — higher `priority` runs first; "
            "ties broken lexicographically by `id` ascending.\n"
            "- `schedule_order(tasks)` returns a list of task IDs in valid topological order where, "
            "at every step, among all currently ready tasks (all deps completed), the one with highest "
            "`priority` (then smallest `id`) is chosen next.\n"
            "- `schedule_waves(tasks)` groups tasks into parallel execution waves: wave 0 has tasks with no deps; "
            "wave k has tasks whose deps are all in waves < k. Within each wave, sort by `(-priority, id)`.\n"
            "- Raise `UnknownDependencyError(ValueError)` if a task references a dependency not in `tasks`, "
            "or `DuplicateTaskError(ValueError)` if duplicate task IDs exist, "
            "or `CycleError(ValueError)` if a dependency cycle exists (including self-dependency)."
        ),
        "files": {
            "scheduler.py": '''from dataclasses import dataclass, field


class UnknownDependencyError(ValueError):
    pass


class DuplicateTaskError(ValueError):
    pass


class CycleError(ValueError):
    pass


@dataclass
class Task:
    id: str
    deps: list[str] = field(default_factory=list)
    priority: int = 0


def schedule_order(tasks: list[Task]) -> list[str]:
    by_id = {t.id: t for t in tasks}
    order = []
    visited = set()

    def visit(tid):
        if tid in visited:
            return
        visited.add(tid)
        for d in by_id[tid].deps:
            visit(d)
        order.append(tid)

    for t in sorted(tasks, key=lambda x: (-x.priority, x.id)):
        visit(t.id)
    return order


def schedule_waves(tasks: list[Task]) -> list[list[str]]:
    return [[t] for t in schedule_order(tasks)]
''',
            "test_scheduler.py": '''import pytest
from scheduler import (
    Task,
    schedule_order,
    schedule_waves,
    CycleError,
    UnknownDependencyError,
    DuplicateTaskError,
)


def test_priority_kahn_order():
    tasks = [
        Task("a", [], priority=1),
        Task("b", [], priority=5),
        Task("c", ["b"], priority=10),
        Task("d", ["a"], priority=2),
    ]
    # Ready: b(5), a(1) -> b -> ready: c(10), a(1) -> c -> a -> d
    assert schedule_order(tasks) == ["b", "c", "a", "d"]


def test_waves():
    tasks = [
        Task("t1", [], priority=1),
        Task("t2", [], priority=3),
        Task("t3", ["t1", "t2"], priority=2),
        Task("t4", ["t2"], priority=5),
    ]
    assert schedule_waves(tasks) == [["t2", "t1"], ["t4", "t3"]]


def test_errors():
    with pytest.raises(CycleError):
        schedule_order([Task("a", ["b"]), Task("b", ["a"])])
    with pytest.raises(UnknownDependencyError):
        schedule_order([Task("a", ["missing"])])
    with pytest.raises(DuplicateTaskError):
        schedule_order([Task("a"), Task("a")])
''',
        },
        "visible_cmd": "pytest -q test_scheduler.py",
        "hidden_files": {
            "test_hidden_scheduler.py": '''import pytest
from scheduler import (
    Task,
    schedule_order,
    schedule_waves,
    CycleError,
    UnknownDependencyError,
    DuplicateTaskError,
)


def test_self_cycle_and_duplicate_deps():
    with pytest.raises(CycleError):
        schedule_waves([Task("a", ["a"])])
    # Duplicate dep entries on the same task should still work cleanly
    tasks = [Task("a", []), Task("b", ["a", "a"], priority=1)]
    assert schedule_order(tasks) == ["a", "b"]
    assert schedule_waves(tasks) == [["a"], ["b"]]


def test_empty():
    assert schedule_order([]) == []
    assert schedule_waves([]) == []


def test_diamond_tie_breaking():
    tasks = [
        Task("root", [], priority=0),
        Task("z", ["root"], priority=5),
        Task("m", ["root"], priority=5),
        Task("a", ["root"], priority=4),
        Task("end", ["z", "m", "a"], priority=100),
    ]
    assert schedule_order(tasks) == ["root", "m", "z", "a", "end"]
    assert schedule_waves(tasks) == [["root"], ["m", "z", "a"], ["end"]]


def test_partial_cycle_with_disconnected_acyclic():
    tasks = [Task("ok", []), Task("x", ["y"]), Task("y", ["x"])]
    with pytest.raises(CycleError):
        schedule_order(tasks)
    with pytest.raises(CycleError):
        schedule_waves(tasks)
''',
        },
        "hidden_cmd": "pytest -q test_scheduler.py test_hidden_scheduler.py",
    },

    # ------------------------------------------------------------------
    # 3. Python: Hybrid Token-Bucket + Sliding-Window Rate Limiter
    # ------------------------------------------------------------------
    {
        "id": "py_rate_limiter",
        "domain": "python",
        "title": "Hybrid rate limiter fractional refill & retry_after calculation",
        "prompt": (
            "Fix `limiter.py`. `HybridRateLimiter(rate_per_sec, burst, window_sec, max_per_window, clock=time.monotonic)` "
            "enforces BOTH a per-key token bucket (`rate_per_sec`, max `burst`, starting full at `burst`) AND a per-key "
            "sliding window (at most `max_per_window` allowed requests in `(now - window_sec, now]`).\n"
            "- `allow(key, cost=1)` returns `(allowed: bool, retry_after: float)`.\n"
            "- `cost` must be an integer `>= 1` (raise `ValueError` otherwise). If `cost > burst` or `cost > max_per_window`, "
            "return `(False, float('inf'))` without consuming state.\n"
            "- Atomicity: only consume tokens and record timestamps if BOTH checks succeed! Never partially consume.\n"
            "- If denied, `retry_after` must be the exact minimum seconds `>= 0.0` until BOTH constraints would allow `cost` "
            "(i.e. `max(bucket_wait, window_wait)`), where:\n"
            "  - `bucket_wait = max(0.0, (cost - available_tokens) / rate_per_sec)`\n"
            "  - `window_wait`: if `len(active) + cost > max_per_window`, wait until enough oldest timestamps expire "
            "(at timestamp `ts + window_sec`) so `len(remaining) + cost <= max_per_window`.\n"
            "- Note: a request with `cost > 1` counts as `cost` units toward the sliding window."
        ),
        "files": {
            "limiter.py": '''from collections import deque
import time


class HybridRateLimiter:
    def __init__(self, rate_per_sec: float, burst: int, window_sec: float, max_per_window: int, clock=time.monotonic):
        self.rate = float(rate_per_sec)
        self.burst = int(burst)
        self.window_sec = float(window_sec)
        self.max_per_window = int(max_per_window)
        self._clock = clock
        self._buckets = {}
        self._windows = {}

    def allow(self, key: str, cost: int = 1) -> tuple[bool, float]:
        now = self._clock()
        tokens, last = self._buckets.get(key, (float(self.burst), now))
        tokens = min(self.burst, tokens + int((now - last) * self.rate))
        if tokens < cost:
            return False, (cost - tokens) / self.rate
        self._buckets[key] = (tokens - cost, now)

        win = self._windows.setdefault(key, deque())
        while win and now - win[0] > self.window_sec:
            win.popleft()
        if len(win) >= self.max_per_window:
            return False, self.window_sec - (now - win[0])
        win.append(now)
        return True, 0.0
''',
            "test_limiter.py": '''import math
import pytest
from limiter import HybridRateLimiter


class Clk:
    def __init__(self, t=0.0): self.t = t
    def __call__(self): return self.t
    def adv(self, dt): self.t += dt


def test_atomic_denial_does_not_burn_tokens():
    c = Clk()
    lim = HybridRateLimiter(rate_per_sec=10.0, burst=5, window_sec=10.0, max_per_window=2, clock=c)
    assert lim.allow("u1") == (True, 0.0)
    assert lim.allow("u1") == (True, 0.0)
    ok, wait = lim.allow("u1")
    assert not ok
    assert math.isclose(wait, 10.0, abs_tol=1e-9)
    # Advance past window; bucket should still have full burst, not drained by denied calls
    c.adv(10.0)
    assert lim.allow("u1", cost=2) == (True, 0.0)


def test_fractional_refill():
    c = Clk()
    lim = HybridRateLimiter(rate_per_sec=2.0, burst=2, window_sec=60.0, max_per_window=100, clock=c)
    assert lim.allow("k", cost=2) == (True, 0.0)
    c.adv(0.25)  # 0.5 tokens refilled
    ok, wait = lim.allow("k", cost=1)
    assert not ok
    assert math.isclose(wait, 0.25, abs_tol=1e-9)
    c.adv(0.25)  # now 1.0 token
    assert lim.allow("k", cost=1) == (True, 0.0)
''',
        },
        "visible_cmd": "pytest -q test_limiter.py",
        "hidden_files": {
            "test_hidden_limiter.py": '''import math
import pytest
from limiter import HybridRateLimiter


class Clk:
    def __init__(self, t=0.0): self.t = t
    def __call__(self): return self.t
    def adv(self, dt): self.t += dt


def test_cost_gt_limits_and_invalid_cost():
    c = Clk()
    lim = HybridRateLimiter(rate_per_sec=1.0, burst=3, window_sec=10.0, max_per_window=5, clock=c)
    with pytest.raises(ValueError):
        lim.allow("k", cost=0)
    with pytest.raises(ValueError):
        lim.allow("k", cost=-1)
    ok, wait = lim.allow("k", cost=4)
    assert not ok and math.isinf(wait)


def test_multi_cost_window_wait_exact():
    c = Clk()
    lim = HybridRateLimiter(rate_per_sec=10.0, burst=10, window_sec=10.0, max_per_window=4, clock=c)
    assert lim.allow("k", cost=1) == (True, 0.0)  # t=0
    c.adv(2.0)
    assert lim.allow("k", cost=2) == (True, 0.0)  # t=2 (two units)
    c.adv(1.0)  # t=3, window has 3 units (at 0, 2, 2); requesting cost=2 needs 2 oldest to expire (0 and one at 2)
    ok, wait = lim.allow("k", cost=2)
    assert not ok
    # At t=12, timestamps 0, 2, 2 have all expired -> need t=12, so wait = 12 - 3 = 9.0
    assert math.isclose(wait, 9.0, abs_tol=1e-9)
    c.adv(9.0)
    assert lim.allow("k", cost=2) == (True, 0.0)


def test_keys_isolated_and_both_waits_max():
    c = Clk()
    lim = HybridRateLimiter(rate_per_sec=1.0, burst=2, window_sec=5.0, max_per_window=2, clock=c)
    assert lim.allow("a", cost=2) == (True, 0.0)
    assert lim.allow("b", cost=2) == (True, 0.0)
    c.adv(1.0)  # bucket needs 1s, window needs 4s -> max is 4.0
    ok, wait = lim.allow("a", cost=2)
    assert not ok and math.isclose(wait, 4.0, abs_tol=1e-9)
''',
        },
        "hidden_cmd": "pytest -q test_limiter.py test_hidden_limiter.py",
    },

    # ------------------------------------------------------------------
    # 4. Python: Streaming RFC-4180 CSV Parser
    # ------------------------------------------------------------------
    {
        "id": "py_csv_stream",
        "domain": "python",
        "title": "Streaming RFC-4180 CSV parser (quoted newlines, BOM, escapes)",
        "prompt": (
            "Fix `csv_stream.py` without using Python's `csv` stdlib module. Implement a true streaming "
            "generator `parse_csv(chunks, delimiter=',')` that takes an iterable of arbitrary-sized `str` chunks "
            "(even 1 character at a time!) and yields each parsed row as `list[str]`:\n"
            "- Strip a single leading UTF-8 BOM (`\\ufeff`) if present at the very start of the stream.\n"
            "- Handle `\\r\\n`, `\\n`, and bare `\\r` line endings (including when `\\r` and `\\n` are split across chunks!).\n"
            "- Support quoted fields containing delimiters, newlines (`\\r\\n`, `\\n`, `\\r`), and escaped double quotes (`\"\"` -> `\"`).\n"
            "- Preserve trailing empty fields (e.g. `a,b,` -> `['a', 'b', '']`), ignore completely empty trailing line after final newline.\n"
            "- Raise `CSVParseError(ValueError)` on unclosed quotes at EOF or unexpected characters after a closing quote before delimiter/newline."
        ),
        "files": {
            "csv_stream.py": '''class CSVParseError(ValueError):
    pass


def parse_csv(chunks, delimiter: str = ","):
    buf = ""
    for ch in chunks:
        buf += ch
        while "\\n" in buf:
            line, buf = buf.split("\\n", 1)
            yield line.rstrip("\\r").split(delimiter)
    if buf:
        yield buf.split(delimiter)
''',
            "test_csv_stream.py": '''import pytest
from csv_stream import parse_csv, CSVParseError


def test_quoted_newline_and_escapes():
    data = '\\ufeffname,note\\r\\n"Alice","Line1\\n""Quoted""\\r\\nLine2"\\r\\nBob,\\r\\n'
    # Feed 3 chars at a time to stress chunk boundaries
    chunks = [data[i:i+3] for i in range(0, len(data), 3)]
    rows = list(parse_csv(chunks))
    assert rows == [
        ["name", "note"],
        ["Alice", 'Line1\\n"Quoted"\\r\\nLine2'],
        ["Bob", ""],
    ]


def test_unclosed_quote_raises():
    with pytest.raises(CSVParseError):
        list(parse_csv(['a,"unclosed']))
''',
        },
        "visible_cmd": "pytest -q test_csv_stream.py",
        "hidden_files": {
            "test_hidden_csv.py": '''import pytest
from csv_stream import parse_csv, CSVParseError


def test_single_char_chunks_crlf_and_bare_cr():
    data = 'a,b\\r\\nc,d\\re,f'
    rows = list(parse_csv(list(data)))
    assert rows == [["a", "b"], ["c", "d"], ["e", "f"]]


def test_empty_and_empty_quoted_fields():
    assert list(parse_csv([])) == []
    assert list(parse_csv([""])) == []
    assert list(parse_csv(['"",,"a""b"\\n'])) == [["", "", 'a"b']]


def test_garbage_after_closing_quote():
    with pytest.raises(CSVParseError):
        list(parse_csv(['"abc"def,1\\n']))


def test_custom_delimiter_and_no_stdlib_csv():
    import inspect, csv_stream
    src = inspect.getsource(csv_stream)
    assert "import csv" not in src
    rows2 = list(parse_csv(['a;b;"c;d"\\n1;2;3'], delimiter=";"))
    assert rows2 == [["a", "b", "c;d"], ["1", "2", "3"]]
''',
        },
        "hidden_cmd": "pytest -q test_csv_stream.py test_hidden_csv.py",
    },

    # ------------------------------------------------------------------
    # 5. Python: Layered INI Config with Interpolation & Cycle Guard
    # ------------------------------------------------------------------
    {
        "id": "py_ini_merge",
        "domain": "python",
        "title": "Layered INI config parser with ${section.key} interpolation",
        "prompt": (
            "Fix `config_loader.py` so `load_layered_config(texts: list[str]) -> dict[str, dict[str, str]]`:\n"
            "- Parses INI layers in order (later layers override earlier keys within the same section, preserving untouched keys).\n"
            "- Ignores blank lines and full-line comments starting with `#` or `;` (after whitespace).\n"
            "- Section names and keys are stripped; keys are case-insensitive (normalized to lowercase), section names preserve case.\n"
            "- Supports `${section.key}` and `${key}` (same-section lookup) interpolation AFTER all layers are merged! "
            "So an override in a later layer updates references in earlier layers.\n"
            "- Escaped `$${foo}` produces literal `${foo}` without interpolating.\n"
            "- Supports recursive/chained interpolation (`a -> b -> c`).\n"
            "- Raises `InterpolationCycleError(ValueError)` on cycles and `MissingKeyError(KeyError)` if a referenced key doesn't exist."
        ),
        "files": {
            "config_loader.py": '''import re


class InterpolationCycleError(ValueError):
    pass


class MissingKeyError(KeyError):
    pass


def load_layered_config(texts: list[str]) -> dict[str, dict[str, str]]:
    result: dict[str, dict[str, str]] = {}
    for text in texts:
        sec = None
        for line in text.splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if s.startswith("[") and s.endswith("]"):
                sec = s[1:-1]
                result[sec] = {}
            elif "=" in s and sec is not None:
                k, v = s.split("=", 1)
                result[sec][k.strip()] = v.strip()
    return result
''',
            "test_config.py": '''import pytest
from config_loader import load_layered_config, InterpolationCycleError, MissingKeyError


def test_layer_override_and_interpolation():
    base = """
    [App]
    host = localhost
    port = 8080
    url = http://${host}:${port}/api

    [Worker]
    endpoint = ${App.url}/jobs
    """
    override = """
    ; change host in later layer
    [App]
    HOST = prod.internal
    """
    cfg = load_layered_config([base, override])
    assert cfg["App"]["host"] == "prod.internal"
    assert cfg["App"]["url"] == "http://prod.internal:8080/api"
    assert cfg["Worker"]["endpoint"] == "http://prod.internal:8080/api/jobs"


def test_cycle_and_missing():
    with pytest.raises(InterpolationCycleError):
        load_layered_config(["[A]\\nx = ${y}\\ny = ${x}"])
    with pytest.raises(MissingKeyError):
        load_layered_config(["[A]\\nx = ${nope}"])
''',
        },
        "visible_cmd": "pytest -q test_config.py",
        "hidden_files": {
            "test_hidden_config.py": '''import pytest
from config_loader import load_layered_config, InterpolationCycleError, MissingKeyError


def test_escaped_dollar_and_value_with_equals():
    cfg = load_layered_config(["""
    [S]
    a = 1=2=3
    b = $${a} and ${a}
    c = $$plain
    """])
    assert cfg["S"]["a"] == "1=2=3"
    assert cfg["S"]["b"] == "${a} and 1=2=3"


def test_cross_section_cycle():
    with pytest.raises(InterpolationCycleError):
        load_layered_config(["[A]\\nx = ${B.y}\\n[B]\\ny = ${A.x}"])


def test_case_insensitive_ref_and_multi_chain():
    cfg = load_layered_config(["""
    [Base]
    Root = /srv
    Data = ${ROOT}/data
    [Sub]
    Path = ${Base.DATA}/file.db
    """])
    assert cfg["Sub"]["path"] == "/srv/data/file.db"


def test_missing_section_ref():
    with pytest.raises(MissingKeyError):
        load_layered_config(["[A]\\nx = ${NoSuch.k}"])
''',
        },
        "hidden_cmd": "pytest -q test_config.py test_hidden_config.py",
    },

    # ------------------------------------------------------------------
    # 6. Python: SemVer 2.0 Comparator & Constraint Solver
    # ------------------------------------------------------------------
    {
        "id": "py_semver_range",
        "domain": "python",
        "title": "SemVer 2.0 prerelease precedence & caret/tilde constraint matching",
        "prompt": (
            "Fix `semver.py` to conform to SemVer 2.0 and npm-style range matching:\n"
            "- `SemVer.parse(s)` parses `MAJOR.MINOR.PATCH[-PRERELEASE][+BUILD]` (reject leading zeros in numeric "
            "major/minor/patch or numeric prerelease identifiers; raise `ValueError`).\n"
            "- Build metadata (`+...`) MUST be ignored in equality and ordering.\n"
            "- Prerelease precedence (SemVer 2.0 §11): `1.0.0-alpha < 1.0.0-alpha.1 < 1.0.0-alpha.beta < 1.0.0-beta "
            "< 1.0.0-beta.2 < 1.0.0-beta.11 < 1.0.0-rc.1 < 1.0.0`. Numeric identifiers compare as integers and have lower "
            "precedence than non-numeric identifiers.\n"
            "- `satisfies(version: str, constraint: str) -> bool` supports:\n"
            "  - `||` (OR) of space-separated AND clauses\n"
            "  - Comparators: `=`, `==`, `!=`, `<`, `<=`, `>`, `>=`, bare version (exact), `^` (caret), `~` (tilde)\n"
            "  - Caret `^`: `^1.2.3` -> `>=1.2.3 <2.0.0`; `^0.2.3` -> `>=0.2.3 <0.3.0`; `^0.0.3` -> `>=0.0.3 <0.0.4`.\n"
            "  - Tilde `~`: `~1.2.3` -> `>=1.2.3 <1.3.0`.\n"
            "  - Prerelease rule: a prerelease version ONLY matches an AND-clause if at least one comparator in that clause "
            "has the SAME `(major, minor, patch)` tuple AND includes a prerelease tag."
        ),
        "files": {
            "semver.py": '''from dataclasses import dataclass
import re


@dataclass(frozen=True)
class SemVer:
    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    @classmethod
    def parse(cls, s: str) -> "SemVer":
        m = re.match(r"^(\\d+)\\.(\\d+)\\.(\\d+)(?:-([0-9A-Za-z.-]+))?(?:\\+([0-9A-Za-z.-]+))?$", s.strip())
        if not m:
            raise ValueError(f"invalid semver: {s}")
        pre = tuple(m.group(4).split(".")) if m.group(4) else ()
        bld = tuple(m.group(5).split(".")) if m.group(5) else ()
        return cls(int(m.group(1)), int(m.group(2)), int(m.group(3)), pre, bld)

    def __lt__(self, other: "SemVer") -> bool:
        return (self.major, self.minor, self.patch, self.prerelease) < (
            other.major, other.minor, other.patch, other.prerelease
        )


def satisfies(version: str, constraint: str) -> bool:
    v = SemVer.parse(version)
    c = SemVer.parse(constraint.lstrip("^~="))
    return v >= c
''',
            "test_semver.py": '''import pytest
from semver import SemVer, satisfies


def test_precedence_and_build():
    chain = [
        "1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-alpha.beta",
        "1.0.0-beta", "1.0.0-beta.2", "1.0.0-beta.11",
        "1.0.0-rc.1", "1.0.0",
    ]
    parsed = [SemVer.parse(x) for x in chain]
    for a, b in zip(parsed, parsed[1:]):
        assert a < b
        assert not (b < a)
    assert SemVer.parse("1.2.3+build.1") == SemVer.parse("1.2.3+build.2")


def test_caret_and_tilde():
    assert satisfies("1.9.9", "^1.2.3")
    assert not satisfies("2.0.0", "^1.2.3")
    assert satisfies("0.2.9", "^0.2.3")
    assert not satisfies("0.3.0", "^0.2.3")
    assert not satisfies("0.0.4", "^0.0.3")
    assert satisfies("1.2.9", "~1.2.3")
    assert not satisfies("1.3.0", "~1.2.3")


def test_prerelease_opt_in():
    assert not satisfies("1.2.4-alpha.1", "^1.2.3")
    assert satisfies("1.2.3-beta.2", "^1.2.3-beta.1")
    assert not satisfies("1.2.4-beta.1", "^1.2.3-beta.1")
''',
        },
        "visible_cmd": "pytest -q test_semver.py",
        "hidden_files": {
            "test_hidden_semver.py": '''import pytest
from semver import SemVer, satisfies


def test_leading_zeros_rejected():
    for bad in ["01.2.3", "1.02.3", "1.2.03", "1.2.3-01", "1.2", ""]:
        with pytest.raises(ValueError):
            SemVer.parse(bad)
    # 0 itself is valid, and alphanumeric starting with 0 like 01a is valid
    assert SemVer.parse("0.0.0-01a").prerelease == ("01a",)


def test_or_and_compound_clauses():
    spec = ">=1.0.0 <1.5.0 !=1.2.0 || ^2.1.0"
    assert satisfies("1.0.0", spec)
    assert not satisfies("1.2.0", spec)
    assert not satisfies("1.5.0", spec)
    assert satisfies("2.9.0", spec)
    assert not satisfies("3.0.0", spec)


def test_caret_0_0_0_and_prerelease_ordering():
    assert satisfies("0.0.0", "^0.0.0")
    assert not satisfies("0.0.1", "^0.0.0")
    assert SemVer.parse("1.0.0-1") < SemVer.parse("1.0.0-alpha")
    assert hash(SemVer.parse("1.0.0+a")) == hash(SemVer.parse("1.0.0+b"))
''',
        },
        "hidden_cmd": "pytest -q test_semver.py test_hidden_semver.py",
    },

    # ------------------------------------------------------------------
    # 7. Python: Unified Diff Applier
    # ------------------------------------------------------------------
    {
        "id": "py_diff_patch",
        "domain": "python",
        "title": "Unified diff multi-hunk applier with context check & offset tracking",
        "prompt": (
            "Fix `patcher.py` so `apply_unified_diff(original: str, diff_text: str) -> str`:\n"
            "- Parses standard unified diff hunks (`@@ -old_start[,old_count] +new_start[,new_count] @@ ...`), "
            "ignoring optional `---` / `+++` headers.\n"
            "- Applies multiple hunks in sequence, accurately tracking cumulative line offsets from prior hunks.\n"
            "- Verifies EVERY context (`' '`) and removed (`'-'`) line matches the original text at the expected position; "
            "raises `PatchApplyError(ValueError)` on mismatch or out-of-range hunk.\n"
            "- Handles `\\ No newline at end of file` markers accurately.\n"
            "- Handles pure insertions (`old_count == 0`, including inserting into an empty file where `old_start == 0`) "
            "and pure deletions (`new_count == 0`)."
        ),
        "files": {
            "patcher.py": '''import re


class PatchApplyError(ValueError):
    pass


def apply_unified_diff(original: str, diff_text: str) -> str:
    lines = original.splitlines(keepends=True)
    for line in diff_text.splitlines():
        if line.startswith("@@"):
            m = re.match(r"@@ -(\\d+),?(\\d*) \\+(\\d+),?(\\d*) @@", line)
            if not m:
                raise PatchApplyError("bad hunk header")
    return "".join(lines)
''',
            "test_patcher.py": '''import pytest
from patcher import apply_unified_diff, PatchApplyError


def test_multi_hunk_with_offset_shift():
    orig = "L1\\nL2\\nL3\\nL4\\nL5\\nL6\\nL7\\n"
    diff = """--- a/f.txt
+++ b/f.txt
@@ -1,3 +1,5 @@
 L1
+L1b
+L1c
 L2
 L3
@@ -5,3 +7,2 @@
 L5
-L6
 L7
"""
    assert apply_unified_diff(orig, diff) == "L1\\nL1b\\nL1c\\nL2\\nL3\\nL4\\nL5\\nL7\\n"


def test_context_mismatch_raises():
    orig = "a\\nb\\nc\\n"
    diff = "@@ -1,3 +1,3 @@\\n a\\n-WRONG\\n+B\\n c\\n"
    with pytest.raises(PatchApplyError):
        apply_unified_diff(orig, diff)
''',
        },
        "visible_cmd": "pytest -q test_patcher.py",
        "hidden_files": {
            "test_hidden_patcher.py": '''import pytest
from patcher import apply_unified_diff, PatchApplyError


def test_insert_into_empty_file():
    diff = "@@ -0,0 +1,2 @@\\n+hello\\n+world\\n"
    assert apply_unified_diff("", diff) == "hello\\nworld\\n"


def test_no_newline_at_eof():
    orig = "a\\nb"
    diff = "@@ -1,2 +1,2 @@\\n a\\n-b\\n\\\\ No newline at end of file\\n+B\\n\\\\ No newline at end of file\\n"
    assert apply_unified_diff(orig, diff) == "a\\nB"

    diff2 = "@@ -1,2 +1,2 @@\\n a\\n-b\\n\\\\ No newline at end of file\\n+B\\n"
    assert apply_unified_diff(orig, diff2) == "a\\nB\\n"


def test_single_line_omitted_count():
    orig = "x\\ny\\nz\\n"
    diff = "@@ -2 +2 @@\\n-y\\n+Y\\n"
    assert apply_unified_diff(orig, diff) == "x\\nY\\nz\\n"


def test_delete_all_lines():
    orig = "a\\nb\\n"
    diff = "@@ -1,2 +0,0 @@\\n-a\\n-b\\n"
    assert apply_unified_diff(orig, diff) == ""
''',
        },
        "hidden_cmd": "pytest -q test_patcher.py test_hidden_patcher.py",
    },

    # ------------------------------------------------------------------
    # 8. Python: Double-Entry Accounting Ledger with Atomic Rollback
    # ------------------------------------------------------------------
    {
        "id": "py_ledger_tx",
        "domain": "python",
        "title": "Double-entry accounting ledger with Decimal precision & idempotency",
        "prompt": (
            "Fix `ledger.py` for an accounting ledger:\n"
            "- All amounts MUST use `Decimal` (accept `Decimal`, `str`, or `int`, reject `float` with `TypeError`). "
            "Amounts in postings must be strictly positive (`> 0`).\n"
            "- Accounts have a type (`'asset'`, `'liability'`, `'equity'`, `'revenue'`, `'expense'`) and optional "
            "`allow_negative: bool = False`. Normal balance sign: assets & expenses increase on debit, decrease on credit; "
            "liabilities, equity, revenue increase on credit, decrease on debit.\n"
            "- `post(tx_id, entries: list[tuple[account, side, amount]])` where `side` is `'debit'` or `'credit'`:\n"
            "  - Must have `>= 2` entries and `sum(debits) == sum(credits)` (else `UnbalancedError(ValueError)`).\n"
            "  - Idempotency: if `tx_id` was already posted with the EXACT same normalized entries, return `False` without "
            "applying again; if `tx_id` was posted with DIFFERENT entries, raise `IdempotencyConflictError(ValueError)`.\n"
            "  - Atomicity: if ANY account does not exist (`UnknownAccountError`) or would go negative when `allow_negative=False` "
            "(`InsufficientBalanceError`), NO account balances may change and `tx_id` must NOT be recorded."
        ),
        "files": {
            "ledger.py": '''from decimal import Decimal


class UnbalancedError(ValueError):
    pass


class UnknownAccountError(KeyError):
    pass


class InsufficientBalanceError(ValueError):
    pass


class IdempotencyConflictError(ValueError):
    pass


class Ledger:
    def __init__(self):
        self._accounts = {}
        self._txs = {}

    def create_account(self, name: str, kind: str, allow_negative: bool = False):
        self._accounts[name] = {"kind": kind, "balance": 0.0, "allow_negative": allow_negative}

    def balance(self, name: str) -> Decimal:
        return Decimal(str(self._accounts[name]["balance"]))

    def post(self, tx_id: str, entries: list[tuple[str, str, object]]) -> bool:
        for acct, side, amt in entries:
            val = float(amt)
            if side == "debit":
                self._accounts[acct]["balance"] += val
            else:
                self._accounts[acct]["balance"] -= val
        self._txs[tx_id] = entries
        return True
''',
            "test_ledger.py": '''from decimal import Decimal
import pytest
from ledger import (
    Ledger,
    UnbalancedError,
    UnknownAccountError,
    InsufficientBalanceError,
    IdempotencyConflictError,
)


def test_double_entry_and_idempotency():
    l = Ledger()
    l.create_account("cash", "asset")
    l.create_account("rev", "revenue")
    tx = [("cash", "debit", "10.10"), ("rev", "credit", "10.10")]
    assert l.post("tx1", tx) is True
    assert l.post("tx1", [("cash", "debit", Decimal("10.1")), ("rev", "credit", Decimal("10.10"))]) is False
    assert l.balance("cash") == Decimal("10.10")
    assert l.balance("rev") == Decimal("10.10")
    with pytest.raises(IdempotencyConflictError):
        l.post("tx1", [("cash", "debit", "9.00"), ("rev", "credit", "9.00")])


def test_atomic_rollback_on_insufficient():
    l = Ledger()
    l.create_account("cash", "asset")
    l.create_account("exp", "expense")
    with pytest.raises(InsufficientBalanceError):
        l.post("tx_fail", [("exp", "debit", "50.00"), ("cash", "credit", "50.00")])
    assert l.balance("exp") == Decimal("0")
    assert l.balance("cash") == Decimal("0")
''',
        },
        "visible_cmd": "pytest -q test_ledger.py",
        "hidden_files": {
            "test_hidden_ledger.py": '''from decimal import Decimal
import pytest
from ledger import (
    Ledger,
    UnbalancedError,
    UnknownAccountError,
    InsufficientBalanceError,
    IdempotencyConflictError,
)


def test_float_rejected_and_precision():
    l = Ledger()
    l.create_account("a", "asset")
    l.create_account("eq", "equity")
    with pytest.raises(TypeError):
        l.post("t1", [("a", "debit", 0.1), ("eq", "credit", 0.1)])
    assert l.post("t1", [("a", "debit", "0.10"), ("eq", "credit", "0.10")]) is True
    assert l.post("t2", [("a", "debit", "0.20"), ("eq", "credit", "0.20")]) is True
    assert l.balance("a") == Decimal("0.30")


def test_unbalanced_and_unknown_and_retry_after_failed():
    l = Ledger()
    l.create_account("cash", "asset")
    l.create_account("liab", "liability", allow_negative=True)
    with pytest.raises(UnbalancedError):
        l.post("u1", [("cash", "debit", "10"), ("liab", "credit", "9")])
    with pytest.raises(UnknownAccountError):
        l.post("u1", [("cash", "debit", "10"), ("ghost", "credit", "10")])
    # u1 failed, so posting u1 now must succeed
    assert l.post("u1", [("cash", "debit", "10"), ("liab", "credit", "10")]) is True
    # Multiple entries touching same account in one tx should check net final balance
    assert l.post("u2", [
        ("cash", "credit", "12"),
        ("cash", "debit", "5"),
        ("liab", "debit", "7"),
    ]) is True
    assert l.balance("cash") == Decimal("3")
    assert l.balance("liab") == Decimal("3")
''',
        },
        "hidden_cmd": "pytest -q test_ledger.py test_hidden_ledger.py",
    },

    # ------------------------------------------------------------------
    # 9. C++20: Move-only Ring Buffer with Wrap-Around Iterator & Clear
    # ------------------------------------------------------------------
    {
        "id": "cpp_ringbuf",
        "domain": "cpp20",
        "title": "C++20 move-only RingBuffer wrap-around, destruction & resize bugs",
        "prompt": (
            "Fix `ringbuf.hpp` (compiled with `g++ -std=c++20 -O2 -Wall -Wextra -Werror`).\n"
            "`RingBuffer<T>` must:\n"
            "- Support move-only types `T` (e.g. `std::unique_ptr<int>`) AND track object lifetimes cleanly "
            "(construct elements in raw aligned storage via placement-new / `std::construct_at` and destroy via `std::destroy_at` "
            "— do NOT default-construct unused slots!).\n"
            "- `push_back(T)` / `emplace_back(Args&&...)`: if full, overwrite the oldest element (advancing head) and return `false` "
            "(indicating overwrite); otherwise append and return `true`.\n"
            "- `pop_front()` returns `std::optional<T>` (empty if empty), properly destroying the moved-from slot.\n"
            "- `operator[](size_t i)` indexes `0..size()-1` in logical FIFO order.\n"
            "- Proper destructor, move constructor, and move assignment operator (no leaks, no double-free, self-move safe).\n"
            "- Provide `reserve_capacity(size_t new_cap)` that preserves existing elements in FIFO order (if `new_cap < size()`, keep the `new_cap` NEWEST elements)."
        ),
        "files": {
            "ringbuf.hpp": '''#pragma once
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

template <typename T>
class RingBuffer {
public:
    explicit RingBuffer(size_t cap) : buf_(cap), cap_(cap) {
        if (cap == 0) throw std::invalid_argument("cap must be > 0");
    }

    size_t size() const noexcept { return count_; }
    size_t capacity() const noexcept { return cap_; }
    bool empty() const noexcept { return count_ == 0; }

    template <typename... Args>
    bool emplace_back(Args&&... args) {
        bool fresh = (count_ < cap_);
        size_t idx = (head_ + count_) % cap_;
        buf_[idx] = T(std::forward<Args>(args)...);
        if (fresh) {
            ++count_;
        } else {
            head_ = (head_ + 1) % cap_;
        }
        return fresh;
    }

    bool push_back(T val) { return emplace_back(std::move(val)); }

    std::optional<T> pop_front() {
        if (count_ == 0) return std::nullopt;
        T v = std::move(buf_[head_]);
        head_ = (head_ + 1) % cap_;
        --count_;
        return v;
    }

    T& operator[](size_t i) {
        if (i >= count_) throw std::out_of_range("index");
        return buf_[(head_ + i) % cap_];
    }

    const T& operator[](size_t i) const {
        if (i >= count_) throw std::out_of_range("index");
        return buf_[(head_ + i) % cap_];
    }

    void reserve_capacity(size_t new_cap) {
        (void)new_cap;
    }

private:
    std::vector<T> buf_;
    size_t cap_ = 0;
    size_t head_ = 0;
    size_t count_ = 0;
};
''',
            "test_ringbuf.cpp": '''#include "ringbuf.hpp"
#include <cassert>
#include <iostream>
#include <memory>

struct NonDefault {
    static inline int alive = 0;
    int v;
    explicit NonDefault(int x) : v(x) { ++alive; }
    NonDefault(const NonDefault&) = delete;
    NonDefault& operator=(const NonDefault&) = delete;
    NonDefault(NonDefault&& o) noexcept : v(o.v) { o.v = -1; ++alive; }
    NonDefault& operator=(NonDefault&& o) noexcept { v = o.v; o.v = -1; return *this; }
    ~NonDefault() { --alive; }
};

int main() {
    {
        RingBuffer<NonDefault> rb(3);
        assert(NonDefault::alive == 0);
        assert(rb.emplace_back(10) == true);
        assert(rb.emplace_back(20) == true);
        assert(rb.emplace_back(30) == true);
        assert(NonDefault::alive == 3);
        assert(rb.emplace_back(40) == false); // overwrites 10
        assert(NonDefault::alive == 3);
        assert(rb[0].v == 20 && rb[1].v == 30 && rb[2].v == 40);
        auto x = rb.pop_front();
        assert(x && x->v == 20);
        assert(rb.size() == 2);
        rb.reserve_capacity(5);
        assert(rb.capacity() == 5 && rb.size() == 2);
        assert(rb[0].v == 30 && rb[1].v == 40);
    }
    assert(NonDefault::alive == 0);
    std::cout << "OK\\n";
    return 0;
}
''',
        },
        "visible_cmd": "g++ -std=c++20 -O2 -Wall -Wextra -Werror test_ringbuf.cpp -o test_ringbuf && ./test_ringbuf",
        "hidden_files": {
            "test_hidden_ringbuf.cpp": '''#include "ringbuf.hpp"
#include <cassert>
#include <iostream>
#include <memory>

struct Tracked {
    static inline int alive = 0;
    int id;
    explicit Tracked(int i) : id(i) { ++alive; }
    Tracked(const Tracked&) = delete;
    Tracked& operator=(const Tracked&) = delete;
    Tracked(Tracked&& o) noexcept : id(o.id) { o.id = -999; ++alive; }
    Tracked& operator=(Tracked&& o) noexcept { id = o.id; o.id = -999; return *this; }
    ~Tracked() { --alive; }
};

int main() {
    {
        RingBuffer<Tracked> rb(4);
        for (int i = 1; i <= 7; ++i) rb.emplace_back(i); // holds 4,5,6,7
        assert(rb.size() == 4 && Tracked::alive == 4);
        rb.reserve_capacity(2); // keep newest 2: 6,7
        assert(rb.capacity() == 2 && rb.size() == 2 && Tracked::alive == 2);
        assert(rb[0].id == 6 && rb[1].id == 7);

        // Move construct & move assign
        RingBuffer<Tracked> rb2(std::move(rb));
        assert(rb2.size() == 2 && rb2[0].id == 6 && rb2[1].id == 7);
        RingBuffer<Tracked> rb3(1);
        rb3.emplace_back(99);
        rb3 = std::move(rb2);
        assert(rb3.size() == 2 && rb3[0].id == 6 && rb3[1].id == 7);
        assert(Tracked::alive == 2);

        // unique_ptr support
        RingBuffer<std::unique_ptr<int>> up(2);
        up.push_back(std::make_unique<int>(11));
        up.push_back(std::make_unique<int>(22));
        up.push_back(std::make_unique<int>(33));
        auto a = up.pop_front();
        auto b = up.pop_front();
        auto c = up.pop_front();
        assert(a && **a == 22 && b && **b == 33 && !c);
    }
    assert(Tracked::alive == 0);
    std::cout << "HIDDEN_OK\\n";
    return 0;
}
''',
        },
        "hidden_cmd": "g++ -std=c++20 -O2 -Wall -Wextra -Werror test_ringbuf.cpp -o test_ringbuf && ./test_ringbuf && g++ -std=c++20 -O2 -Wall -Wextra -Werror test_hidden_ringbuf.cpp -o test_hidden_ringbuf && ./test_hidden_ringbuf",
    },

    # ------------------------------------------------------------------
    # 10. C++20: Multi-Chunk Aligned Bump Arena Allocator
    # ------------------------------------------------------------------
    {
        "id": "cpp_arena",
        "domain": "cpp20",
        "title": "C++20 aligned multi-chunk bump arena allocator",
        "prompt": (
            "Fix `arena.hpp` (compiled with `g++ -std=c++20 -O2 -Wall -Wextra -Werror`).\n"
            "`BumpArena(size_t chunk_size = 4096)`:\n"
            "- `void* allocate(size_t bytes, size_t alignment = alignof(std::max_align_t))`:\n"
            "  - Reject non-power-of-two `alignment` (or `alignment == 0`) with `std::invalid_argument`.\n"
            "  - Returned pointer MUST be aligned to `alignment` (`reinterpret_cast<uintptr_t>(p) % alignment == 0`).\n"
            "  - If `bytes == 0`, still return a valid aligned non-null pointer.\n"
            "  - If the current chunk lacks room (including alignment padding, without integer overflow!), allocate a new chunk "
            "of size `max(chunk_size, bytes + alignment)` and serve from it.\n"
            "- `reset()` rewinds offsets on existing chunks (keeping at least the first chunk, freeing extra chunks or reusing them) "
            "so `bytes_allocated()` resets to 0 and subsequent allocations reuse memory without growing `chunk_count()`.\n"
            "- `bytes_allocated()` returns total requested bytes since last reset; `chunk_count()` returns active allocated chunks.\n"
            "- No memory leaks, proper RAII cleanup, non-copyable, movable."
        ),
        "files": {
            "arena.hpp": '''#pragma once
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

class BumpArena {
public:
    explicit BumpArena(size_t chunk_size = 4096) : chunk_size_(chunk_size), buf_(chunk_size), offset_(0) {}

    void* allocate(size_t bytes, size_t alignment = alignof(std::max_align_t)) {
        (void)alignment;
        if (offset_ + bytes > buf_.size()) return nullptr;
        void* p = buf_.data() + offset_;
        offset_ += bytes;
        total_ += bytes;
        return p;
    }

    void reset() {
        offset_ = 0;
        total_ = 0;
    }

    size_t bytes_allocated() const noexcept { return total_; }
    size_t chunk_count() const noexcept { return 1; }

private:
    size_t chunk_size_;
    std::vector<uint8_t> buf_;
    size_t offset_;
    size_t total_ = 0;
};
''',
            "test_arena.cpp": '''#include "arena.hpp"
#include <cassert>
#include <cstdint>
#include <cstring>
#include <iostream>

int main() {
    BumpArena arena(256);
    void* p1 = arena.allocate(1, 1);
    void* p2 = arena.allocate(16, 64);
    assert(p1 != nullptr && p2 != nullptr);
    assert(reinterpret_cast<uintptr_t>(p2) % 64 == 0);
    std::memset(p2, 0xAB, 16);

    // Oversized allocation larger than chunk_size
    void* big = arena.allocate(1024, 128);
    assert(big != nullptr);
    assert(reinterpret_cast<uintptr_t>(big) % 128 == 0);
    std::memset(big, 0xCD, 1024);
    assert(arena.chunk_count() >= 2);
    assert(arena.bytes_allocated() == 1 + 16 + 1024);

    arena.reset();
    assert(arena.bytes_allocated() == 0);
    void* p3 = arena.allocate(32, 32);
    assert(p3 != nullptr && reinterpret_cast<uintptr_t>(p3) % 32 == 0);
    std::cout << "OK\\n";
    return 0;
}
''',
        },
        "visible_cmd": "g++ -std=c++20 -O2 -Wall -Wextra -Werror test_arena.cpp -o test_arena && ./test_arena",
        "hidden_files": {
            "test_hidden_arena.cpp": '''#include "arena.hpp"
#include <cassert>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

int main() {
    BumpArena a(128);
    bool threw = false;
    try { (void)a.allocate(8, 3); } catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
    threw = false;
    try { (void)a.allocate(8, 0); } catch (const std::invalid_argument&) { threw = true; }
    assert(threw);

    // Zero-byte allocation returns aligned non-null
    void* z = a.allocate(0, 64);
    assert(z != nullptr && reinterpret_cast<uintptr_t>(z) % 64 == 0);

    // Non-overlapping allocations across multiple chunks
    std::vector<uint8_t*> ptrs;
    for (int i = 0; i < 40; ++i) {
        auto* p = static_cast<uint8_t*>(a.allocate(20, 16));
        assert(p != nullptr && reinterpret_cast<uintptr_t>(p) % 16 == 0);
        for (int j = 0; j < 20; ++j) p[j] = static_cast<uint8_t>(i);
        ptrs.push_back(p);
    }
    for (int i = 0; i < 40; ++i) {
        for (int j = 0; j < 20; ++j) assert(ptrs[i][j] == static_cast<uint8_t>(i));
    }

    size_t chunks_before = a.chunk_count();
    a.reset();
    assert(a.bytes_allocated() == 0);
    for (int i = 0; i < 20; ++i) {
        auto* p = static_cast<uint8_t*>(a.allocate(20, 16));
        assert(p != nullptr && reinterpret_cast<uintptr_t>(p) % 16 == 0);
    }
    assert(a.chunk_count() <= chunks_before);

    // Move semantics
    BumpArena b = std::move(a);
    assert(b.bytes_allocated() == 400);
    std::cout << "HIDDEN_OK\\n";
    return 0;
}
''',
        },
        "hidden_cmd": "g++ -std=c++20 -O2 -Wall -Wextra -Werror test_arena.cpp -o test_arena && ./test_arena && g++ -std=c++20 -O2 -Wall -Wextra -Werror test_hidden_arena.cpp -o test_hidden_arena && ./test_hidden_arena",
    },

    # ------------------------------------------------------------------
    # 11. C++20: Strict RFC-8259 JSON Validator & Parser (Numbers, Strings, Nested)
    # ------------------------------------------------------------------
    {
        "id": "cpp_json_num",
        "domain": "cpp20",
        "title": "C++20 strict RFC-8259 JSON parser (surrogates, numbers, nesting)",
        "prompt": (
            "Fix `mini_json.hpp` (compiled with `g++ -std=c++20 -O2 -Wall -Wextra -Werror`).\n"
            "Implement strict RFC-8259 JSON parsing in `parse_json(std::string_view input) -> JsonValue`:\n"
            "- Reject trailing non-whitespace tokens, trailing commas, single quotes, unquoted keys.\n"
            "- Numbers: reject leading zeros (`01`, `-01`), leading `+`, bare `.5` or `1.`, incomplete exponents (`1e+`).\n"
            "- Strings: reject unescaped control chars (`0x00..0x1F`), reject invalid escapes (`\\x`), decode `\\uXXXX` to UTF-8 "
            "INCLUDING UTF-16 surrogate pairs (`\\uD83D\\uDE00` -> 4-byte UTF-8 U+1F600) and reject lone/unpaired surrogates!\n"
            "- Enforce max nesting depth of 64 (throw `JsonError` if exceeded).\n"
            "- Throw `JsonError` (subclass of `std::runtime_error`) on any syntax error."
        ),
        "files": {
            "mini_json.hpp": '''#pragma once
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

struct JsonError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct JsonValue;
using JsonArray = std::vector<JsonValue>;
using JsonObject = std::map<std::string, JsonValue>;

struct JsonValue {
    std::variant<std::nullptr_t, bool, double, std::string, JsonArray, JsonObject> data;

    bool is_null() const { return std::holds_alternative<std::nullptr_t>(data); }
    bool is_bool() const { return std::holds_alternative<bool>(data); }
    bool is_number() const { return std::holds_alternative<double>(data); }
    bool is_string() const { return std::holds_alternative<std::string>(data); }
    bool is_array() const { return std::holds_alternative<JsonArray>(data); }
    bool is_object() const { return std::holds_alternative<JsonObject>(data); }

    bool as_bool() const { return std::get<bool>(data); }
    double as_number() const { return std::get<double>(data); }
    const std::string& as_string() const { return std::get<std::string>(data); }
    const JsonArray& as_array() const { return std::get<JsonArray>(data); }
    const JsonObject& as_object() const { return std::get<JsonObject>(data); }
};

inline JsonValue parse_json(std::string_view) {
    throw JsonError("not implemented");
}
''',
            "test_json.cpp": '''#include "mini_json.hpp"
#include <cassert>
#include <cmath>
#include <iostream>

static bool fails(std::string_view s) {
    try { (void)parse_json(s); return false; } catch (const JsonError&) { return true; }
}

int main() {
    auto v = parse_json(R"({"n": -0.25e2, "ok": true, "nil": null, "arr": [0, 1, "a\\nb", "\\uD83D\\uDE00"]})");
    assert(v.is_object());
    const auto& obj = v.as_object();
    assert(std::abs(obj.at("n").as_number() - (-25.0)) < 1e-9);
    assert(obj.at("ok").as_bool() == true);
    assert(obj.at("nil").is_null());
    const auto& arr = obj.at("arr").as_array();
    assert(arr.size() == 4);
    assert(arr[2].as_string() == "a\\nb");
    assert(arr[3].as_string() == "\\xF0\\x9F\\x98\\x80"); // U+1F600

    assert(fails("01"));
    assert(fails("[1, 2,]"));
    assert(fails(R"("\\uD83D")")); // lone high surrogate
    assert(fails("true false"));
    std::cout << "OK\\n";
    return 0;
}
''',
        },
        "visible_cmd": "g++ -std=c++20 -O2 -Wall -Wextra -Werror test_json.cpp -o test_json && ./test_json",
        "hidden_files": {
            "test_hidden_json.cpp": '''#include "mini_json.hpp"
#include <cassert>
#include <iostream>
#include <string>

static bool fails(std::string_view s) {
    try { (void)parse_json(s); return false; } catch (const JsonError&) { return true; }
}

int main() {
    // Number edge cases
    assert(parse_json("0").as_number() == 0.0);
    assert(parse_json("-0").as_number() == 0.0);
    assert(parse_json("0.5").as_number() == 0.5);
    assert(fails("-01"));
    assert(fails("+1"));
    assert(fails(".5"));
    assert(fails("1."));
    assert(fails("1e"));
    assert(fails("1e+"));
    assert(fails("-"));

    // String escape & UTF-8 codepoint lengths (1,2,3,4 bytes)
    assert(parse_json(R"("\\u0041\\u00E9\\u20AC\\uD83D\\uDE80")").as_string() == "A\\xC3\\xA9\\xE2\\x82\\xAC\\xF0\\x9F\\x9A\\x80");
    assert(fails(std::string("\\"a\\x01b\\"")));  // unescaped control char
    assert(fails(R"("\\uDC00")"));                 // lone low surrogate
    assert(fails(R"("\\uD800\\u0041")"));          // high surrogate followed by non-low
    assert(fails(R"("\\a")"));                     // invalid escape

    // Nesting depth > 64 rejected, depth == 64 accepted
    std::string ok64 = std::string(64, '[') + std::string(64, ']');
    std::string bad65 = std::string(65, '[') + std::string(65, ']');
    assert(parse_json(ok64).is_array());
    assert(fails(bad65));

    // Empty object & array
    assert(parse_json(" { } ").as_object().empty());
    assert(parse_json(" [ ] ").as_array().empty());
    assert(fails(R"({"a":1,})"));
    std::cout << "HIDDEN_OK\\n";
    return 0;
}
''',
        },
        "hidden_cmd": "g++ -std=c++20 -O2 -Wall -Wextra -Werror test_json.cpp -o test_json && ./test_json && g++ -std=c++20 -O2 -Wall -Wextra -Werror test_hidden_json.cpp -o test_hidden_json && ./test_hidden_json",
    },

    # ------------------------------------------------------------------
    # 12. C++20: Half-Open Interval Set (Insert / Subtract / Intersect)
    # ------------------------------------------------------------------
    {
        "id": "cpp_interval_merge",
        "domain": "cpp20",
        "title": "C++20 half-open IntervalSet insert, subtract, contains, span",
        "prompt": (
            "Fix `interval_set.hpp` (compiled with `g++ -std=c++20 -O2 -Wall -Wextra -Werror`).\n"
            "`IntervalSet` maintains sorted, disjoint, coalesced half-open integer intervals `[lo, hi)` (`int64_t`, `lo < hi`):\n"
            "- `add(int64_t lo, int64_t hi)`: ignore if `lo >= hi`; merge overlapping AND touching (`a.hi == b.lo`) intervals.\n"
            "- `remove(int64_t lo, int64_t hi)`: subtract `[lo, hi)` (may shrink, split, or delete intervals). Ignore if `lo >= hi`.\n"
            "- `contains(int64_t x) const`: true iff `x` lies in some `[lo, hi)`.\n"
            "- `contains_range(int64_t lo, int64_t hi) const`: true iff `[lo, hi)` is completely covered (always true if `lo >= hi`).\n"
            "- `total_length() const`: sum of `(hi - lo)` across all intervals.\n"
            "- `intervals() const -> const std::vector<std::pair<int64_t, int64_t>>&` returns canonical sorted disjoint pairs."
        ),
        "files": {
            "interval_set.hpp": '''#pragma once
#include <cstdint>
#include <utility>
#include <vector>

class IntervalSet {
public:
    void add(int64_t lo, int64_t hi) {
        if (lo >= hi) return;
        ivs_.push_back({lo, hi});
    }

    void remove(int64_t lo, int64_t hi) {
        (void)lo; (void)hi;
    }

    bool contains(int64_t x) const {
        for (auto [l, h] : ivs_) if (x >= l && x < h) return true;
        return false;
    }

    bool contains_range(int64_t lo, int64_t hi) const {
        return lo >= hi;
    }

    int64_t total_length() const {
        int64_t s = 0;
        for (auto [l, h] : ivs_) s += (h - l);
        return s;
    }

    const std::vector<std::pair<int64_t, int64_t>>& intervals() const { return ivs_; }

private:
    std::vector<std::pair<int64_t, int64_t>> ivs_;
};
''',
            "test_interval.cpp": '''#include "interval_set.hpp"
#include <cassert>
#include <iostream>

int main() {
    IntervalSet s;
    s.add(10, 20);
    s.add(20, 30); // touching -> coalesces to [10, 30)
    assert(s.intervals().size() == 1);
    assert((s.intervals()[0] == std::pair<int64_t, int64_t>{10, 30}));
    s.remove(15, 25); // splits into [10, 15) and [25, 30)
    assert(s.intervals().size() == 2);
    assert(s.total_length() == 10);
    assert(s.contains(14) && !s.contains(15) && !s.contains(24) && s.contains(25));
    assert(s.contains_range(10, 15) && !s.contains_range(10, 16));
    std::cout << "OK\\n";
    return 0;
}
''',
        },
        "visible_cmd": "g++ -std=c++20 -O2 -Wall -Wextra -Werror test_interval.cpp -o test_interval && ./test_interval",
        "hidden_files": {
            "test_hidden_interval.cpp": '''#include "interval_set.hpp"
#include <cassert>
#include <iostream>

int main() {
    IntervalSet s;
    s.add(5, 5);
    s.add(10, 5);
    assert(s.intervals().empty());

    s.add(-100, -50);
    s.add(0, 10);
    s.add(20, 30);
    s.add(40, 50);
    s.add(5, 45); // bridges [0,10), [20,30), [40,50) -> [0,50)
    assert(s.intervals().size() == 2);
    assert((s.intervals()[0] == std::pair<int64_t, int64_t>{-100, -50}));
    assert((s.intervals()[1] == std::pair<int64_t, int64_t>{0, 50}));
    assert(s.total_length() == 100);

    // Partial & full removals across multiple intervals
    s.remove(-60, 10); // [-100,-60) and [10,50)
    assert(s.intervals().size() == 2);
    assert((s.intervals()[0] == std::pair<int64_t, int64_t>{-100, -60}));
    assert((s.intervals()[1] == std::pair<int64_t, int64_t>{10, 50}));
    assert(s.contains_range(10, 50));
    assert(!s.contains_range(9, 50));
    assert(s.contains_range(10, 10));

    s.remove(-1000, 1000);
    assert(s.intervals().empty() && s.total_length() == 0);
    std::cout << "HIDDEN_OK\\n";
    return 0;
}
''',
        },
        "hidden_cmd": "g++ -std=c++20 -O2 -Wall -Wextra -Werror test_interval.cpp -o test_interval && ./test_interval && g++ -std=c++20 -O2 -Wall -Wextra -Werror test_hidden_interval.cpp -o test_hidden_interval && ./test_hidden_interval",
    },

    # ------------------------------------------------------------------
    # 13. C++20: Strict UTF-8 Validator, Codepoint Counter & Safe Truncator
    # ------------------------------------------------------------------
    {
        "id": "cpp_utf8_slice",
        "domain": "cpp20",
        "title": "C++20 strict UTF-8 validation & byte-safe truncation",
        "prompt": (
            "Fix `utf8_util.hpp` (compiled with `g++ -std=c++20 -O2 -Wall -Wextra -Werror`):\n"
            "- `bool is_valid_utf8(std::string_view s)`: strict RFC-3629 validation! Must reject:\n"
            "  - Truncated multibyte sequences, stray continuation bytes (`0x80..0xBF`), invalid lead bytes (`0xC0, 0xC1, 0xF5..0xFF`).\n"
            "  - Overlong encodings (e.g. `0xE0 0x80..0x9F`, `0xF0 0x80..0x8F`).\n"
            "  - UTF-16 surrogates (`U+D800..U+DFFF`, i.e., `0xED 0xA0..0xBF`).\n"
            "  - Codepoints > `U+10FFFF` (`0xF4 0x90..0xBF`).\n"
            "- `std::optional<size_t> count_codepoints(std::string_view s)`: returns `std::nullopt` if invalid UTF-8, else exact codepoint count.\n"
            "- `std::string_view truncate_utf8_bytes(std::string_view s, size_t max_bytes)`: assuming valid UTF-8, returns the longest prefix "
            "of `s` whose byte length is `<= max_bytes` and does NOT split a multibyte codepoint."
        ),
        "files": {
            "utf8_util.hpp": '''#pragma once
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>

inline bool is_valid_utf8(std::string_view s) {
    for (unsigned char c : s) {
        if (c == 0xFF) return false;
    }
    return true;
}

inline std::optional<size_t> count_codepoints(std::string_view s) {
    if (!is_valid_utf8(s)) return std::nullopt;
    return s.size();
}

inline std::string_view truncate_utf8_bytes(std::string_view s, size_t max_bytes) {
    if (s.size() <= max_bytes) return s;
    return s.substr(0, max_bytes);
}
''',
            "test_utf8.cpp": '''#include "utf8_util.hpp"
#include <cassert>
#include <iostream>

int main() {
    std::string_view good = "Hi \\xC3\\xA9 \\xE2\\x82\\xAC \\xF0\\x9F\\x98\\x80"; // 1+1+1 + 1 + 1 + 1 + 1 + 1 = 8 cp, 14 bytes
    assert(is_valid_utf8(good));
    assert(count_codepoints(good) == 8);

    // Truncate inside 4-byte emoji (starts at byte 10, len 4)
    assert(truncate_utf8_bytes(good, 13) == good.substr(0, 10));
    assert(truncate_utf8_bytes(good, 14) == good);
    assert(truncate_utf8_bytes(good, 4) == "Hi ");

    // Overlong NUL and UTF-16 surrogate must be rejected
    assert(!is_valid_utf8("\\xC0\\x80"));
    assert(!is_valid_utf8("\\xED\\xA0\\x80"));
    assert(!count_codepoints("\\xED\\xA0\\x80").has_value());
    std::cout << "OK\\n";
    return 0;
}
''',
        },
        "visible_cmd": "g++ -std=c++20 -O2 -Wall -Wextra -Werror test_utf8.cpp -o test_utf8 && ./test_utf8",
        "hidden_files": {
            "test_hidden_utf8.cpp": '''#include "utf8_util.hpp"
#include <cassert>
#include <iostream>

int main() {
    assert(is_valid_utf8(""));
    assert(count_codepoints("") == 0);
    assert(truncate_utf8_bytes("abc", 0) == "");
    assert(truncate_utf8_bytes("\\xF0\\x9F\\x98\\x80", 3) == "");
    assert(truncate_utf8_bytes("\\xF0\\x9F\\x98\\x80", 4) == "\\xF0\\x9F\\x98\\x80");

    // Boundary valid codepoints: U+007F, U+0080, U+07FF, U+0800, U+D7FF, U+E000, U+FFFF, U+10000, U+10FFFF
    assert(is_valid_utf8("\\x7F"));
    assert(is_valid_utf8("\\xC2\\x80"));
    assert(is_valid_utf8("\\xDF\\xBF"));
    assert(is_valid_utf8("\\xE0\\xA0\\x80"));
    assert(is_valid_utf8("\\xED\\x9F\\xBF"));
    assert(is_valid_utf8("\\xEE\\x80\\x80"));
    assert(is_valid_utf8("\\xEF\\xBF\\xBF"));
    assert(is_valid_utf8("\\xF0\\x90\\x80\\x80"));
    assert(is_valid_utf8("\\xF4\\x8F\\xBF\\xBF"));

    // Invalid boundaries
    assert(!is_valid_utf8("\\x80"));                 // stray cont
    assert(!is_valid_utf8("\\xC1\\xBF"));            // overlong 2-byte
    assert(!is_valid_utf8("\\xE0\\x9F\\xBF"));       // overlong 3-byte
    assert(!is_valid_utf8("\\xED\\xBF\\xBF"));       // surrogate U+DFFF
    assert(!is_valid_utf8("\\xF0\\x8F\\xBF\\xBF"));  // overlong 4-byte
    assert(!is_valid_utf8("\\xF4\\x90\\x80\\x80"));  // U+110000 (> max)
    assert(!is_valid_utf8("\\xF5\\x80\\x80\\x80"));  // invalid lead
    assert(!is_valid_utf8("\\xE2\\x82"));            // truncated 3-byte
    std::cout << "HIDDEN_OK\\n";
    return 0;
}
''',
        },
        "hidden_cmd": "g++ -std=c++20 -O2 -Wall -Wextra -Werror test_utf8.cpp -o test_utf8 && ./test_utf8 && g++ -std=c++20 -O2 -Wall -Wextra -Werror test_hidden_utf8.cpp -o test_hidden_utf8 && ./test_hidden_utf8",
    },

    # ------------------------------------------------------------------
    # 14. C++20: Recursive-Descent Arithmetic Expression Evaluator
    # ------------------------------------------------------------------
    {
        "id": "cpp_expr_eval",
        "domain": "cpp20",
        "title": "C++20 expression parser (precedence, right-assoc ^, unary -, errors)",
        "prompt": (
            "Fix `expr_eval.hpp` (compiled with `g++ -std=c++20 -O2 -Wall -Wextra -Werror`).\n"
            "Implement `double eval_expr(std::string_view expr)` supporting:\n"
            "- Floating-point & integer literals (e.g. `42`, `3.14`, `.5`, `1e-2`).\n"
            "- Operators with standard mathematical precedence:\n"
            "  1. Parentheses `(...)`\n"
            "  2. Exponentiation `^` (RIGHT-associative: `2^3^2 == 2^(3^2) == 512`)\n"
            "  3. Unary `+` and `-` (NOTE: `-2^2 == -(2^2) == -4`, while `(-2)^2 == 4`, and `2^-3 == 0.125`!)\n"
            "  4. Multiplication `*`, division `/` (left-associative)\n"
            "  5. Addition `+`, subtraction `-` (left-associative)\n"
            "- Throw `EvalError` (subclass of `std::runtime_error`) on syntax errors, empty input, mismatched parens, "
            "trailing garbage, or division by zero (`b == 0.0`)."
        ),
        "files": {
            "expr_eval.hpp": '''#pragma once
#include <stdexcept>
#include <string_view>

struct EvalError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

inline double eval_expr(std::string_view) {
    throw EvalError("not implemented");
}
''',
            "test_expr.cpp": '''#include "expr_eval.hpp"
#include <cassert>
#include <cmath>
#include <iostream>

static bool near(double a, double b) { return std::abs(a - b) < 1e-9; }
static bool fails(std::string_view s) {
    try { (void)eval_expr(s); return false; } catch (const EvalError&) { return true; }
}

int main() {
    assert(near(eval_expr("2 + 3 * 4"), 14.0));
    assert(near(eval_expr("(2 + 3) * 4"), 20.0));
    assert(near(eval_expr("2 ^ 3 ^ 2"), 512.0));
    assert(near(eval_expr("-2 ^ 2"), -4.0));
    assert(near(eval_expr("(-2) ^ 2"), 4.0));
    assert(near(eval_expr("2 ^ -3"), 0.125));
    assert(fails("1 / (2 - 2)"));
    assert(fails("2 + * 3"));
    std::cout << "OK\\n";
    return 0;
}
''',
        },
        "visible_cmd": "g++ -std=c++20 -O2 -Wall -Wextra -Werror test_expr.cpp -o test_expr && ./test_expr",
        "hidden_files": {
            "test_hidden_expr.cpp": '''#include "expr_eval.hpp"
#include <cassert>
#include <cmath>
#include <iostream>

static bool near(double a, double b) { return std::abs(a - b) < 1e-9; }
static bool fails(std::string_view s) {
    try { (void)eval_expr(s); return false; } catch (const EvalError&) { return true; }
}

int main() {
    assert(near(eval_expr("--5"), 5.0));
    assert(near(eval_expr("+-+3.5"), -3.5));
    assert(near(eval_expr("10 - 3 - 2"), 5.0));
    assert(near(eval_expr("24 / 6 / 2"), 2.0));
    assert(near(eval_expr("2 ^ -2 ^ 2"), 0.0625)); // 2 ^ (-(2^2)) = 2^-4 = 1/16
    assert(near(eval_expr(".5 + 1.5e1"), 15.5));
    assert(near(eval_expr("((1 + 2) * (3 + 4)) / 7"), 3.0));
    assert(fails(""));
    assert(fails("   "));
    assert(fails("(1 + 2"));
    assert(fails("1 + 2)"));
    assert(fails("1 2"));
    assert(fails("2 ^"));
    std::cout << "HIDDEN_OK\\n";
    return 0;
}
''',
        },
        "hidden_cmd": "g++ -std=c++20 -O2 -Wall -Wextra -Werror test_expr.cpp -o test_expr && ./test_expr && g++ -std=c++20 -O2 -Wall -Wextra -Werror test_hidden_expr.cpp -o test_hidden_expr && ./test_hidden_expr",
    },
]
