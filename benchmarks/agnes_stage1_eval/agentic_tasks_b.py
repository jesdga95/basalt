#!/usr/bin/env python3
"""Stage 1 Part B: Agentic Multi-Turn Coding Tasks (15-20: 3 SQL/SQLite + 3 Ops/CLI)."""
from __future__ import annotations

TASKS_B: list[dict] = [
    # ------------------------------------------------------------------
    # 15. SQL/SQLite: Cohort Retention & Deduplicated Net Revenue
    # ------------------------------------------------------------------
    {
        "id": "sql_cohort_retention",
        "domain": "sql",
        "title": "SQLite cohort retention & deduplicated net revenue query",
        "prompt": (
            "Fix `analytics.py` (using SQLite SQL queries). Schema:\n"
            "- `users(user_id INT PK, signup_month TEXT)` (format `'YYYY-MM'`)\n"
            "- `orders(order_id INT PK, user_id INT, order_month TEXT, status TEXT, gross_cents INT)`\n"
            "- `refunds(refund_id INT PK, order_id INT, refund_cents INT)` (an order can have 0, 1, or MULTIPLE partial refunds!)\n"
            "Requirements for `cohort_report(conn) -> list[dict]`:\n"
            "- Only consider orders with `status = 'completed'` (exclude `'cancelled'` and `'pending'`).\n"
            "- Net revenue of a completed order is `max(0, gross_cents - coalesce(sum(refund_cents), 0))`. "
            "Watch out for fan-out duplication when joining `orders` with multiple `refunds`!\n"
            "- Only include orders where `order_month >= signup_month`.\n"
            "- Return one row per `(cohort_month, month_offset)` where `month_offset = (order_year - signup_year)*12 + (order_m - signup_m)` "
            "for every pair that has at least 1 active buyer (a user with `>= 1` completed order with net revenue > 0 in that month), "
            "ordered by `(cohort_month ASC, month_offset ASC)`:\n"
            "  `{'cohort_month': str, 'month_offset': int, 'cohort_size': int, 'active_users': int, 'net_revenue_cents': int}`\n"
            "- `cohort_size` is the total number of signed-up users in that `cohort_month` (even those who never ordered!)."
        ),
        "files": {
            "analytics.py": '''import sqlite3


def cohort_report(conn: sqlite3.Connection) -> list[dict]:
    sql = """
    SELECT
        u.signup_month AS cohort_month,
        0 AS month_offset,
        COUNT(DISTINCT u.user_id) AS cohort_size,
        COUNT(DISTINCT o.user_id) AS active_users,
        COALESCE(SUM(o.gross_cents - COALESCE(r.refund_cents, 0)), 0) AS net_revenue_cents
    FROM users u
    JOIN orders o ON o.user_id = u.user_id
    LEFT JOIN refunds r ON r.order_id = o.order_id
    GROUP BY u.signup_month
    ORDER BY u.signup_month
    """
    cur = conn.execute(sql)
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, row)) for row in cur.fetchall()]
''',
            "test_analytics.py": '''import sqlite3
from analytics import cohort_report


def make_db():
    conn = sqlite3.connect(":memory:")
    conn.executescript("""
        CREATE TABLE users(user_id INT PRIMARY KEY, signup_month TEXT);
        CREATE TABLE orders(order_id INT PRIMARY KEY, user_id INT, order_month TEXT, status TEXT, gross_cents INT);
        CREATE TABLE refunds(refund_id INT PRIMARY KEY, order_id INT, refund_cents INT);

        INSERT INTO users VALUES (1, '2025-01'), (2, '2025-01'), (3, '2025-01'), (4, '2025-02');
        -- user 1: order 100 in Jan (1000c) with TWO partial refunds (200 + 100 = 300 -> net 700)
        INSERT INTO orders VALUES (100, 1, '2025-01', 'completed', 1000);
        INSERT INTO refunds VALUES (1, 100, 200), (2, 100, 100);
        -- user 2: fully refunded order in Jan (net 0 -> NOT active!) + completed order in Feb (500c)
        INSERT INTO orders VALUES (101, 2, '2025-01', 'completed', 400);
        INSERT INTO refunds VALUES (3, 101, 400);
        INSERT INTO orders VALUES (102, 2, '2025-02', 'completed', 500);
        -- user 3: cancelled order only (never active, still counts in cohort_size=3!)
        INSERT INTO orders VALUES (103, 3, '2025-01', 'cancelled', 999);
        -- user 4: signed up Feb, ordered Feb
        INSERT INTO orders VALUES (104, 4, '2025-02', 'completed', 300);
    """)
    return conn


def test_cohort_report():
    rows = cohort_report(make_db())
    assert rows == [
        {"cohort_month": "2025-01", "month_offset": 0, "cohort_size": 3, "active_users": 1, "net_revenue_cents": 700},
        {"cohort_month": "2025-01", "month_offset": 1, "cohort_size": 3, "active_users": 1, "net_revenue_cents": 500},
        {"cohort_month": "2025-02", "month_offset": 0, "cohort_size": 1, "active_users": 1, "net_revenue_cents": 300},
    ]
''',
        },
        "visible_cmd": "pytest -q test_analytics.py",
        "hidden_files": {
            "test_hidden_analytics.py": '''import sqlite3
from analytics import cohort_report


def test_year_boundary_overrefund_and_pre_signup():
    conn = sqlite3.connect(":memory:")
    conn.executescript("""
        CREATE TABLE users(user_id INT PRIMARY KEY, signup_month TEXT);
        CREATE TABLE orders(order_id INT PRIMARY KEY, user_id INT, order_month TEXT, status TEXT, gross_cents INT);
        CREATE TABLE refunds(refund_id INT PRIMARY KEY, order_id INT, refund_cents INT);

        INSERT INTO users VALUES (1, '2024-11'), (2, '2024-11');
        -- pre-signup order must be ignored
        INSERT INTO orders VALUES (1, 1, '2024-10', 'completed', 500);
        -- over-refund clamped to 0, must not subtract from another order!
        INSERT INTO orders VALUES (2, 1, '2025-02', 'completed', 100);
        INSERT INTO refunds VALUES (10, 2, 150);
        INSERT INTO orders VALUES (3, 1, '2025-02', 'completed', 250);
        -- pending ignored
        INSERT INTO orders VALUES (4, 2, '2025-02', 'pending', 800);
    """)
    rows = cohort_report(conn)
    # 2024-11 -> 2025-02 is month_offset = 3
    assert rows == [
        {"cohort_month": "2024-11", "month_offset": 3, "cohort_size": 2, "active_users": 1, "net_revenue_cents": 250},
    ]
''',
        },
        "hidden_cmd": "pytest -q test_analytics.py test_hidden_analytics.py",
    },

    # ------------------------------------------------------------------
    # 16. SQL/SQLite: Recursive CTE Hierarchy with Cycle Protection & Rollup
    # ------------------------------------------------------------------
    {
        "id": "sql_hierarchy_cte",
        "domain": "sql",
        "title": "SQLite recursive CTE subtree rollup & cycle detection",
        "prompt": (
            "Fix `org_tree.py` working on SQLite table `nodes(id INT PK, parent_id INT NULL, name TEXT, budget INT)`:\n"
            "- `subtree_summary(conn, root_id: int) -> list[dict]` returns all nodes reachable from `root_id` (inclusive), "
            "ordered by `path ASC`, each dict containing:\n"
            "  - `id`: int\n"
            "  - `name`: str\n"
            "  - `depth`: int (`0` for `root_id`)\n"
            "  - `path`: str (slash-joined names from root, e.g. `'Eng/Core/CUDA'`)\n"
            "  - `own_budget`: int\n"
            "  - `subtree_budget`: int (sum of `budget` of this node AND all its descendants)\n"
            "- Cycle protection: if the reachable graph from `root_id` contains a cycle, raise `HierarchyCycleError(ValueError)` "
            "(do NOT hang infinitely!).\n"
            "- If `root_id` does not exist, return `[]`."
        ),
        "files": {
            "org_tree.py": '''import sqlite3


class HierarchyCycleError(ValueError):
    pass


def subtree_summary(conn: sqlite3.Connection, root_id: int) -> list[dict]:
    cur = conn.execute("SELECT id, name, budget FROM nodes WHERE id = ?", (root_id,))
    row = cur.fetchone()
    if not row:
        return []
    return [{
        "id": row[0], "name": row[1], "depth": 0, "path": row[1],
        "own_budget": row[2], "subtree_budget": row[2],
    }]
''',
            "test_org_tree.py": '''import sqlite3
import pytest
from org_tree import subtree_summary, HierarchyCycleError


def test_subtree_rollup():
    conn = sqlite3.connect(":memory:")
    conn.executescript("""
        CREATE TABLE nodes(id INT PRIMARY KEY, parent_id INT, name TEXT, budget INT);
        INSERT INTO nodes VALUES
            (1, NULL, 'Eng', 100),
            (2, 1, 'Core', 50),
            (3, 1, 'UI', 30),
            (4, 2, 'CUDA', 200),
            (5, NULL, 'Sales', 999);
    """)
    res = subtree_summary(conn, 1)
    assert res == [
        {"id": 1, "name": "Eng",  "depth": 0, "path": "Eng",           "own_budget": 100, "subtree_budget": 380},
        {"id": 2, "name": "Core", "depth": 1, "path": "Eng/Core",      "own_budget": 50,  "subtree_budget": 250},
        {"id": 4, "name": "CUDA", "depth": 2, "path": "Eng/Core/CUDA", "own_budget": 200, "subtree_budget": 200},
        {"id": 3, "name": "UI",   "depth": 1, "path": "Eng/UI",        "own_budget": 30,  "subtree_budget": 30},
    ]


def test_cycle_raises():
    conn = sqlite3.connect(":memory:")
    conn.executescript("""
        CREATE TABLE nodes(id INT PRIMARY KEY, parent_id INT, name TEXT, budget INT);
        INSERT INTO nodes VALUES (1, 2, 'A', 10), (2, 1, 'B', 20);
    """)
    with pytest.raises(HierarchyCycleError):
        subtree_summary(conn, 1)
''',
        },
        "visible_cmd": "pytest -q test_org_tree.py",
        "hidden_files": {
            "test_hidden_org_tree.py": '''import sqlite3
import pytest
from org_tree import subtree_summary, HierarchyCycleError


def test_unrelated_cycle_does_not_break_clean_subtree():
    conn = sqlite3.connect(":memory:")
    conn.executescript("""
        CREATE TABLE nodes(id INT PRIMARY KEY, parent_id INT, name TEXT, budget INT);
        INSERT INTO nodes VALUES
            (10, NULL, 'Clean', 5),
            (11, 10, 'Child', 7),
            (99, 98, 'Bad1', 1),
            (98, 99, 'Bad2', 1);
    """)
    res = subtree_summary(conn, 10)
    assert [r["subtree_budget"] for r in res] == [12, 7]
    assert subtree_summary(conn, 777) == []


def test_deep_cycle_and_self_loop():
    conn = sqlite3.connect(":memory:")
    conn.executescript("""
        CREATE TABLE nodes(id INT PRIMARY KEY, parent_id INT, name TEXT, budget INT);
        INSERT INTO nodes VALUES (1, NULL, 'R', 1), (2, 1, 'A', 1), (3, 2, 'B', 1);
        UPDATE nodes SET parent_id = 3 WHERE id = 1;
    """)
    with pytest.raises(HierarchyCycleError):
        subtree_summary(conn, 1)

    conn2 = sqlite3.connect(":memory:")
    conn2.executescript("""
        CREATE TABLE nodes(id INT PRIMARY KEY, parent_id INT, name TEXT, budget INT);
        INSERT INTO nodes VALUES (1, 1, 'Self', 10);
    """)
    with pytest.raises(HierarchyCycleError):
        subtree_summary(conn2, 1)
''',
        },
        "hidden_cmd": "pytest -q test_org_tree.py test_hidden_org_tree.py",
    },

    # ------------------------------------------------------------------
    # 17. SQL/SQLite: Warehouse Order Allocation with Atomicity & Backorders
    # ------------------------------------------------------------------
    {
        "id": "sql_inventory_tx",
        "domain": "sql",
        "title": "SQLite warehouse order fulfillment, multi-warehouse split & rollback",
        "prompt": (
            "Fix `warehouse.py` backed by SQLite:\n"
            "Tables (created by `init_schema(conn)`):\n"
            "- `stock(sku TEXT, warehouse TEXT, priority INT, qty INT CHECK(qty >= 0), PRIMARY KEY(sku, warehouse))`\n"
            "- `allocations(order_id TEXT, sku TEXT, warehouse TEXT, qty INT)`\n"
            "- `backorders(order_id TEXT, sku TEXT, qty INT)`\n"
            "Implement `fulfill_order(conn, order_id: str, items: dict[str, int], allow_backorder: bool = False) -> dict`:\n"
            "- `items` maps `sku -> requested_qty` (must be positive int, else `ValueError`).\n"
            "- For each SKU, draw stock from warehouses ordered by `(priority ASC, warehouse ASC)`.\n"
            "- If `allow_backorder=False` and ANY SKU in `items` has insufficient total stock across warehouses, "
            "ROLL BACK the entire order (no stock decremented, no allocations/backorders written) and raise `OutOfStockError(ValueError)`!\n"
            "- If `allow_backorder=True`, allocate all available stock across warehouses and insert the remaining shortfall into `backorders`.\n"
            "- Idempotent on `order_id`: if `order_id` was already fulfilled (exists in `allocations` or `backorders`), "
            "raise `DuplicateOrderError(ValueError)` without modifying stock.\n"
            "- Return `{'order_id': order_id, 'allocated': {sku: [(wh, qty), ...]}, 'backordered': {sku: qty}}` "
            "(omit SKUs with 0 backordered from `'backordered'`)."
        ),
        "files": {
            "warehouse.py": '''import sqlite3


class OutOfStockError(ValueError):
    pass


class DuplicateOrderError(ValueError):
    pass


def init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS stock(
            sku TEXT NOT NULL,
            warehouse TEXT NOT NULL,
            priority INT NOT NULL,
            qty INT NOT NULL CHECK(qty >= 0),
            PRIMARY KEY(sku, warehouse)
        );
        CREATE TABLE IF NOT EXISTS allocations(
            order_id TEXT NOT NULL,
            sku TEXT NOT NULL,
            warehouse TEXT NOT NULL,
            qty INT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS backorders(
            order_id TEXT NOT NULL,
            sku TEXT NOT NULL,
            qty INT NOT NULL
        );
    """)


def fulfill_order(conn: sqlite3.Connection, order_id: str, items: dict[str, int], allow_backorder: bool = False) -> dict:
    allocated = {}
    for sku, req in items.items():
        rows = conn.execute(
            "SELECT warehouse, qty FROM stock WHERE sku = ? ORDER BY warehouse", (sku,)
        ).fetchall()
        rem = req
        allocated[sku] = []
        for wh, qty in rows:
            take = min(rem, qty)
            if take > 0:
                conn.execute("UPDATE stock SET qty = qty - ? WHERE sku = ? AND warehouse = ?", (take, sku, wh))
                conn.execute("INSERT INTO allocations VALUES (?, ?, ?, ?)", (order_id, sku, wh, take))
                allocated[sku].append((wh, take))
                rem -= take
        if rem > 0:
            raise OutOfStockError(sku)
    conn.commit()
    return {"order_id": order_id, "allocated": allocated, "backordered": {}}
''',
            "test_warehouse.py": '''import sqlite3
import pytest
from warehouse import init_schema, fulfill_order, OutOfStockError, DuplicateOrderError


def setup_db():
    conn = sqlite3.connect(":memory:")
    init_schema(conn)
    conn.executemany("INSERT INTO stock VALUES (?, ?, ?, ?)", [
        ("GPU", "EU", 1, 3),
        ("GPU", "US", 2, 5),
        ("RAM", "EU", 1, 2),
    ])
    conn.commit()
    return conn


def test_atomic_rollback_on_second_sku():
    conn = setup_db()
    with pytest.raises(OutOfStockError):
        fulfill_order(conn, "o1", {"GPU": 4, "RAM": 5}, allow_backorder=False)
    # GPU stock must NOT have been touched!
    eu_gpu = conn.execute("SELECT qty FROM stock WHERE sku='GPU' AND warehouse='EU'").fetchone()[0]
    assert eu_gpu == 3
    assert conn.execute("SELECT COUNT(*) FROM allocations").fetchone()[0] == 0


def test_priority_and_backorder():
    conn = setup_db()
    res = fulfill_order(conn, "o2", {"GPU": 5, "RAM": 4}, allow_backorder=True)
    assert res["allocated"]["GPU"] == [("EU", 3), ("US", 2)]
    assert res["allocated"]["RAM"] == [("EU", 2)]
    assert res["backordered"] == {"RAM": 2}
    with pytest.raises(DuplicateOrderError):
        fulfill_order(conn, "o2", {"GPU": 1}, allow_backorder=True)
''',
        },
        "visible_cmd": "pytest -q test_warehouse.py",
        "hidden_files": {
            "test_hidden_warehouse.py": '''import sqlite3
import pytest
from warehouse import init_schema, fulfill_order, OutOfStockError, DuplicateOrderError


def test_priority_tie_break_and_zero_stock_backorder():
    conn = sqlite3.connect(":memory:")
    init_schema(conn)
    conn.executemany("INSERT INTO stock VALUES (?, ?, ?, ?)", [
        ("SSD", "W_B", 1, 2),
        ("SSD", "W_A", 1, 2),
        ("SSD", "W_C", 0, 1),
    ])
    conn.commit()
    res = fulfill_order(conn, "ord1", {"SSD": 4, "NEW_SKU": 3}, allow_backorder=True)
    assert res["allocated"]["SSD"] == [("W_C", 1), ("W_A", 2), ("W_B", 1)]
    assert res["allocated"]["NEW_SKU"] == []
    assert res["backordered"] == {"NEW_SKU": 3}

    # Duplicate check when order only had backorders
    res2 = fulfill_order(conn, "ord_bo", {"UNKNOWN": 2}, allow_backorder=True)
    assert res2["backordered"] == {"UNKNOWN": 2}
    with pytest.raises(DuplicateOrderError):
        fulfill_order(conn, "ord_bo", {"SSD": 1}, allow_backorder=True)

    with pytest.raises(ValueError):
        fulfill_order(conn, "ord_bad", {"SSD": 0})
''',
        },
        "hidden_cmd": "pytest -q test_warehouse.py test_hidden_warehouse.py",
    },

    # ------------------------------------------------------------------
    # 18. Ops/CLI: Multi-Format Structured Log Correlator & Latency Percentiles
    # ------------------------------------------------------------------
    {
        "id": "ops_log_correlator",
        "domain": "ops",
        "title": "Mixed JSONL + text log parser with multiline stacktraces & percentiles",
        "prompt": (
            "Fix `log_analyzer.py` to analyze mixed server logs:\n"
            "`analyze_logs(lines: list[str], start_ts: str | None = None, end_ts: str | None = None) -> dict`:\n"
            "- Supports TWO record formats in the same stream:\n"
            "  1. JSONL line: `{\"ts\": \"2026-01-01T10:00:00Z\", \"endpoint\": \"/api/chat\", \"status\": 200, \"latency_ms\": 42.5}`\n"
            "  2. Key-value text line: `2026-01-01T10:00:01Z INFO endpoint=/api/chat status=500 latency_ms=120.0 msg=\"boom\"`\n"
            "- Multiline stacktrace lines (lines not starting with `{` or an ISO-8601 timestamp) belong to the preceding record and must be ignored without crashing or losing records.\n"
            "- Optional inclusive ISO-8601 UTC window filter `[start_ts, end_ts]` (comparing parsed UTC timestamps, supporting both `Z` and `+00:00` or offset timestamps!).\n"
            "- Return per-endpoint stats sorted by endpoint name:\n"
            "  `{endpoint: {'count': int, 'errors': int, 'p50_ms': float, 'p95_ms': float, 'p99_ms': float}}`\n"
            "  where `errors` counts `status >= 500`, and percentiles use nearest-rank method: "
            "`sorted_vals[max(0, math.ceil(p / 100 * n) - 1)]`."
        ),
        "files": {
            "log_analyzer.py": '''import json


def analyze_logs(lines: list[str], start_ts: str | None = None, end_ts: str | None = None) -> dict:
    out = {}
    for line in lines:
        rec = json.loads(line)
        ep = rec["endpoint"]
        out.setdefault(ep, []).append(rec["latency_ms"])
    return out
''',
            "test_logs.py": '''from log_analyzer import analyze_logs


def test_mixed_formats_and_stacktrace():
    lines = [
        '{"ts": "2026-01-01T10:00:00Z", "endpoint": "/chat", "status": 200, "latency_ms": 10.0}',
        '2026-01-01T10:00:05Z ERROR endpoint=/chat status=502 latency_ms=90.0 msg="upstream timeout"',
        'Traceback (most recent call last):',
        '  File "app.py", line 42, in handle',
        '    raise TimeoutError()',
        '{"ts": "2026-01-01T10:00:10+00:00", "endpoint": "/chat", "status": 200, "latency_ms": 50.0}',
        '2026-01-01T10:05:00Z INFO endpoint=/health status=200 latency_ms=2.0',
    ]
    res = analyze_logs(lines, start_ts="2026-01-01T10:00:00Z", end_ts="2026-01-01T10:01:00Z")
    assert list(res.keys()) == ["/chat"]
    assert res["/chat"] == {
        "count": 3,
        "errors": 1,
        "p50_ms": 50.0,
        "p95_ms": 90.0,
        "p99_ms": 90.0,
    }
''',
        },
        "visible_cmd": "pytest -q test_logs.py",
        "hidden_files": {
            "test_hidden_logs.py": '''from log_analyzer import analyze_logs


def test_timezone_offset_and_percentiles_100():
    lines = []
    for i in range(1, 101):
        if i % 2 == 0:
            lines.append(f'{{"ts": "2026-03-01T12:00:00+02:00", "endpoint": "/v1/run", "status": {500 if i > 90 else 200}, "latency_ms": {float(i)}}}')
        else:
            lines.append(f'2026-03-01T10:00:00Z INFO endpoint=/v1/run status={404 if i == 1 else 200} latency_ms={float(i)}')
    # 12:00:00+02:00 == 10:00:00Z -> all 100 are in window
    res = analyze_logs(lines, start_ts="2026-03-01T10:00:00Z", end_ts="2026-03-01T10:00:00Z")
    s = res["/v1/run"]
    assert s["count"] == 100
    assert s["errors"] == 5  # even numbers > 90: 92,94,96,98,100 (404 is NOT >= 500)
    assert s["p50_ms"] == 50.0
    assert s["p95_ms"] == 95.0
    assert s["p99_ms"] == 99.0


def test_malformed_lines_skipped():
    lines = [
        "random boot banner",
        "{not valid json",
        '2026-01-01T00:00:00Z INFO endpoint=/ok status=200 latency_ms=12.5',
    ]
    res = analyze_logs(lines)
    assert res == {"/ok": {"count": 1, "errors": 0, "p50_ms": 12.5, "p95_ms": 12.5, "p99_ms": 12.5}}
''',
        },
        "hidden_cmd": "pytest -q test_logs.py test_hidden_logs.py",
    },

    # ------------------------------------------------------------------
    # 19. Ops/CLI: Incremental Build / Makefile Dependency Planner
    # ------------------------------------------------------------------
    {
        "id": "ops_makefile_deps",
        "domain": "ops",
        "title": "Incremental build planner with .PHONY, diamond deps & mtime propagation",
        "prompt": (
            "Fix `build_plan.py` which parses a mini-Makefile and determines the minimal ordered list of targets "
            "that must be rebuilt for a requested `goal`:\n"
            "- Syntax: `target: dep1 dep2 ...` (blank lines and `#` comments ignored). Special rule `.PHONY: t1 t2` marks phony targets.\n"
            "- `plan_build(makefile: str, goal: str, mtimes: dict[str, float]) -> list[str]`:\n"
            "  - `mtimes` maps existing file paths to modification timestamps (missing key = file does not exist).\n"
            "  - A target MUST be rebuilt if ANY of:\n"
            "    1. It is `.PHONY`, OR\n"
            "    2. It does not exist in `mtimes`, OR\n"
            "    3. Any of its dependencies is being rebuilt in this plan, OR\n"
            "    4. Any of its existing dependencies has `mtime > target_mtime`.\n"
            "  - If a leaf dependency has no rule AND is not in `mtimes`, raise `MissingSourceError(FileNotFoundError)`.\n"
            "  - Raise `BuildCycleError(ValueError)` on cyclic dependencies reachable from `goal`, and `UnknownTargetError(KeyError)` if `goal` has no rule and is not an existing file.\n"
            "  - Each rebuilt target appears ONCE in topological order (deps before dependents; deterministic left-to-right dep order)."
        ),
        "files": {
            "build_plan.py": '''class MissingSourceError(FileNotFoundError):
    pass


class BuildCycleError(ValueError):
    pass


class UnknownTargetError(KeyError):
    pass


def plan_build(makefile: str, goal: str, mtimes: dict[str, float]) -> list[str]:
    return [goal]
''',
            "test_build_plan.py": '''import pytest
from build_plan import plan_build, MissingSourceError, BuildCycleError, UnknownTargetError


MF = """
.PHONY: all clean
all: app
app: main.o util.o
main.o: main.cpp util.h
util.o: util.cpp util.h
clean:
"""


def test_incremental_header_change():
    # util.h touched at t=20 -> main.o(10) and util.o(15) both stale -> app(18) stale -> all(.PHONY)
    mtimes = {"main.cpp": 5, "util.cpp": 5, "util.h": 20, "main.o": 10, "util.o": 15, "app": 18}
    assert plan_build(MF, "all", mtimes) == ["main.o", "util.o", "app", "all"]


def test_up_to_date_file_target():
    mtimes = {"main.cpp": 5, "util.cpp": 5, "util.h": 5, "main.o": 10, "util.o": 10, "app": 15}
    assert plan_build(MF, "app", mtimes) == []
    # But phony goal `all` still runs itself even when app is up to date
    assert plan_build(MF, "all", mtimes) == ["all"]


def test_missing_source_and_cycle():
    with pytest.raises(MissingSourceError):
        plan_build(MF, "app", {"main.cpp": 5})
    with pytest.raises(BuildCycleError):
        plan_build("a: b\\nb: a\\n", "a", {})
''',
        },
        "visible_cmd": "pytest -q test_build_plan.py",
        "hidden_files": {
            "test_hidden_build_plan.py": '''import pytest
from build_plan import plan_build, MissingSourceError, BuildCycleError, UnknownTargetError


def test_transitive_rebuild_even_if_target_mtime_newer():
    # lib.a has mtime=100 (> obj.o mtime=50), BUT src.c has mtime=60 so obj.o rebuilds -> lib.a MUST rebuild too!
    mf = "lib.a: obj.o\\nobj.o: src.c\\n"
    assert plan_build(mf, "lib.a", {"src.c": 60, "obj.o": 50, "lib.a": 100}) == ["obj.o", "lib.a"]


def test_diamond_not_duplicated():
    mf = "top: left right\\nleft: shared\\nright: shared\\nshared: src\\n"
    plan = plan_build(mf, "top", {"src": 10, "shared": 5, "left": 20, "right": 20, "top": 30})
    assert plan == ["shared", "left", "right", "top"]


def test_unknown_goal_and_missing_target():
    with pytest.raises(UnknownTargetError):
        plan_build("a: b\\n", "nope", {})
    # Missing target file triggers rebuild
    assert plan_build("out: in\\n", "out", {"in": 1}) == ["out"]
''',
        },
        "hidden_cmd": "pytest -q test_build_plan.py test_hidden_build_plan.py",
    },

    # ------------------------------------------------------------------
    # 20. Ops/CLI: Precision Secret Redactor (Zero False Positives)
    # ------------------------------------------------------------------
    {
        "id": "ops_secret_redactor",
        "domain": "ops",
        "title": "High-precision secret redactor (JWT, AWS, PEM, URL creds, JSON-safe)",
        "prompt": (
            "Fix `redactor.py` so `redact_text(text: str) -> tuple[str, list[dict]]` redacts secrets and returns "
            "`(redacted_text, findings)` where each finding is `{'kind': str, 'start': int, 'end': int}` (offsets in ORIGINAL text, sorted by `start`):\n"
            "Kinds to detect and replace with `[REDACTED:<KIND>]`:\n"
            "1. `PEM_KEY`: full multiline block `-----BEGIN ... PRIVATE KEY-----` through `-----END ... PRIVATE KEY-----`.\n"
            "2. `JWT`: three base64url segments separated by dots (`eyJ[A-Za-z0-9_-]{8,}\\.eyJ[A-Za-z0-9_-]{8,}\\.[A-Za-z0-9_-]{8,}`), "
            "ONLY when header segment decodes to valid JSON starting with `{`.\n"
            "3. `AWS_KEY`: AWS access key IDs matching `\\b(?:AKIA|ASIA)[0-9A-Z]{16}\\b`.\n"
            "4. `URL_CRED`: password (not username, not host!) inside URLs like `https://user:s3cr3t@host:5432/db` — "
            "replace ONLY the password portion so `https://user:[REDACTED:URL_CRED]@host:5432/db` remains a parseable URL!\n"
            "- Must NOT false-positive on normal UUIDs, SHA-256 hex hashes, normal URLs without passwords, or non-JWT dotted strings.\n"
            "- Overlapping matches: resolve by earliest start (tie-break longest span); never corrupt surrounding text."
        ),
        "files": {
            "redactor.py": '''def redact_text(text: str) -> tuple[str, list[dict]]:
    return text, []
''',
            "test_redactor.py": '''from redactor import redact_text


def test_all_four_secret_kinds():
    jwt = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
    pem = "-----BEGIN RSA PRIVATE KEY-----\\nMIIEpAIBAAKCAQEA\\n-----END RSA PRIVATE KEY-----"
    src = (
        f"aws=AKIAIOSFODNN7EXAMPLE\\n"
        f"db=postgres://admin:p@ssw0rd123@db.internal:5432/prod\\n"
        f"tok={jwt}\\n"
        f"{pem}\\n"
    )
    red, findings = redact_text(src)
    assert "AKIAIOSFODNN7EXAMPLE" not in red
    assert "[REDACTED:AWS_KEY]" in red
    assert "postgres://admin:[REDACTED:URL_CRED]@db.internal:5432/prod" in red
    assert "[REDACTED:JWT]" in red
    assert "[REDACTED:PEM_KEY]" in red
    assert [f["kind"] for f in findings] == ["AWS_KEY", "URL_CRED", "JWT", "PEM_KEY"]


def test_no_false_positives():
    safe = (
        "uuid=550e8400-e29b-41d4-a716-446655440000 "
        "sha=e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 "
        "url=https://example.com:8443/path?a=1 "
        "fake_jwt=eyJnotjson!!!.eyJfoo.bar12345678"
    )
    red, findings = redact_text(safe)
    assert red == safe
    assert findings == []
''',
        },
        "visible_cmd": "pytest -q test_redactor.py",
        "hidden_files": {
            "test_hidden_redactor.py": '''import json
from redactor import redact_text


def test_json_validity_preserved_and_offsets_exact():
    jwt = "eyJhbGciOiJSUzI1NiJ9.eyJ1c2VyIjoiYWxpY2UifQ.sig1234567890"
    payload = json.dumps({
        "k": "ASIA1234567890ABCDEF",
        "u": "redis://default:superSecret99@cache.local:6379/0",
        "t": jwt,
    })
    red, findings = redact_text(payload)
    parsed = json.loads(red)
    assert parsed["k"] == "[REDACTED:AWS_KEY]"
    assert parsed["u"] == "redis://default:[REDACTED:URL_CRED]@cache.local:6379/0"
    assert parsed["t"] == "[REDACTED:JWT]"
    assert len(findings) == 3
    for f in findings:
        span = payload[f["start"]:f["end"]]
        if f["kind"] == "AWS_KEY":
            assert span == "ASIA1234567890ABCDEF"
        elif f["kind"] == "URL_CRED":
            assert span == "superSecret99"
        elif f["kind"] == "JWT":
            assert span == jwt


def test_ec_private_key_and_fake_base64_jwt():
    text = (
        "-----BEGIN EC PRIVATE KEY-----\\nabc\\ndef\\n-----END EC PRIVATE KEY-----\\n"
        "not_jwt=eyJXXXXXXXXX.eyJYYYYYYYYY.ZZZZZZZZZZZZ"
    )
    red, findings = redact_text(text)
    assert [f["kind"] for f in findings] == ["PEM_KEY"]
    assert "not_jwt=eyJXXXXXXXXX.eyJYYYYYYYYY.ZZZZZZZZZZZZ" in red
''',
        },
        "hidden_cmd": "pytest -q test_redactor.py test_hidden_redactor.py",
    },
]
