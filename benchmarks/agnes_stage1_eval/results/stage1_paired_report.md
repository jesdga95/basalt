# Stage 1 Paired Coding Evaluation: `agnes_nvfp4` vs. `qwen4_nvfp4`

## 1. Headline Paired Results (Exact Two-Sided McNemar Test)

| Suite / Slice | N | agnes_nvfp4 Pass | qwen4_nvfp4 Pass | Δ (A − B, 95% Boot CI) | Discordant (A-only vs B-only) | McNemar p |
|---|---:|---:|---:|---:|---:|---:|
| **Combined (LCB + Agentic)** | 92 | **48/92** (52.2%) | **67/92** (72.8%) | -20.7 pp [-31.5%, -9.8%] | 5 vs 24 | 0.0005 |
| **Part A: LiveCodeBench v6** | 72 | **37/72** (51.4%) | **52/72** (72.2%) | -20.8 pp [-33.3%, -8.3%] | 5 vs 20 | 0.0041 |
|   ↳ LCB Easy | 24 | **22/24** (91.7%) | **23/24** (95.8%) | -4.2 pp [-16.7%, 8.3%] | 1 vs 2 | 1.0000 |
|   ↳ LCB Medium | 24 | **10/24** (41.7%) | **18/24** (75.0%) | -33.3 pp [-54.2%, -12.5%] | 1 vs 9 | 0.0215 |
|   ↳ LCB Hard | 24 | **5/24** (20.8%) | **11/24** (45.8%) | -25.0 pp [-50.0%, 0.0%] | 3 vs 9 | 0.1460 |
|   ↳ LCB AtCoder | 36 | **18/36** (50.0%) | **24/36** (66.7%) | -16.7 pp [-33.3%, 0.0%] | 3 vs 9 | 0.1460 |
|   ↳ LCB LeetCode | 36 | **19/36** (52.8%) | **28/36** (77.8%) | -25.0 pp [-41.7%, -8.3%] | 2 vs 11 | 0.0225 |
| **Part B: Agentic Repo Suite** | 20 | **11/20** (55.0%) | **15/20** (75.0%) | -20.0 pp [-40.0%, -5.0%] | 0 vs 4 | 0.1250 |
|   ↳ Python (8) | 8 | **4/8** (50.0%) | **5/8** (62.5%) | -12.5 pp [-37.5%, 0.0%] | 0 vs 1 | 1.0000 |
|   ↳ C++20 (6) | 6 | **2/6** (33.3%) | **4/6** (66.7%) | -33.3 pp [-66.7%, 0.0%] | 0 vs 2 | 0.5000 |
|   ↳ SQL/SQLite (3) | 3 | **3/3** (100.0%) | **3/3** (100.0%) | +0.0 pp [0.0%, 0.0%] | 0 vs 0 | 1.0000 |
|   ↳ Ops/CLI (3) | 3 | **2/3** (66.7%) | **3/3** (100.0%) | -33.3 pp [-100.0%, 0.0%] | 0 vs 1 | 1.0000 |

## 2. Thinking Hygiene, Loop Rate & Efficiency Telemetry

| Metric | LCB agnes_nvfp4 | LCB qwen4_nvfp4 | Agentic agnes_nvfp4 | Agentic qwen4_nvfp4 |
|---|---:|---:|---:|---:|
| Median Completion Tokens | 1624.5 | 3719.0 | 4219.5 | 2442.5 |
| Mean Completion Tokens | 10814.7 | 13650.9 | 5552.1 | 3193.3 |
| Median Pass Tokens | 469 | 758.0 | 3338 | 2356 |
| Median Wall Time (s) | 12.13 | 16.39 | 18.88 | 9.01 |
| Median Wall Time to PASS (s) | 2.25 | 2.87 | 16.69 | 8.27 |
| Median Speed (tok/s) | 205.2 | 299.0 | 228.2 | 274.5 |
| `finish=length` Rate | 0.0% | 0.0% | 0.0% | 0.0% |
| Repetition Loop Rate | 11.1% | 6.9% | 5.0% | 0.0% |
| Agentic Mean Turns (All / Pass) | — | — | 6.95 / 6.82 | 6.15 / 6.07 |
| Agentic Tool Calls (Total / Err / Malformed) | — | — | 146 / 1 / 0 | 131 / 0 / 0 |
| Agentic Visible-Pass / Hidden-Fail | — | — | 4 | 5 |

## 3. Agentic Task-by-Task Breakdown

| Task | Domain | agnes_nvfp4 | qwen4_nvfp4 |
|---|---|---|---|
| `py_lru_ttl` | python | VIS (5t, 1071tok, 6s) | VIS (5t, 993tok, 4s) |
| `py_dag_sched` | python | PASS (8t, 3872tok, 17s) | PASS (7t, 1455tok, 6s) |
| `py_rate_limiter` | python | VIS (5t, 4022tok, 22s) | VIS (7t, 2963tok, 12s) |
| `py_ini_merge` | python | PASS (7t, 3860tok, 19s) | PASS (5t, 1771tok, 7s) |
| `py_csv_stream` | python | FAIL (8t, 7434tok, 37s) | PASS (8t, 9822tok, 45s) |
| `py_semver_range` | python | PASS (8t, 13978tok, 57s) | PASS (8t, 6306tok, 21s) |
| `py_ledger_tx` | python | PASS (6t, 3338tok, 19s) | PASS (7t, 2356tok, 8s) |
| `py_diff_patch` | python | FAIL (8t, 22738tok, 85s) | VIS (5t, 6303tok, 23s) |
| `cpp_ringbuf` | cpp20 | FAIL (8t, 7943tok, 29s) | VIS (7t, 4881tok, 19s) |
| `cpp_json_num` | cpp20 | FAIL (8t, 4950tok, 17s) | PASS (8t, 4485tok, 17s) |
| `cpp_interval_merge` | cpp20 | PASS (8t, 2831tok, 11s) | PASS (6t, 2056tok, 8s) |
| `cpp_arena` | cpp20 | FAIL (8t, 7911tok, 42s) | VIS (8t, 3432tok, 16s) |
| `cpp_utf8_slice` | cpp20 | VIS (7t, 6095tok, 22s) | PASS (7t, 2452tok, 8s) |
| `cpp_expr_eval` | cpp20 | PASS (7t, 4689tok, 26s) | PASS (5t, 2457tok, 10s) |
| `sql_cohort_retention` | sql | PASS (7t, 1583tok, 7s) | PASS (5t, 1636tok, 6s) |
| `sql_inventory_tx` | sql | PASS (6t, 1362tok, 5s) | PASS (5t, 1533tok, 6s) |
| `sql_hierarchy_cte` | sql | PASS (7t, 2352tok, 14s) | PASS (5t, 1733tok, 8s) |
| `ops_makefile_deps` | ops | PASS (5t, 1811tok, 10s) | PASS (5t, 2433tok, 10s) |
| `ops_log_correlator` | ops | PASS (6t, 4417tok, 21s) | PASS (5t, 1234tok, 5s) |
| `ops_secret_redactor` | ops | VIS (7t, 4786tok, 17s) | PASS (5t, 3566tok, 13s) |

## 4. Discordant Cases
- **LCB agnes_nvfp4-only wins (5):** abc391_a, abc391_d, arc190_d, 3697, 3781
- **LCB qwen4_nvfp4-only wins (20):** abc387_b, 3753, abc387_c, abc389_d, abc390_c, abc390_d, 3677, 3714, 3751, 3743, 3748, abc387_f, abc388_e, abc389_e, abc390_f, 3687, 3739, 3725, 3701, 3696
- **Agentic agnes_nvfp4-only wins (0):** (none)
- **Agentic qwen4_nvfp4-only wins (4):** py_csv_stream, cpp_json_num, cpp_utf8_slice, ops_secret_redactor
