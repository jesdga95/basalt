# Agnes-3.1-Flash vs. Qwen4-35B-A3B — Paired Coding Evaluation Harness & Results

Self-contained paired evaluation suite (`N = 92`) comparing `Agnes-3.1-Flash-NVFP4.basalt` against `Qwen4-35B-A3B-NVFP4.basalt` under identical Basalt flags, sampling, reasoning budget, and paired per-task seeds.

## Contents

- `run_lcb_paired.py` / `eval_lcb_paired.py`: Concurrent LiveCodeBench v6 generator and official `check_correctness` evaluator (stratified 72-task slice: 24 Easy / 24 Medium / 24 Hard, 36 AtCoder / 36 LeetCode; exact task IDs listed in `results/lcb_v6_72_ids.txt`).
- `agentic_tasks_a.py` / `agentic_tasks_b.py` / `run_agentic_paired.py`: 20 self-contained multi-turn tool-use coding tasks (8 Python, 6 C++20 `-Wall -Wextra -Werror`, 3 SQLite/SQL, 3 Ops/CLI) with sandboxed `list_files` / `read_file` / `edit_file` / `write_file` / `run_tests` tools and hidden grading tests.
- `eval_stage1_report.py` / `stage1_common.py`: Exact two-sided paired McNemar test, 10k paired bootstrap 95% CIs, Wilson CIs, and repetition-loop / efficiency telemetry.
- `run_stage1_ab.sh`: End-to-end parameterized Docker runner.
- `results/`: Full paired report (`stage1_paired_report.md`, `stage1_paired_report.json`), per-task LiveCodeBench evaluation outputs (`lcb_*_eval.json`), and per-task Agentic metrics (`agentic_*.json`).

## Reproducing

1. Verify the 20 agentic task fixtures locally (no GPU required):
   ```sh
   python3 run_agentic_paired.py --self-check
   ```
2. Provide a local clone of [LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench) via `LCB_REPO=/path/to/LiveCodeBench` and filter `livecodebench/code_generation_lite` (v6) to the 72 IDs in `results/lcb_v6_72_ids.txt`.
3. Run the paired A/B harness:
   ```sh
   BASALT_IMAGE=<your-image> MODELS_DIR=/path/to/packs LCB_REPO=/path/to/LiveCodeBench ./run_stage1_ab.sh
   ```
