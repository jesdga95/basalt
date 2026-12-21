#!/usr/bin/env bash
# Qwen4-5070 Runtime — baseline-матрица B1..B7 (этап 1). Linux-вариант; для Windows — bench-5070.bat.
# Запуск из корня форка. Пак должен лежать в models/. Каждый прогон — basalt-bench, второй прогон из двух.
set -u
cd "$(dirname "$0")/.."

PACK="${PACK:-models/Qwen4-35B-A3B-STQ-2.750bpw-12GB.basalt}"
BENCH="${BENCH:-bin/basalt-bench}"
OUT="docs/fork-5070/bench-raw-$(date +%Y%m%d-%H%M).log"

[ -f "$PACK" ] || { echo "ERROR: pack not found: $PACK (положите .basalt в models/)"; exit 1; }
[ -x "$BENCH" ] || { echo "ERROR: bench not found: $BENCH (соберите: cmake --workflow --preset release -DBASALT_MODELS=qwen4exp)"; exit 1; }

run() {
  local name="$1"; shift
  echo "=== $name : basalt-bench $PACK $* ===" | tee -a "$OUT"
  # basalt-bench: conversation/structured/prose decode + prefill. Точные флаги — см. basalt-bench --help;
  # здесь фиксируем только модельные флаги, остальное — дефолты bench.
  "$BENCH" --model "$PACK" "$@" 2>&1 | tee -a "$OUT"
  echo | tee -a "$OUT"
}

echo "Baseline matrix B1..B7 -> $OUT"
run "B1 dflash2 kv-int8 direct"  --kv int8  --ple-io direct --drafter dflash2
run "B2 mtp kv-int8 direct"      --kv int8  --ple-io direct --drafter mtp
run "B3 dflash2 kv-nvfp4 direct" --kv nvfp4 --ple-io direct --drafter dflash2
run "B4 no-drafter"              --kv int8  --ple-io direct --spec 0
run "B5 B1 + ple-io ram"         --kv int8  --ple-io ram    --drafter dflash2
for n in 5 8 10 13; do
  run "B6 pool-workers $n" --kv int8 --ple-io direct --drafter dflash2 --pool-workers "$n"
done
run "B7 pool-affinity pcores" --kv int8 --ple-io direct --drafter dflash2 --pool-affinity pcores

echo "Done. Raw log: $OUT"
echo "Заполните docs/fork-5070/baseline-results.md по шаблону."
