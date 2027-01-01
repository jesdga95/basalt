#!/usr/bin/env bash
set -euo pipefail

# Parameterized paired A/B runner for Agnes-3.1-Flash NVFP4 vs. Qwen4-35B-A3B NVFP4.
# Override via environment variables as needed:
#   BASALT_IMAGE=... MODELS_DIR=/path/to/models LCB_REPO=/path/to/LiveCodeBench \
#   AGNES_PACK=... QWEN4_PACK=... ./run_stage1_ab.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE="${BASALT_IMAGE:-basalt:agnes}"
MODELS_DIR="${MODELS_DIR:?Set MODELS_DIR to directory containing both .basalt packs}"
AGNES_PACK="${AGNES_PACK:-/models/Agnes-3.1-Flash-NVFP4.basalt}"
QWEN4_PACK="${QWEN4_PACK:-/models/Qwen4-35B-A3B-NVFP4.basalt}"
LCB_SLICE="${LCB_SLICE:-${SCRIPT_DIR}/lcb_v6_72.jsonl}"
PORT="${PORT:-18085}"
CONTAINER="${CONTAINER:-basalt-stage1-eval}"
BASE="http://127.0.0.1:${PORT}"

mkdir -p "${SCRIPT_DIR}/results"

cleanup() {
    docker rm -f "${CONTAINER}" >/dev/null 2>&1 || true
}
trap cleanup EXIT

start_model() {
    local label="$1"
    local model_path="$2"
    cleanup
    echo "[STAGE1] Starting ${label} (${model_path}) on ${BASE}"
    docker run -d --rm --name "${CONTAINER}" \
        --gpus all \
        --shm-size=4g \
        -p "127.0.0.1:${PORT}:8080" \
        -v "${MODELS_DIR}:/models:ro" \
        --entrypoint basalt \
        "${IMAGE}" \
        serve \
        --model "${model_path}" \
        --gpu 0,1 --gpu-mode peer \
        --ple-io ram --kv int8 \
        --max-context 65536 \
        --spec 8 \
        --max-running 2 \
        --reasoning-effort high \
        --reasoning-budget-tokens 40960 \
        --reasoning-wrap-up model \
        --answer-room auto \
        --fit-max-tokens \
        --vram-reserve-mib 300 \
        --host 0.0.0.0 --port 8080 >/dev/null

    for _ in $(seq 1 90); do
        if curl -sf "${BASE}/v1/models" >/dev/null 2>&1; then
            return 0
        fi
        sleep 2
    done
    echo "[STAGE1] ERROR: timeout waiting for ${label}" >&2
    exit 1
}

run_suite_for_model() {
    local label="$1"
    local model_path="$2"
    start_model "${label}" "${model_path}"

    python3 "${SCRIPT_DIR}/run_lcb_paired.py" \
        --base "${BASE}" --label "${label}" --slice "${LCB_SLICE}" \
        --out-dir "${SCRIPT_DIR}/results" --max-tokens 49152 \
        --temperature 1.0 --top-p 0.95 --top-k 20 --seed-base 42000 --concurrency 2

    python3 "${SCRIPT_DIR}/run_agentic_paired.py" \
        --base "${BASE}" --label "${label}" \
        --out-dir "${SCRIPT_DIR}/results" --max-turns 8 --max-tokens 49152 \
        --temperature 1.0 --top-p 0.95 --top-k 20 --seed-base 52000 --concurrency 2

    cleanup
    sleep 3

    python3 "${SCRIPT_DIR}/eval_lcb_paired.py" \
        --label "${label}" --slice "${LCB_SLICE}" --timeout 6 --workers 8
}

run_suite_for_model "agnes_nvfp4" "${AGNES_PACK}"
run_suite_for_model "qwen4_nvfp4" "${QWEN4_PACK}"

python3 "${SCRIPT_DIR}/eval_stage1_report.py" \
    --results-dir "${SCRIPT_DIR}/results" --a agnes_nvfp4 --b qwen4_nvfp4
