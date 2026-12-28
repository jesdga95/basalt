#!/usr/bin/env bash
set -euo pipefail

# Build script for Basalt-T4 (NVIDIA Tesla T4 / Turing sm_75).
# Usage:
#   ./scripts/build_t4.sh [build_dir] [models]
# Example:
#   ./scripts/build_t4.sh build-t4 all
#   ./scripts/build_t4.sh build-t4 "qwen35;qwen4exp"

BUILD_DIR="${1:-build-t4}"
MODELS="${2:-all}"
JOBS="${CMAKE_BUILD_PARALLEL_LEVEL:-$(nproc)}"

if ! command -v nvcc >/dev/null 2>&1; then
  echo "ERROR: nvcc not found on PATH. Install CUDA Toolkit supporting sm_75 (e.g. CUDA 12.x or 13.x)." >&2
  exit 1
fi

echo "==> Configuring Basalt-T4 (CMAKE_CUDA_ARCHITECTURES=75, BASALT_MODELS=${MODELS})"
cmake -S . -B "${BUILD_DIR}" \
  -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DBASALT_MODELS="${MODELS}" \
  -DBUILD_TESTING=ON

echo "==> Building Basalt-T4 with ${JOBS} parallel jobs"
cmake --build "${BUILD_DIR}" -j "${JOBS}"

echo "==> Running static compatibility check"
python3 tools/t4_compat_check.py --summary

echo "==> Running CPU unit tests"
ctest --test-dir "${BUILD_DIR}" -L cpu --output-on-failure

echo ""
echo "Build complete. To verify generated PTX on your Tesla T4 host:"
echo "  cuobjdump --dump-ptx ${BUILD_DIR}/bin/basalt | grep -E 'tcgen05|wgmma|cp\\.async\\.bulk|mbarrier|griddepcontrol|e2m1x2|e4m3x2' || echo 'Clean: no Blackwell/Hopper PTX found.'"
