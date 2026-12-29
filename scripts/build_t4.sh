#!/usr/bin/env bash
set -euo pipefail

# Build script for Basalt-T4 (NVIDIA Tesla T4 / Turing sm_75).
#
# Usage:
#   ./scripts/build_t4.sh [options] [-- <extra cmake args>]
#   ./scripts/build_t4.sh [build_dir] [models]        # positional compatibility
#
# Options:
#   --preset <name>       Use CMake preset (e.g. t4-sm75; requires CMake >= 3.30)
#   --build-dir <dir>     Build directory (default: build-t4, or preset binaryDir)
#   --models <list>       BASALT_MODELS value (default: all, e.g. "qwen35;qwen4exp")
#   --cuda-path <dir>     CUDA toolkit root directory (overrides PATH / CUDA_PATH)
#   --host-cc <path>      Host C compiler (default: auto-detected GCC >= 13)
#   --host-cxx <path>     Host C++ compiler (default: auto-detected GCC >= 13)
#   -j, --jobs <n>        Parallel build jobs (default: CMAKE_BUILD_PARALLEL_LEVEL or nproc)
#   --no-python-env       Pass -DBASALT_PYTHON_ENV=OFF during configure
#   --verify-ptx          Require cuobjdump PTX check on built sm_75 targets (fail if missing/empty)
#   --skip-ptx            Skip cuobjdump PTX verification
#   --skip-tests          Skip ctest -L cpu after building
#   --check-only          Validate toolchain (CUDA/nvcc, GCC >= 13, cmake, ninja) and exit
#   -h, --help            Show this help message
#
# Examples:
#   ./scripts/build_t4.sh --preset t4-sm75 --models qwen35
#   ./scripts/build_t4.sh --cuda-path /usr/local/cuda-13.0 --models "qwen35;qwen4exp" --verify-ptx
#   ./scripts/build_t4.sh build-t4 all

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

PRESET=""
BUILD_DIR=""
BUILD_DIR_SET=0
MODELS="all"
CUDA_PATH_ARG=""
HOST_CC="${CC:-}"
HOST_CXX="${CXX:-}"
JOBS="${CMAKE_BUILD_PARALLEL_LEVEL:-$(nproc)}"
NO_PYTHON_ENV=0
PTX_MODE="auto"   # auto | required | skip
SKIP_TESTS=0
CHECK_ONLY=0
EXTRA_CMAKE_ARGS=()
POSITIONAL=()

# Unsupported PTX instructions on Turing (sm_75): Hopper/Blackwell MMA, async/TMA/mbarrier,
# clusters, PDL, FP4/FP8/FP16x2 conversions, and Ampere+ Tensor Core MMA shapes.
BAD_PTX_RE='tcgen05\.|wgmma\.|cp\.async\.|cp\.reduce\.async\.bulk|mbarrier\.|fence\.mbarrier_init\.release\.cluster|barrier\.cluster|clusterlaunchcontrol\.|fence\.proxy\.async|griddepcontrol\.|setmaxnreg\.|elect\.sync|cvt\.rn\.(f16x2|bf16x2|satfinite)\.(e2m1|e4m3|e5m2|ue8m0)|mma\.sync\.aligned\.m16n8k16\.row\.col\.(f32|f16)\.f16|mma\.sync\.aligned\.m16n8k(8|16)\.row\.col\.f32\.bf16|mma\.sync\.aligned\.m16n8k(16|32)\.row\.col\.s32\.(s8|u8)|mma\.sync\.aligned\.[a-z0-9_.:]+\.(tf32|e4m3|e5m2|e2m1)\b'

usage() {
  sed -n '4,28p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

die() {
  echo "ERROR: $*" >&2
  exit 1
}

require_value() {
  [ "$#" -ge 2 ] && [ -n "$2" ] || die "Option '$1' requires a value."
}

ver_ge() {
  # Compare MAJOR.MINOR pairs without external tools.
  local a_maj="${1%%.*}" a_min="${1#*.}" b_maj="${2%%.*}" b_min="${2#*.}"
  a_min="${a_min%%.*}"
  b_min="${b_min%%.*}"
  (( 10#${a_maj} > 10#${b_maj} || (10#${a_maj} == 10#${b_maj} && 10#${a_min} >= 10#${b_min}) ))
}

read_min_cuda_version() {
  local release_yml="${REPO_ROOT}/.github/workflows/release.yml"
  if [ -f "${release_yml}" ]; then
    local ver
    ver="$(sed -nE 's/^  CUDA_VERSION: "([0-9]+\.[0-9]+).*/\1/p' "${release_yml}" | head -n 1)"
    if [ -n "${ver}" ]; then
      printf '%s\n' "${ver}"
      return 0
    fi
  fi
  printf '13.0\n'
}

resolve_preset_binary_dir() {
  local preset="$1"
  local linux_presets="${REPO_ROOT}/cmake/presets/Linux.json"
  if [ ! -f "${linux_presets}" ]; then
    return 1
  fi
  python3 - "${linux_presets}" "${preset}" "${REPO_ROOT}" <<'PY'
import json, sys
path, preset, root = sys.argv[1:4]
data = json.load(open(path, encoding="utf-8"))
for entry in data.get("configurePresets", []):
    if entry.get("name") == preset:
        bdir = entry.get("binaryDir", "")
        print(bdir.replace("${sourceDir}", root))
        raise SystemExit(0)
raise SystemExit(1)
PY
}

preset_has_test() {
  local preset="$1"
  local linux_presets="${REPO_ROOT}/cmake/presets/Linux.json"
  [ -f "${linux_presets}" ] || return 1
  python3 - "${linux_presets}" "${preset}" <<'PY'
import json, sys
path, preset = sys.argv[1:3]
data = json.load(open(path, encoding="utf-8"))
raise SystemExit(0 if any(t.get("name") == preset for t in data.get("testPresets", [])) else 1)
PY
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --preset)
      require_value "$@"
      PRESET="$2"
      shift 2
      ;;
    --build-dir)
      require_value "$@"
      BUILD_DIR="$2"
      BUILD_DIR_SET=1
      shift 2
      ;;
    --models)
      require_value "$@"
      MODELS="$2"
      shift 2
      ;;
    --cuda-path)
      require_value "$@"
      CUDA_PATH_ARG="$2"
      shift 2
      ;;
    --host-cc)
      require_value "$@"
      HOST_CC="$2"
      shift 2
      ;;
    --host-cxx)
      require_value "$@"
      HOST_CXX="$2"
      shift 2
      ;;
    -j|--jobs)
      require_value "$@"
      JOBS="$2"
      shift 2
      ;;
    --no-python-env)
      NO_PYTHON_ENV=1
      shift
      ;;
    --verify-ptx)
      PTX_MODE="required"
      shift
      ;;
    --skip-ptx)
      PTX_MODE="skip"
      shift
      ;;
    --skip-tests)
      SKIP_TESTS=1
      shift
      ;;
    --check-only)
      CHECK_ONLY=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      EXTRA_CMAKE_ARGS=("$@")
      break
      ;;
    -*)
      die "Unknown option: $1 (use --help for usage)"
      ;;
    *)
      POSITIONAL+=("$1")
      shift
      ;;
  esac
done

if [ "${#POSITIONAL[@]}" -gt 2 ]; then
  die "Too many positional arguments (expected at most [build_dir] [models])."
fi
if [ "${#POSITIONAL[@]}" -gt 0 ] && [ "${BUILD_DIR_SET}" -eq 1 ]; then
  die "Unexpected positional argument(s) '${POSITIONAL[*]}' with --build-dir already set (use --models to specify models)."
fi
if [ "${#POSITIONAL[@]}" -ge 1 ]; then
  BUILD_DIR="${POSITIONAL[0]}"
  BUILD_DIR_SET=1
fi
if [ "${#POSITIONAL[@]}" -ge 2 ]; then
  MODELS="${POSITIONAL[1]}"
fi

if [ -n "${PRESET}" ] && [ "${BUILD_DIR_SET}" -eq 0 ]; then
  BUILD_DIR="$(resolve_preset_binary_dir "${PRESET}")" \
    || die "Preset '${PRESET}' not found in cmake/presets/Linux.json."
elif [ "${BUILD_DIR_SET}" -eq 0 ]; then
  BUILD_DIR="build-t4"
fi
while [ "${BUILD_DIR}" != "/" ] && [[ "${BUILD_DIR}" == */ ]]; do
  BUILD_DIR="${BUILD_DIR%/}"
done

# 1. Resolve CUDA toolkit path.
if [ -n "${CUDA_PATH_ARG}" ]; then
  [ -x "${CUDA_PATH_ARG}/bin/nvcc" ] || die "No executable nvcc found at '${CUDA_PATH_ARG}/bin/nvcc'."
  export CUDA_PATH="${CUDA_PATH_ARG}"
  export CUDAToolkit_ROOT="${CUDA_PATH_ARG}"
  export PATH="${CUDA_PATH_ARG}/bin:${PATH}"
elif [ -n "${CUDA_PATH:-}" ] && [ -x "${CUDA_PATH}/bin/nvcc" ]; then
  export CUDAToolkit_ROOT="${CUDAToolkit_ROOT:-${CUDA_PATH}}"
  case ":${PATH}:" in
    *":${CUDA_PATH}/bin:"*) ;;
    *) export PATH="${CUDA_PATH}/bin:${PATH}" ;;
  esac
elif ! command -v nvcc >/dev/null 2>&1 && [ -x /usr/local/cuda/bin/nvcc ]; then
  export CUDA_PATH="/usr/local/cuda"
  export CUDAToolkit_ROOT="${CUDAToolkit_ROOT:-/usr/local/cuda}"
  export PATH="/usr/local/cuda/bin:${PATH}"
fi

# 2. Check CMake and Ninja.
command -v cmake >/dev/null 2>&1 || die "cmake not found on PATH."
CMAKE_VER="$(cmake --version | sed -nE 's/^cmake version ([0-9]+\.[0-9]+).*/\1/p' | head -n 1)"
[ -n "${CMAKE_VER}" ] || die "Could not determine cmake version."
if [ -n "${PRESET}" ]; then
  ver_ge "${CMAKE_VER}" "3.30" \
    || die "CMake ${CMAKE_VER} found, but CMakePresets.json requires CMake 3.30+ (omit --preset to configure directly with CMake ${CMAKE_VER})."
else
  ver_ge "${CMAKE_VER}" "3.24" || die "CMake ${CMAKE_VER} found, but Basalt requires CMake 3.24+."
fi
command -v ninja >/dev/null 2>&1 || command -v ninja-build >/dev/null 2>&1 \
  || die "ninja not found on PATH (install ninja-build)."

# 3. Check host C++ compiler (GCC >= 13, or Clang accepted as untested matching cmake/requirements.cmake).
probe_cxx_compiler() {
  local cxx="$1"
  local macros
  macros="$(printf '#if defined(__clang__)\nCLANG\n#elif defined(__GNUC__)\nGCC __GNUC__\n#else\nOTHER\n#endif\n' | "${cxx}" -E -P -x c++ - 2>/dev/null || true)"
  if printf '%s\n' "${macros}" | grep -q '^CLANG$'; then
    echo "clang"
    return 0
  fi
  local gcc_maj
  gcc_maj="$(printf '%s\n' "${macros}" | sed -nE 's/^GCC ([0-9]+).*/\1/p' | head -n 1)"
  if [ -n "${gcc_maj}" ]; then
    echo "gcc:${gcc_maj}"
    return 0
  fi
  echo "other"
}

if [ -z "${HOST_CXX}" ]; then
  if command -v g++ >/dev/null 2>&1; then
    HOST_CXX="$(command -v g++)"
    _cxx_probe="$(probe_cxx_compiler "${HOST_CXX}")"
    if [[ "${_cxx_probe}" == gcc:* ]] && (( 10#${_cxx_probe#gcc:} < 13 )) && command -v g++-13 >/dev/null 2>&1; then
      echo "==> Default g++ is GCC ${_cxx_probe#gcc:}; switching to g++-13"
      HOST_CXX="$(command -v g++-13)"
    fi
  elif command -v g++-13 >/dev/null 2>&1; then
    HOST_CXX="$(command -v g++-13)"
  else
    die "No C++ compiler found on PATH. Install g++-13 or pass --host-cxx."
  fi
fi

command -v "${HOST_CXX}" >/dev/null 2>&1 || die "Host C++ compiler '${HOST_CXX}' not found."
CXX_INFO="$(probe_cxx_compiler "${HOST_CXX}")"
case "${CXX_INFO}" in
  gcc:*)
    GCC_MAJ="${CXX_INFO#gcc:}"
    (( 10#${GCC_MAJ} >= 13 )) \
      || die "${HOST_CXX} is GCC ${GCC_MAJ}, and Basalt requires GCC 13 or newer. Install g++-13 or pass --host-cxx g++-13."
    if [ -z "${HOST_CC}" ]; then
      base_dir="$(dirname "${HOST_CXX}")"
      base_name="$(basename "${HOST_CXX}")"
      candidate_cc="${base_name/g++/gcc}"
      if [ "${candidate_cc}" != "${base_name}" ] && [ -x "${base_dir}/${candidate_cc}" ]; then
        HOST_CC="${base_dir}/${candidate_cc}"
      elif command -v "${candidate_cc}" >/dev/null 2>&1; then
        HOST_CC="$(command -v "${candidate_cc}")"
      fi
    fi
    ;;
  clang)
    echo "WARN: Using Clang (${HOST_CXX}); Basalt's tested Linux compiler is GCC 13+."
    ;;
  *)
    die "${HOST_CXX} is not a supported GCC 13+ or Clang compiler."
    ;;
esac

# 4. Check nvcc version against cmake/requirements.cmake's source of truth (.github/workflows/release.yml).
command -v nvcc >/dev/null 2>&1 \
  || die "nvcc not found on PATH, CUDA_PATH, or /usr/local/cuda/bin. Install CUDA supporting sm_75 or pass --cuda-path <dir>."
NVCC_BIN="$(command -v nvcc)"
NVCC_OUT="$("${NVCC_BIN}" --version 2>&1)" || die "Failed to run '${NVCC_BIN} --version'."
NVCC_VER="$(printf '%s\n' "${NVCC_OUT}" | sed -nE 's/.*release ([0-9]+\.[0-9]+).*/\1/p' | head -n 1)"
[ -n "${NVCC_VER}" ] || die "Could not parse CUDA version from '${NVCC_BIN} --version'."
MIN_CUDA_VER="$(read_min_cuda_version)"
if ! ver_ge "${NVCC_VER}" "${MIN_CUDA_VER}"; then
  die "${NVCC_BIN} is CUDA ${NVCC_VER}, but cmake/requirements.cmake requires CUDA ${MIN_CUDA_VER}+ (from .github/workflows/release.yml). Adjust that check only after verifying CCCL/host-compiler compatibility."
fi

echo "==> Toolchain: cmake=${CMAKE_VER}, nvcc=${NVCC_VER} (${NVCC_BIN}), cxx=${HOST_CXX} (${CXX_INFO}), jobs=${JOBS}"

if [ "${CHECK_ONLY}" -eq 1 ]; then
  echo "==> Toolchain checks passed (--check-only)."
  exit 0
fi

# 5. Configure.
COMMON_CMAKE_ARGS=(
  "-DBASALT_MODELS=${MODELS}"
  "-DCMAKE_CXX_COMPILER=${HOST_CXX}"
  "-DCMAKE_CUDA_HOST_COMPILER=${HOST_CXX}"
)
[ -n "${HOST_CC}" ] && COMMON_CMAKE_ARGS+=("-DCMAKE_C_COMPILER=${HOST_CC}")
if [ -n "${CUDA_PATH_ARG}" ]; then
  COMMON_CMAKE_ARGS+=(
    "-DCMAKE_CUDA_COMPILER=${CUDA_PATH_ARG}/bin/nvcc"
    "-DCUDAToolkit_ROOT=${CUDA_PATH_ARG}"
  )
fi
[ "${NO_PYTHON_ENV}" -eq 1 ] && COMMON_CMAKE_ARGS+=("-DBASALT_PYTHON_ENV=OFF")

if [ -n "${PRESET}" ]; then
  echo "==> Configuring Basalt-T4 with preset '${PRESET}' (BASALT_MODELS=${MODELS})"
  CFG_ARGS=(--preset "${PRESET}")
  [ "${BUILD_DIR_SET}" -eq 1 ] && CFG_ARGS+=(-B "${BUILD_DIR}")
  cmake -S "${REPO_ROOT}" "${CFG_ARGS[@]}" "${COMMON_CMAKE_ARGS[@]}" "${EXTRA_CMAKE_ARGS[@]}"
else
  echo "==> Configuring Basalt-T4 in '${BUILD_DIR}' (CMAKE_CUDA_ARCHITECTURES=75, BASALT_MODELS=${MODELS})"
  cmake -S "${REPO_ROOT}" -B "${BUILD_DIR}" \
    -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES=75 \
    -DBUILD_TESTING=ON \
    "${COMMON_CMAKE_ARGS[@]}" \
    "${EXTRA_CMAKE_ARGS[@]}"
fi

# 6. Build.
echo "==> Building Basalt-T4 with ${JOBS} parallel jobs"
if [ -n "${PRESET}" ] && [ "${BUILD_DIR_SET}" -eq 0 ]; then
  cmake --build --preset "${PRESET}" -j "${JOBS}"
else
  cmake --build "${BUILD_DIR}" -j "${JOBS}"
fi

# 7. Verify generated PTX via cuobjdump.
verify_ptx() {
  if [ "${PTX_MODE}" = "skip" ]; then
    echo "==> Skipping PTX verification (--skip-ptx)."
    return 0
  fi

  local cuobjdump_bin=""
  if command -v cuobjdump >/dev/null 2>&1; then
    cuobjdump_bin="$(command -v cuobjdump)"
  elif [ -n "${CUDA_PATH:-}" ] && [ -x "${CUDA_PATH}/bin/cuobjdump" ]; then
    cuobjdump_bin="${CUDA_PATH}/bin/cuobjdump"
  fi

  if [ -z "${cuobjdump_bin}" ]; then
    if [ "${PTX_MODE}" = "required" ]; then
      die "cuobjdump not found on PATH or CUDA_PATH/bin (required by --verify-ptx)."
    fi
    echo "WARN: cuobjdump not found; PTX verification was NOT performed."
    return 0
  fi

  echo "==> Verifying sm_75 PTX via ${cuobjdump_bin}"
  local artifacts=()
  while IFS= read -r line; do
    [ -n "${line}" ] && artifacts+=("${line}")
  done < <(
    {
      [ -d "${BUILD_DIR}/bin" ] && find "${BUILD_DIR}/bin" -maxdepth 2 -type f -executable
      find "${BUILD_DIR}" -path "${BUILD_DIR}/CMakeFiles" -prune -o -path "${BUILD_DIR}/tmp" -prune \
        -o -type f \( -name '*.a' -o -name '*.so' -o -name '*.so.*' \) -print
    } | sort -u
  )

  if [ "${#artifacts[@]}" -eq 0 ]; then
    if [ "${PTX_MODE}" = "required" ]; then
      die "No binaries or libraries found under '${BUILD_DIR}' to inspect with cuobjdump."
    fi
    echo "WARN: No binaries or libraries found under '${BUILD_DIR}'; PTX verification skipped."
    return 0
  fi

  TMP_PTX="$(mktemp)"
  trap '[ -n "${TMP_PTX:-}" ] && rm -f "${TMP_PTX}"' EXIT
  local ptx_files=0 bad_files=0 total_lines=0

  for art in "${artifacts[@]}"; do
    : > "${TMP_PTX}"
    if ! "${cuobjdump_bin}" --dump-ptx "${art}" >"${TMP_PTX}" 2>/dev/null; then
      continue
    fi
    if ! grep -qE '\.target[[:space:]]+sm_' "${TMP_PTX}"; then
      continue
    fi
    ptx_files=$((ptx_files + 1))
    local lines targets hits
    lines="$(wc -l < "${TMP_PTX}")"
    total_lines=$((total_lines + lines))
    targets="$(grep -oE '\.target[[:space:]]+sm_[0-9]+[a-z]*' "${TMP_PTX}" | sort -u | tr '\n' ' ')"
    hits="$(grep -vE '^[[:space:]]*(//|\.file\b|\.loc\b)' "${TMP_PTX}" | grep -nE "${BAD_PTX_RE}" || true)"
    if [ -n "${hits}" ]; then
      bad_files=$((bad_files + 1))
      echo "FAIL: ${art} (targets: ${targets}) contains unsupported sm_75 PTX:" >&2
      printf '%s\n' "${hits}" | head -n 30 >&2
    else
      echo "  OK: ${art} (targets: ${targets}, ${lines} PTX lines)"
    fi
  done
  rm -f "${TMP_PTX}"
  TMP_PTX=""

  echo "==> PTX summary: candidates=${#artifacts[@]}, with_ptx=${ptx_files}, total_ptx_lines=${total_lines}, failing=${bad_files}"
  if [ "${ptx_files}" -eq 0 ]; then
    if [ "${PTX_MODE}" = "required" ]; then
      die "Zero built artifacts contained PTX (targets may be SASS-only or unbuilt)."
    fi
    echo "WARN: Zero built artifacts contained PTX; PTX check did not inspect any device code."
    return 0
  fi
  if [ "${bad_files}" -gt 0 ]; then
    die "Unsupported Ampere/Ada/Hopper/Blackwell PTX found in ${bad_files} artifact(s)."
  fi
}

verify_ptx

# 8. Static compatibility scan and CPU tests.
echo "==> Running static compatibility check"
python3 "${REPO_ROOT}/tools/t4_compat_check.py" --summary

if [ "${SKIP_TESTS}" -eq 0 ]; then
  echo "==> Running CPU unit tests"
  CTEST_EXTRA_ARGS=()
  if ! grep -qw 'avx512f' /proc/cpuinfo 2>/dev/null; then
    echo "==> Host CPU lacks avx512f; excluding avx512-labelled tests"
    CTEST_EXTRA_ARGS+=(-LE avx512)
  fi
  if [ -n "${PRESET}" ] && [ "${BUILD_DIR_SET}" -eq 0 ] && preset_has_test "${PRESET}"; then
    ctest --preset "${PRESET}" "${CTEST_EXTRA_ARGS[@]}"
  else
    ctest --test-dir "${BUILD_DIR}" -L cpu "${CTEST_EXTRA_ARGS[@]}" --output-on-failure --timeout 300
  fi
else
  echo "==> Skipping CPU unit tests (--skip-tests)."
fi

echo ""
echo "Build complete. To run hardware checks on a physical Tesla T4 host:"
echo "  ${BUILD_DIR}/bin/basalt doctor"
echo "  ctest --test-dir ${BUILD_DIR} -L gpu --output-on-failure"
