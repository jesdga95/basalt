---
name: basalt-build
description: >-
  Build Basalt from source, choose BASALT_MODELS ids, run ctest and Python
  server/tool tests, and use repository check scripts. Use when compiling the
  engine, changing CMake options, or verifying a local build on Linux or Windows.
---

# Build Basalt

Basalt is a local inference engine for NVIDIA Blackwell (`sm_120`, and `sm_121` on Arm64 integrated Blackwell). Read [README.md](../../README.md), [docs/building.md](../../docs/building.md), and [docs/platforms.md](../../docs/platforms.md) before stating requirements or inventing flags.

## Requirements (from the README)

- Linux x86-64 with AVX2, or Windows 10 1903+ x64, with an NVIDIA Blackwell GPU (compute 12.0); or DGX Spark / RTX Spark Arm64 (12.1). Details: [platforms](../../docs/platforms.md), [Arm64](../../docs/arm64.md).
- CUDA 13, CMake 3.24+, Ninja, GCC 13+ (Linux), Python 3.12+.
- Enough system RAM for experts that do not fit in VRAM.

## Configure and build

`-DBASALT_MODELS` is required (`all`, or a semicolon list of architecture ids). Leaving it out fails configure.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=all
cmake --build build
```

Binaries land under `bin/`: `basalt`, `basalt-bench`, `basalt-probe`, `basalt-vision`.

Build only the models you need (faster):

| Model | Id |
| --- | --- |
| Qwen3.8-Flash-Next, Qwen4-35B-A3B | `qwen4exp` |
| DeepSeek-V4.1-Flash | `deepseek41` |
| Qwen3.8-27B | `qwen35` |
| Qwen3.6-35B-A3B | `qwen35moe` |
| Hy4-flash | `hy4flash` |
| Inkling 2 Mini | `inkling2` |
| ERNIE-5.5-Flash | `ernie55` |
| Gemma 4 | `gemma4` |
| GLM-5.3-Flash | `glm5next` |

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen4exp
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release "-DBASALT_MODELS=qwen4exp;deepseek41"
```

Prefer Ninja. With Unix Makefiles, pass an explicit `-j` on `cmake --build` so memory stays bounded ([building](../../docs/building.md#the-generator)).

`-DWERROR=ON` makes project warnings errors (CI sets it on Linux).

Install Python deps after the native build:

```sh
pip install -r requirements.txt
```

## Tests

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=all -DBUILD_TESTING=ON
cmake --build build
ctest --test-dir build
```

- Kernel parity tests need a GPU.
- Server tests: `pip install -r requirements-test.txt`, then `python -m unittest discover -s serve/tests -t .` (CI uses `python -m pytest serve/tests`).
- Tool tests CI runs include files under `tools/test_*.py` and `tools/quality_suite/test_score.py`.

## Repository check scripts (touched-code hygiene)

Run the checks that match what you changed; CI `lint` runs these:

```sh
tools/check_platform_boundary.sh
tools/check_stderr_logging.sh
tools/check_cu_includes.sh
tools/check_model_layering.sh
```

Do not invent CMake options, `basalt` flags, or pack names. Prefer `bin/basalt --help`, `bin/basalt --list-flags`, and the docs cited above.
