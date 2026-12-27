# Building and testing

`cmake --workflow --preset release` configures `build/` and builds the default models into `bin/` and the server's Python
environment into `.venv` (the [README](../README.md)'s quick start). The rest of this page is for builds of your own:
some models, the tests, another generator. Windows: [platforms](platforms.md).

## What a build needs

The configure checks these before anything compiles, and stops with one line naming what is missing, what it found and
where to get it:

- nvcc. The minimum is the major.minor part of the default `CUDA_VERSION` in `.github/workflows/release.yml`.
  On a fresh configure, set `-DCMAKE_CUDA_COMPILER=/path/to/nvcc` to choose it, or set `CUDACXX`. Otherwise the
  search uses `CUDA_PATH` as a hint before `PATH`, with `/usr/local/cuda/bin` as a fallback. Visual Studio uses
  the toolkit of the toolset's `cuda=` or of `CUDA_PATH`, which needs its Visual Studio integration.
- A generator Basalt builds with: Ninja (with `ninja` on `PATH`; on Windows, inside the Visual Studio environment), Unix
  Makefiles, or Visual Studio 2022 or newer.
- GCC 13 or newer on Linux, MSVC 19.44 or newer on Windows. Clang is accepted as it is, untested.

`CMakePresets.json` needs CMake 3.30 or newer (it picks the host's preset file under `cmake/presets/`); a configure by hand
needs 3.24.

To compare a source build with an archive, check the `basalt: nvcc` line at configure time against the archive's
`cuda_version` in the [release manifest](release-manifest.md). The toolkit can differ by platform.

For example, the decode window products convert FP4 (E2M1) and FP8 (E4M3) to BF16 directly with CUDA 13.2 or newer
and through FP16 with 13.0 or 13.1. Switching between these paths requires a rebuild.

## The server's Python environment

The `python_env` target, part of every build, runs `uv sync --locked --inexact` in the source tree: `.venv` there gets the
packages `pyproject.toml` names at the versions `uv.lock` pins, and uv installs a Python 3.12-3.14 when the machine has none.
`basalt serve` runs the server with that interpreter. Packages added to `.venv` by hand are left in place. The build runs it
again after `pyproject.toml` or `uv.lock` changes, or when `.venv` is deleted.

uv is the one on `PATH`, or `-DBASALT_UV=/path/to/uv`. Without one, the configure downloads the uv release
`cmake/python_env.cmake` pins into the build folder and checks it against its SHA256. `-DBASALT_PYTHON_ENV=OFF` leaves the
environment to you (`uv sync` by hand, as for a release archive). `uv sync --group test` adds what the tests need.

## The CUDA libraries

The CUDA runtime is linked into every program. cuBLAS and cuBLASLt are loaded on first use, through one table of the
functions Basalt calls (`cmake/cublas.cmake`, `src/platform/cublas_library.cpp`): Linux asks the system loader for
`libcublas.so.13` (`LD_LIBRARY_PATH`, then the toolkit's library folder, which a source build writes into each program
as its RUNPATH, then the loader's cache), Windows looks beside `basalt.exe` and in each `PATH` directory for
`cublas64_13.dll`. `-DBASALT_CUDA_RUNPATH=OFF` leaves the RUNPATH out, as the release archives do. A program therefore starts without them; `basalt doctor` reports whether they load, and a run that
needs them without them stops with one line saying how to install them. A call to a cuBLAS function the table does not
hold fails to link: add it to the list in `src/platform/cublas_library.cpp`.

## What is in the repository

- `src/`, `include/`: the engine (`basalt`, `basalt-bench`, `basalt-vision`).
- `serve/`: the Python server with the OpenAI and Anthropic API and the stats page.
- `tools/`: the converter (`tools/convert/convert.py`), the `.basalt` reader (`model_file.py`), the quality suite (`quality_suite/`), the wikitext KLD gate (`ppl_gate.py`), the
  greedy-identity check and the tokenizer.
- `tests/`: parity and unit tests. `data/`: expert profiles (`data/profiles`) and benchmark fixtures (`data/bench`).

The build fetches nothing. The ggml and llama.cpp parts Basalt uses (quantization formats, CPU dot products, MMQ) are in `src/` and
`include/basalt/ggml/`, under the MIT licence in `THIRD_PARTY_LICENSES`.

`-DWERROR=ON` makes project warnings errors (CI sets it on Linux).

## The generator

The release preset uses Ninja on Linux and Visual Studio on Windows. Its two steps also run alone, and take options:

```sh
cmake --preset release -DBASALT_MODELS=qwen4exp -DBUILD_TESTING=ON
cmake --build --preset release
```

By hand (on Windows from a Developer prompt, [platforms](platforms.md#building-on-windows)):

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

By hand, build with Ninja (`-G Ninja`; `ninja-build` on Debian and Ubuntu). `cmake --build build` then runs one compile a CPU thread
(Ninja's default; `-j <n>` sets another number), and a compile starts as soon as a thread is free: the libraries compile side by
side.

With Unix Makefiles, what CMake picks on Linux when `-G` is left out, a library's sources wait until every library it links is
built, so threads sit idle: the same all-models build takes about a third longer at the same `-j`. There `cmake --build build -j`
without a number puts no limit on the compiles that run at once, and the build can use more memory than the machine has (a
compile takes up to about 1 GB); give the number, as in `cmake --build build -j 16`.

The generator is fixed when a build folder is first configured: to change it, configure into a new folder or delete the old one.

## Building often

[ccache](https://ccache.dev) keeps compiled objects across build folders and worktrees; name it for all three languages:
`-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache`. Without a
launcher, GCC builds load the standard library from one precompiled header (`cmake/precompiled_header.cmake`); ccache cannot
see through it, so a launcher turns it off. Without one, files that belong together are also compiled as one
(`cmake/batches.cmake`), so a name that a file keeps to itself must not appear in its neighbours; `tools/check_batches.py
build` says which ones do.

## Optional host optimizations

These three settings are disabled by default and work independently on Linux with GCC for C, C++ and the nvcc host passes.
Use a separate worktree for each build that needs its own `bin/`. Replace `PACK` with the model file.

- `-DBASALT_HOST_TUNE=<cpu>` passes `-mtune=<cpu>` to C, C++ and the nvcc host compiler. For example, use
  `-DBASALT_HOST_TUNE=znver5` or `-DBASALT_HOST_TUNE=skylake`. CMake checks that all three accept the target.
  Tuning preserves the baseline ISA, per-file vector flags and runtime CPU checks. To restore the compiler default,
  reconfigure with `-DBASALT_HOST_TUNE=`.
- `-DBASALT_PGO=GENERATE` instruments C and C++ with thread-safe counters. Train on representative requests and
  reconfigure the same build folder with `-DBASALT_PGO=USE` to read its `pgo/` profiles. Keep the source, compiler,
  paths and other options fixed between stages. Use a fresh build folder when any of them change.

```sh
cmake -S . -B build-pgo -G Ninja -DBASALT_MODELS=mistral5 -DBASALT_PGO=GENERATE
cmake --build build-pgo --target basalt-bench
bin/basalt-bench --model PACK -t conv,struct,prose
cmake -S . -B build-pgo -DBASALT_PGO=USE
cmake --build build-pgo --target basalt-bench
```

- `-DBASALT_BOLT=ON` keeps relocations in `basalt` and adds two targets. Install `llvm-bolt` and its instrumentation
  runtime. The instrumented engine writes `basalt.fdata` in the build folder at exit. Train it in one session and
  optimize the same binary before rebuilding. The optimized copy leaves `bin/basalt` in place.

```sh
cmake -S . -B build-bolt -G Ninja -DBASALT_MODELS=mistral5 -DBASALT_BOLT=ON
cmake --build build-bolt --target basalt-bench bolt-instrument
bin/basalt-bench --engine bin/basalt-instrument --model PACK -t conv,struct,prose
cmake --build build-bolt --target bolt-optimize
bin/basalt-bench --engine bin/basalt-bolt --model PACK -t conv,struct,prose
```

To combine all three, add `-DBASALT_HOST_TUNE=znver5 -DBASALT_BOLT=ON` to the first PGO configure. After the `USE` build,
run the BOLT steps starting with the `bolt-instrument` build, replacing `build-bolt` with `build-pgo`.

## Building only some models

`-DBASALT_MODELS=<ids>` takes a semicolon list of architecture ids or `all` (the default). `all` includes new models
automatically and skips deprecated architectures. Use the IDs below. Selecting one ID includes all models in its row.

Qwen3.6-35B-A3B is deprecated. Use [Qwen4-35B-A3B](models/qwen4-35b-a3b.md) or explicitly include `qwen35moe` to run
an existing pack. Both Qwen3.6-27B and Qwen3.8-27B still use `qwen35` in the default build.

| Model | Id |
| --- | --- |
| Qwen3.8-Flash-Next, Qwen4-35B-A3B | `qwen4exp` |
| DeepSeek-V4.1-Flash | `deepseek41` |
| Qwen3.6-27B, Qwen3.8-27B | `qwen35` |
| Qwen3.6-35B-A3B (deprecated, opt-in) | `qwen35moe` |
| Hy4-flash, Hy4.1-flash | `hy4flash` |
| Inkling 2 Mini | `inkling2` |
| ERNIE-5.5-Flash | `ernie55` |
| Gemma 4 | `gemma4` |
| GLM-5.3-Flash | `glm5next` |
| Mistral 5 Nano | `mistral5` |
| Muse Glimmer 1.5 | `museglimmer` |

```sh
cmake -S . -B build -DBASALT_MODELS=qwen4exp                  # Flash-Next and Qwen4-35B-A3B only
cmake -S . -B build -DBASALT_MODELS=deepseek41                # DeepSeek only
cmake -S . -B build -DBASALT_MODELS=qwen35                    # dense 27B models
cmake -S . -B build -DBASALT_MODELS=qwen35moe                 # Qwen3.6-35B-A3B only
cmake -S . -B build -DBASALT_MODELS=hy4flash                  # Hy4-flash and Hy4.1-flash
cmake -S . -B build -DBASALT_MODELS=inkling2                  # Inkling 2 Mini only
cmake -S . -B build -DBASALT_MODELS=ernie55                   # ERNIE-5.5-Flash only
cmake -S . -B build "-DBASALT_MODELS=qwen4exp;deepseek41"     # a list; quote the semicolon
```

For single-configuration generators, Basalt defaults to `Release` when no build type is set. Pass `-DCMAKE_BUILD_TYPE=Debug` to build with debug settings.

An unknown id or an empty value stops the configure and names the valid ids. A pack of a model the build left out fails at load with
`architecture is 'deepseek41', a Basalt model this build left out (built with BASALT_MODELS=qwen4exp); rebuild with cmake
-DBASALT_MODELS="qwen4exp;deepseek41" to load it`. The value is kept in the build folder's cache: to change it, pass the option again (`-DBASALT_MODELS=all` goes back to the defaults).

## Tests

Configure with `-DBUILD_TESTING=ON`, build, and run `ctest --test-dir build`.

- Kernel parity tests need the GPU. `expert_parity` and `pool_test` use a synthetic fixture; `--file experts.bin` checks real blobs.
- Python tests: `uv sync --group test`, then `.venv/bin/python -m pytest -q` from the repository root. `pytest.ini` names `serve/tests` and `tools`, so the server, tool, converter and migration tests run in one pass. CTest runs drivers that take a native executable as an argument.
- Tokenizer parity: register `tokenizer_parity` with `-DBASALT_TOKENIZER_DIR=<a pack's tokenizer/ directory>`.

A tail over-read is a read past the last byte a tensor owns, and the driver hands out device memory in slabs, so a plain
`compute-sanitizer --tool memcheck` misses one that lands in a neighbouring allocation's bytes. `tools/run_sanitizer.sh`
runs a parity test under `--tool memcheck --padding 65536`, which puts a guard band after every allocation, and first
runs two controls that plant an over-read and must fault: without them a green run proves nothing. The sanitizer returns
the target's own exit status, so the gate reads the error count the sanitizer prints as well: a target that trips an
over-read and still exits 0 is not a pass.

`basalt-bench` reads its prompts from `data/bench` (run from the repository root, or pass `--fixtures DIR`).
