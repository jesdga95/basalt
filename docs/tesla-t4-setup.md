# Running Basalt-T4 on NVIDIA Tesla T4 (`sm_75`)

> **Attribution:** Basalt-T4 is a fork of [`jesdga95/basalt`](https://github.com/jesdga95/basalt) (MIT License), preserving upstream attribution and licensing (`LICENSE`, `THIRD_PARTY_LICENSES`).

## Hardware & Software Requirements

- **GPU:** NVIDIA Tesla T4 (Turing, `sm_75`, 16 GB GDDR6)
- **OS:** Linux x86_64 (Ubuntu 22.04 / 24.04 recommended)
- **Host compiler:** GCC 13+ (`g++-13`), CMake 3.24+, Ninja
- **CUDA Toolkit:** Version compatible with `sm_75` (upstream `release.yml` pins `13.0.2`; check `cmake/requirements.cmake` if using CUDA `12.x`)
- **Python:** 3.10+ with `uv` (for the OpenAI/Anthropic-compatible API server in `serve/`)

## Building for Tesla T4 (`sm_75`)

```bash
chmod +x scripts/build_t4.sh
./scripts/build_t4.sh build-t4 all
```

Or manually with CMake:

```bash
cmake -S . -B build-t4 \
  -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DBUILD_TESTING=ON

cmake --build build-t4 -j "$(nproc)"
```

## Diagnostics & Static Checks

Run the built-in static compatibility audit (works with or without a GPU):

```bash
python3 tools/t4_compat_check.py --summary
```

Run the Turing software conversion & dispatch unit test (CPU-runnable):

```bash
g++ -std=c++20 -O2 -Iinclude tests/cuda/turing_compat_test.cpp -o /tmp/turing_compat_test
/tmp/turing_compat_test
```

On a machine with a Tesla T4 GPU:

```bash
./build-t4/bin/basalt doctor
```

Verify no Hopper/Blackwell PTX leaked into the compiled `sm_75` binary:

```bash
cuobjdump --dump-ptx build-t4/bin/basalt \
  | grep -E 'tcgen05|wgmma|cp\.async\.bulk|mbarrier|griddepcontrol|e2m1x2|e4m3x2' \
  || echo "No unsupported PTX found"
```

## Running the OpenAI-Compatible API Server

Basalt-T4 preserves upstream's `serve/` OpenAI-compatible API server:

- `GET /v1/models`
- `POST /v1/chat/completions` (supports SSE streaming, system/user/assistant messages, temperature, top_p, max_tokens, usage stats)
- `POST /v1/completions`

Example `basalt_config.json` tuned conservatively for 16 GB VRAM:

```json
{
  "version": 2,
  "models": [
    {
      "model": "models/your-model.basalt",
      "alias": "basalt-t4",
      "gpu": 0,
      "kv": "int8",
      "max-context": 8192
    }
  ],
  "server": {
    "port": 8080
  }
}
```

Start the server:

```bash
./build-t4/bin/basalt serve --config basalt_config.json
```

## Known Limitations (Honest Status)

1. **No physical Tesla T4 / `nvcc` validation was run in this environment.** Full `sm_75` compilation and real model inference must be executed on a Tesla T4 host before claiming runtime support for any specific model or quantization format.
2. **Remaining model-specific PTX/smem kernels:** While the shared headers (`ptx_async.cuh`, `mma_f16.cuh`, `fp4_cvt.cuh`, `mmq/mma.cuh`, `cuda_cc.hpp`) now include Turing `sm_75` backends and software fallbacks, several model-specific `.cu` files under `src/prefill/` and `src/models/` still contain raw inline `cp.async`, `mbarrier`, `fence.mbarrier_init.release.cluster`, or `99 KiB` shared-memory assumptions. Run `python3 tools/t4_compat_check.py` to see the exact file-by-file inventory.
3. **CUDA version pin:** Upstream `cmake/requirements.cmake` reads `CUDA_VERSION: "13.0.2"` from `.github/workflows/release.yml`. If building on a Tesla T4 host with CUDA 12.x, update that check only after verifying CCCL/host-compiler compatibility.
4. **No silent CPU fallback:** Unsupported hardware features return explicit errors rather than silently falling back to CPU execution.
