# Experimental Vulkan and HIP backends

CUDA remains the default. Select one AMD backend per build. The Linux
test workers use a host tokenizer and CPU expert fallback. The Qwen4
worker requires AVX2, F16C and FMA. Vulkan requires a loader, headers
and glslc. HIP requires headers, the HIP runtime and HIPRTC.

From an activated project environment, set `backend` to `VULKAN` or
`HIP` and choose a fresh build directory in `build`.

```sh
cmake -S . -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DANDESITE_BACKEND="$backend" -DBUILD_TESTING=ON -DANDESITE_HOT_EXPERTS=ON
cmake --build "$build"
ctest --test-dir "$build" -L cpu --output-on-failure
```

Check that the requested compute test executable was built. A host-only
build can pass CPU tests without the device SDK. Keep the Vulkan shaders
with the executable from the same build.

## Scope and validation

The experimental worker targets split Qwen4-35B-A3B AD-IQ3_S GGUF weights.
Registry and synthetic pack tests check file identification only. The
worker uses greedy decoding and defaults to 2,048 FP32 cache cells.
One-token drafting and a single still image with a compatible F16
projector are optional. See `python -m serve.native_amd --help` for
the loopback API. Image transcription accuracy remains unverified.

The matched worker checks a greedy reference and two consecutive batches
of 12 tokens. The CPU fixture uses GGML_CPU_TILED_MM=0 to pin the expert
reduction order. Sparse attention uses separate batched and single-row
projections and accumulates scaled scores per head. The index test
covers those schedules. A selector size test alone cannot establish
end-to-end context capacity.

On the upstream integration branch both Release builds passed 26 CPU
tests each. The native Python suite passed 13 tests with 32 subtests.
The 14 opt-in tests requiring external fixtures or devices were skipped.
GPU parity, CUDA compatibility, throughput and model quality on this
revision still need independent verification.
