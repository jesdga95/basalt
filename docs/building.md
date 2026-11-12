# Building and testing

The build commands are in the [README](../README.md). Windows: [platforms](platforms.md).

## What is in the repository

- `src/`, `include/`: the engine (`basalt`, `basalt-bench`, `basalt-probe`, `basalt-vision`).
- `serve/`: the Python server with the OpenAI and Anthropic API and the stats page.
- `tools/`: the converter (`tools/convert/convert.py`), the `.basalt` reader (`model_file.py`), the quality gate (`ppl_gate.py`), the
  greedy-identity check and the tokenizer.
- `tests/`: parity and unit tests. `data/`: expert profiles (`data/profiles`) and benchmark fixtures (`data/bench`).

The build fetches nothing. The ggml and llama.cpp parts Basalt uses (quantization formats, CPU dot products, MMQ) are in `src/` and
`include/basalt/ggml/`, under the MIT licence in `THIRD_PARTY_LICENSES`.

`-DWERROR=ON` makes project warnings errors (CI sets it on Linux).

`-DBASALT_VERIFY_MAX_T=N` widens the verify window from its default 8, which is what lets a prompt-lookup copy that
matched a longer run propose more than 7 tokens. Compile-time, not a flag: the width sizes CUDA graphs and device
buffers, so it is one value for the whole build.

**Above 8 this does not build yet, on purpose.** The GPU side is ready — the grouped kernels tile a group's entries
in sub-groups, the graphs and buffers size from the constant. The window is also bounded by the CPU paths, which
are not: `cpu::MAXT` in `kernels/cpu/expert.hpp`, the CPU NVFP4 and K-quant row kernels' `kMaxT`/`MAXT`, and
`hc_fused.cu`'s `MAXT`, all 8, plus `expert_dispatch.cpp`'s `kMaxWindowEntries`. Widening only the GPU half
compiles and then refuses every request at verifier init — a binary that "built clean" and boots to a dead model —
so a `static_assert` in `decode/verify/lifecycle.cpp` stops the build and names everything that has to move
together. Each of those kernels carries its own bitwise-equality claim, so they move one at a time with a check,
not all at once.

And **8 is the only width anything here has been measured or precision-checked at**: a wide window reduces over more
rows, costs a further pass over each hot expert, loses the DEC_MOE fast path above 8, and the draft policy's cost
table for 9..16 is extrapolated until it measures those widths itself.

## Tests

Configure with `-DBUILD_TESTING=ON`, build, and run `ctest --test-dir build`.

- Kernel parity tests need the GPU. `expert_parity` and `pool_test` use a synthetic fixture; `--file experts.bin` checks real blobs.
- Server tests: `python -m unittest discover -s serve/tests -t .` after `pip install -r requirements-test.txt`.
- Tokenizer parity: register `tokenizer_parity` with `-DBASALT_TOKENIZER_DIR=<a pack's tokenizer/ directory>`.

`basalt-bench` reads its prompts from `data/bench` (run from the repository root, or pass `--fixtures DIR`).
