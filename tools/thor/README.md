# `tools/thor` — building and measuring basalt on a Jetson AGX Thor

Nothing here is needed to build basalt; it is the harness we used to get the numbers in
[`docs/JETSON_THOR.md`](../../docs/JETSON_THOR.md).

## 1. Build, then check what the binary really carries

```sh
cmake -S . -B build-thor -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_ARCHITECTURES=110 -DBASALT_MODELS=all -DBUILD_TESTING=ON
cmake --build build-thor
cuobjdump --list-elf bin/basalt | grep -oE 'sm_[0-9]+a?' | sort | uniq -c   # expect sm_110 (+ sm_110a) only
ctest --test-dir build-thor --output-on-failure
```

## 2. Benchmarks — one model at a time

Thor has one 122.8 GiB pool for CPU and GPU, so never run two engines at once and never build while measuring:

```sh
free -g            # start a model only with plenty of MemAvailable (see the table in docs/JETSON_THOR.md)
./bin/basalt-bench --model /path/X.basalt --community --power-label 130W --submitter <you>
```

`--power-label 130W` is required: NVML reports no power limit for an integrated Thor. The preset runs each phase in a
fresh engine process (cold), which is why a big pack costs several load cycles per run. For a pack whose experts
cannot all be resident (e.g. `Hy4-flash-NVFP4` at 148 GiB), `--community` refuses the SSD-streamed phase; use
`-- -p 16384,65536`-style runs and say so in the notes.

## 3. Figures

```sh
python3 tools/thor/make_thor_basalt_figures.py   # reads thor_basalt_data.json -> docs/images/thor-*.png
```

`thor_basalt_data.json` holds every measured cell (this Thor, upstream's GB10 community rows, and the Strata cells
for the same machine). Add a measured number there rather than editing a chart by hand.
