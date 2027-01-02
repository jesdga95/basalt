# Platforms

Linux x64 and Windows x64 with NVIDIA Blackwell (sm_120), and Arm64 with an integrated Blackwell GPU (sm_121): Linux on the DGX
Spark and Windows on Arm on the RTX Spark laptops, described in [arm64](arm64.md). Linux x64 is where the engine is tested and
benchmarked. CI builds all four and runs the CPU tests on each. The GPU tests and the quality suite need a card.

The main card is this build's Blackwell (sm_120 on x86-64, sm_121 on Arm64), with one exception in the multi-GPU tier: when built with `-DPEER_ADA=ON` or `-DPEER_AMPERE=ON`, a second card of sm_89 (Ada) or sm_86 / sm_80 (Ampere) can be a Flash-Next, GLM-5.3-Flash, DeepSeek or Hy4-flash peer that holds and
computes experts (`gpu-mode peer`, [GPUs](configuration/gpus.md#an-older-peer-card)); every other path and every other
architecture is Blackwell-only.

| | Linux | Windows | Linux Arm64 | Windows Arm64 |
| --- | --- | --- | --- | --- |
| OS | x86-64, AVX2 (AVX-512 used when present) | Windows 10 1903+ x64 | Armv8.2 with the dot product, an integrated sm_121 GPU | Windows 11 Arm64, the same integrated sm_121 GPU |
| Compiler, build | GCC 13+, CMake 3.30+, Ninja | MSVC 19.44+ (VS 2022 or newer), CMake 3.30+ | GCC 13+, CMake 3.30+, Ninja | MSVC 19.44+ (VS 2022 or newer), CMake 3.30+ |
| CUDA, Python | 13, 3.12-3.14 | 13, 3.12-3.14 | 13, 3.12-3.14 | 13.4+, 3.12-3.14 |

CMake 3.30 is what `CMakePresets.json` needs; a configure by hand takes 3.24. The configure checks the CUDA version, the
compiler and the generator before anything compiles ([building](building.md#what-a-build-needs)). uv makes the Python
environment and installs a Python 3.12-3.14 where there is none.

## Release archives

Each release carries `basalt-vX.Y.Z-linux-x64.tar.gz`, `basalt-vX.Y.Z-linux-arm64.tar.gz` (the DGX Spark's, built for 12.1),
`basalt-vX.Y.Z-windows-x64.zip` and `basalt-vX.Y.Z-windows-arm64.zip` (the RTX Spark's, likewise built for 12.1):
`bin/` (`basalt`, `basalt-bench`, `basalt-device`, `basalt-vision`), `serve/`, `tools/` (what the server imports), `data/`,
`docs/`, `pyproject.toml` and `uv.lock`, and the licences.
They hold no CUDA libraries and no Python environment. Needs:

- An NVIDIA driver of the R580 branch or newer. The x64 and Linux Arm64 archives are built with CUDA 13.0.2, whose Linux minimum is
  580.95.05; NVIDIA publishes no Windows minimum since 13.0, so use a current driver there. The `windows-arm64` archive is built
  with CUDA 13.5.0 and needs a Windows-on-Arm driver of the R616 branch or newer (616.41 is what CUDA 13.4 names), the first with
  CUDA support for RTX Spark devices.
  On Linux, 615 builds before 615.71.09 make every reply loop endlessly: if output loops or looks garbled,
  update the driver before anything else.
- cuBLAS 13 (`libcublas.so.13` and `libcublasLt.so.13`; `cublas64_13.dll` and `cublasLt64_13.dll` on Windows), where the
  system finds it: on Linux, the loader's path (`ldconfig` or `LD_LIBRARY_PATH`; a source build also looks in the folder
  of the toolkit it was built with); on Windows, download a CUDA 13 `libcublas` zip from
  `https://developer.download.nvidia.com/compute/cuda/redist/libcublas/windows-x86_64/` (`windows-arm64/` on Arm64) and
  copy `bin\x64\cublas64_13.dll` and `bin\x64\cublasLt64_13.dll` (`bin\arm64\` on Arm64) beside `basalt.exe` (or put
  that folder on `PATH`), or install the CUDA 13 toolkit. The CUDA runtime is linked into the programs. Without cuBLAS
  the programs still start; `bin/basalt doctor` and `bin/basalt serve` say that it is missing and how to install it.
  On a Windows-on-Arm machine the x64 archive cannot load the Arm64 cuBLAS (an x64 process cannot load Arm64 DLLs)
  and refuses the sm_121 GPU: use `windows-arm64` there.
- For v0.9.0 Windows archives and builds using the dynamic MSVC runtime, install the
  [Visual C++ v14 Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist)
  for the archive's architecture. Those executables need it before `doctor` can run. Current source builds
  link the MSVC runtime statically by default.
- glibc 2.38 and a libstdc++ that provides `GLIBCXX_3.4.32` (GCC 13's), on the Linux archives. Both are built on
  Ubuntu 24.04, so they will not start on Ubuntu 22.04 (glibc 2.35) and fail with
  `version 'GLIBC_2.38' not found` and `version 'GLIBCXX_3.4.32' not found`. Build from source on such a host, or use a
  container image; there is no older-baseline archive. A source build on Ubuntu 22.04 needs GCC 13+ and CMake 3.24+,
  which that release does not ship (it has GCC 11.4 and CMake 3.22), so the toolchain has to be raised first.
- The server's Python environment in a `.venv` at the archive's top directory, which `bin/basalt serve` uses when it is
  there. [uv](https://docs.astral.sh/uv/getting-started/installation/) makes it with the versions `uv.lock` pins, and
  installs a Python 3.12-3.14 when the machine has none:

```sh
cd basalt-vX.Y.Z-linux-x64                   # tar xzf the archive first; on Windows unzip it
uv sync
bin/basalt doctor                            # the driver, the GPU, cuBLAS, FFmpeg and the Python packages, one line per problem
```

Then follow the README's quick start from the model download on: `bin/basalt serve --config basalt_config.json`. `bin/basalt-bench` starts the `basalt` beside it and
reads the archive's `data/bench`.

## Container image

The image includes the engine, server, Python environment, cuBLAS and FFmpeg runtime libraries. To run it, install the NVIDIA
container runtime and a compatible host driver.

### Published image

`ghcr.io/jesdga95/basalt` has an image for x64 and Arm64 per release after v0.11.0: `X.Y.Z` is that release, `latest` the newest stable
one. With Compose, run `mkdir -p appdata/basalt models`, add the [pack and configuration](../README.md#load-qwen4) and save this as `compose.yml` beside them:

```yaml
services:
  basalt:
    image: ghcr.io/jesdga95/basalt:latest   # or a version, to update only when you change it
    runtime: nvidia
    environment:
      NVIDIA_VISIBLE_DEVICES: all
    volumes:
      - ./appdata/basalt:/data
      - ./models:/models:ro
    ports:
      - "127.0.0.1:8080:8080"
    restart: unless-stopped
```

`docker compose up -d` starts it, and `docker compose pull && docker compose up -d` updates it. The commands below name the image `basalt`: use the full name instead.

### Build and run

Build from a clean checkout with Docker. Building needs no GPU.
The default target is sm_120 on x86-64 and sm_121 on Arm64.

```sh
docker build -t basalt .
mkdir -p appdata/basalt models
```

To build only two [architectures](building.md#building-only-some-models), for example, add `--build-arg 'BASALT_MODELS=qwen4exp;deepseek41'`
before the final dot. The default `all` skips deprecated architectures.

Put the pack in `models/` and the [configuration](../README.md#load-qwen4) in `appdata/basalt/basalt_config.json`.
Use `/models/` paths in the file and give UID 1000 write access to `appdata/basalt` before starting.

```sh
docker run --rm --runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=all \
    -v "$PWD/appdata/basalt:/data" -v "$PWD/models:/models:ro" -p 127.0.0.1:8080:8080 basalt
```

`/data` holds `basalt_config.json` (v2; `tools/migrations/config_v1_to_v2.py` converts an older file) and takes the server's
folder per model under `~/.cache/basalt`, where `HOME` points: its engine log and, when the conversation disk tier is on, that
tier. A pack is read where it lies, so the packs go on `/models` and the config names them by their mount path
(`/models/<pack>.basalt`); paths in the config are relative to the config file. The entrypoint is
`basalt serve --config /data/basalt_config.json --host 0.0.0.0` and arguments after the image name follow it (`--api-key KEY`).
In `-p 127.0.0.1:8080:8080`, the first port is local to the host and the second must match `server.port` (default 8080).
GPU indices refer to the cards visible inside the container.

The server runs as `basalt` (uid and gid 1000), which owns `/data` and nothing else, and writes only to `/data` and `/tmp`, so the
image runs with a read-only root. `/data` has to be writable by uid 1000 in the container, a folder Docker created or an older
image wrote included: `sudo chown -R 1000:1000 appdata/basalt` once. A daemon with `userns-remap` runs uid 1000 as the remap
range's start plus 1000 on the host (`grep dockremap /etc/subuid`), so chown to that uid instead. With rootless Docker or Podman,
run the chown in the container:
`docker run --rm --user 0 --entrypoint chown -v "$PWD/appdata/basalt:/data" basalt -R 1000:1000 /data`. With Podman,
`--userns=keep-id:uid=1000,gid=1000` instead keeps a folder its user owns writable.

### Hardened deployment

This example uses one GPU, a read-only root and an API key file. It drops all capabilities and limits the process count.

```sh
docker run -d --name basalt --runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=0 \
    --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges --pids-limit 2048 \
    -v "$PWD/appdata/basalt:/data" -v "$PWD/models:/models:ro" -v "$PWD/secrets:/run/secrets:ro" \
    -p 127.0.0.1:8080:8080 basalt --api-key-file /run/secrets/api_key
```

The key is in `secrets/api_key`, readable by uid 1000. The folder is mounted rather than the file, since a runtime may not
create a file's mount point in a read-only root. `--pids-limit` counts threads, and the CPU expert pool scales with core/thread
count: raise it on a machine with very many cores.

Benchmark and quality numbers describe native runs, not the container.

## Platform code

OS code lives only behind the platform layer: [platform code](architecture/platform-code.md).

## FFmpeg for video

Video input loads FFmpeg's shared libraries at run time (libavformat, libavcodec, libavutil and libswscale of release 6, 7, 8 or 9;
the release archives do not include them). It never runs `ffmpeg`, so an `ffmpeg` executable on `PATH` does not enable video. Linux: the distribution's runtime packages (`libavformat62` and its siblings on Ubuntu 26.04, `libavformat60`
on 24.04), found by the system loader. Windows: a shared FFmpeg build (`avformat-62.dll` for 8, `avformat-63.dll` for 9, and the rest, from gyan.dev or BtbN) beside
`basalt.exe` or in a `PATH` directory; the current directory is never searched. The gyan.dev essentials and full zips ship a static
`ffmpeg.exe` with no DLLs, so `ffmpeg -version` works while `basalt doctor` still reports no FFmpeg libraries found; an installer
that puts only the executables on `PATH` has the same effect. Use the shared zip instead, keep its DLLs together, and open a fresh
terminal after adding the folder to `PATH`. Without them video is off and the server says why.
`basalt doctor` prints `video input: <release> from <path>` when they load, or a warning with the reason when they do not.
GPU decoding needs an FFmpeg build with NVDEC (the distribution packages and the gyan.dev and BtbN builds have it); without it
frames decode on the CPU.

## WSL2

The Linux archive runs under WSL2 on the Windows driver's CUDA libraries (`/usr/lib/wsl/lib`, which forwards to the driver store
under `/usr/lib/wsl/drivers/`).

- A Linux NVIDIA driver package inside the distribution (Ubuntu's `libnvidia-compute-*`, which a CUDA meta-package or unattended
  upgrades can pull in) puts its own `libnvidia-ptxjitcompiler.so.1` in `/usr/lib/x86_64-linux-gnu`. `/usr/lib/wsl/lib` has none,
  so the Windows driver's `libcuda` loads that copy, whose version does not match it, and the engine dies at start with `SIGSEGV`
  inside `cudaGetDeviceCount` (`__cuda_CallJitEntryPoint` in the stack). Remove the package (NVIDIA's WSL guide says not to install
  a Linux driver inside WSL), or put the driver store folder, which holds the matching library, first on the library path:

```sh
export LD_LIBRARY_PATH="$(dirname "$(ls /usr/lib/wsl/drivers/nv_dispi.inf_amd64_*/libnvidia-ptxjitcompiler.so.1 | head -1)"):$LD_LIBRARY_PATH"
```

- If startup spends most of its time on `placed   ram`, check where the `.basalt` file lives. A pack under `/mnt/c`
  is read through the Windows mount even when the executable is on Linux. Try the same pack on the
  [distribution's Linux filesystem](https://learn.microsoft.com/en-us/windows/wsl/filesystems), for example under
  `~/models`. Check free space both inside the distribution and on the Windows drive holding its virtual disk before
  copying. Keep the build and flags fixed and compare cold starts. A warm file cache can hide the difference.
- WSL2 reports every disk as rotational (`lsblk -d -o NAME,ROTA` shows 1 for SSDs too), so the start-up warning that the n-gram
  table is on a rotational disk appears there whatever the drive is.
- WSL2 [limits page-locked host memory](https://docs.nvidia.com/cuda/wsl-user-guide/index.html#known-limitations-for-linux-cuda-applications)
  (`cudaHostAlloc` and `cudaHostRegister` refusals, with `hv_vmbus: Failed to establish GPADL` in the kernel log), far below
  the guest's RAM. Basalt falls back to pageable host memory for resident experts and the image encoder's weights; if the GPU
  sidecar or the default pools hit mapped or pinned allocation errors (such as `verify: mapped staging allocation failed`
  after a failed `cudaHostRegister`), lower `--conversation-cache-mib` / `--checkpoint-pool-mib` (keeping room for at least
  two checkpoints) or try `--vision cpu` (slower, no weight pinning). Under systemd, make sure `/usr/lib/wsl/lib` is on
  `PATH` so `nvidia-smi` is found.

## Windows limitations

- Portable host registrations stay within the visible adapters' DXGI non-local allowances, leaving driver headroom.
  Whole-expert slices retain their own device aliases; the unregistered tail is locked in the working set.
  Qwen and DeepSeek's resident RAM tiers share CUDA host VMM when supported, with ordinary registration as the fallback.
  Host VMM mappings and their pin budget stay scoped to the model's cards, not an extra card visible for an offloaded
  encoder or drafter.
  For host VMM mapped to one adapter, Basalt leaves 2% of the DXGI non-local budget (at least 1 GiB) plus 512 MiB
  for delayed usage updates. Once the tier is in, the buffers of Mistral 5's routed reads may use those 512 MiB, never the
  rest of the reserve. The local VRAM limit can still leave some layers pageable.
  Allocation-backed pins stay in RAM across SLEEP/WAKE; the expert caches can still return their VRAM.
- The driver charges every GPU allocation and all page-locked RAM to the commit charge (RAM plus page file), so a model
  with experts in RAM can need more commit than it uses RAM. A load that cannot pin its memory says how much commit was
  free; when that is near zero, a larger page file lets it load. RAM and commit are judged apart: what the engine puts in
  RAM is sized to fit both (the experts and the host buffers within the free commit charge; those, the reserve and the
  OS file cache's share within the free RAM, since the cache takes no commit charge). The start log says `commit charge`
  when that bounds the plan. A low commit charge alone stops neither a load nor a request, since the GPU's memory may be
  what filled it. Below the RAM reserve the engine parks no conversations in RAM and says `commit charge low`. It stops with
  `commit charge used up` only when under 64 MiB are left and Windows refuses to commit more (a system-managed page file
  grows first).
- The shared expert tier and the prompt paths beside it read file experts around the file cache unless the free RAM can
  cache every one of them, so the cache does not grow into the RAM reserve. NTFS runs such reads one at a time, since the
  pack is also mapped, so each takes up to several MiB. A failed direct read falls back to the file cache. Where they all
  fit, the reads stay cached, except beside an automatically sized tier of a layer split's stage or with peer cards.
- Large pages need "Lock pages in memory" (Administrators). Without it the engine uses 4 KiB pages and says so at start.
- No shared arena files and no cgroup limits. `--ple-io direct` reads through the file cache.
- `basalt serve` runs the Python server as a child.
- A display-attached GPU can hit the driver's timeout (TDR). Raise `TdrDelay` under `HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers`.
- A card that drives the desktop has VRAM that moves between starts, so greedy output can differ run to run. Pin `expert-cache` and raise
  `vram-reserve-mib` for reproducible output.
- Quality is not measured on Windows, and there are no headline benchmark numbers for it. Report Windows problems as issues labelled `windows`.
- CI has no card, so it never runs a `gpu`-labelled test and sees none of the ones that fail everywhere. On the Windows-on-Arm machine
  the archive is built for, the CPU suite passes in full, and the GPU suite's failures are these: three tests weigh output against
  hashes recorded on another machine from inputs drawn with `std::normal_distribution`, whose numbers belong to the standard
  library, and `prefill_mmq_mxfp4_test`'s gate/up check on IQ2_XS and IQ2_S sits at 1.5e-5 against its 1e-5 tolerance; neither is
  re-recorded or retuned from one machine. `gqa_attn_parity`'s frozen hashes have a set for each library's draws and take the MSVC
  one on this machine, so its difference is not the draws: the runs that read the int8 cache answer the recorded bits and the ones
  that read the fp16 cache do not. What looked like an engine failure here was the check's own: `dense_tc_parity`'s
  swiglu-down uploaded its weights and its gate and up with `cudaMemcpy`, which is the legacy stream, and launched them on
  the non-blocking stream the file uses everywhere else, so a pageable copy still in flight raced the launch; the file's
  other two launch sites put a device synchronize first for that reason. #2085 queued the three copies on the launch's own
  stream and the check passes; no engine path was involved.

## Building on Windows

From any shell, with Visual Studio 2022 or newer (its "Desktop development with C++" workload) and the CUDA toolkit
installed after it:

```bat
cmake --workflow --preset release
```

The preset uses the newest installed Visual Studio and needs no Developer prompt. Basalt checks the CUDA toolkit
named by `CUDA_PATH` for Visual Studio integration. To select a specific toolkit, start with a fresh build directory
and run the configure and build steps separately. Replace `<path>` with the toolkit directory.

```bat
cmake --preset release -T "cuda=<path>"
cmake --build --preset release
```

A Ninja build runs from a Developer command prompt for the architecture being built (or after `vcvarsall.bat x64`,
`vcvarsall.bat arm64` on an Arm64 machine):

```bat
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build
ctest --test-dir build -L cpu -j 8 --output-on-failure
```

Run configure and build with the same console code page and compiler language. If a previous build printed
`/showIncludes` lines and `ninja -C build -t deps` shows zero dependencies for C++ objects, reconfigure and run
`cmake --build build --clean-first` once to replace those objects and their missing header records.

On Arm64 the CUDA architecture defaults to 121 and CUDA 13.4 or newer is needed, the first with Windows-on-Arm support
([arm64](arm64.md)). An x64 prompt on an Arm64 machine builds an x86-64 binary, which then refuses that GPU at start.

The executables land in `bin/` whatever the generator is (a Visual Studio generator would otherwise put them in `bin/Release`, away from `data/`).

`-DBASALT_MODELS` builds some models only, as everywhere ([building](building.md#building-only-some-models)).

If tests fail to create fixtures, point `TEMP` and `TMP` into the build tree. CUDA 13.2+ headers need `/Zc:preprocessor`; the CMakeLists
passes it to nvcc's host compiler.

### Checking incremental builds with Ninja

If MSVC's `/showIncludes` prefix differs from the one CMake recorded for Ninja, a header edit can leave objects built
against different layouts. With `-DBUILD_TESTING=ON`, check that Ninja recorded a known C++ header before a full build:

```bat
cmake --build build --target platform_compiler_test
ctest --test-dir build -R "^ninja_header_deps$" --no-tests=error --output-on-failure
```

For Ninja Multi-Config, add `--config Release` to the build and `-C Release` to CTest. A `STALE` entry means the dependency
log no longer matches the object. Rebuild the test target first.

If Ninja reports `#deps 0` or omits `basalt/platform/compiler.hpp`, configure in a fresh build folder and build from the
same Developer command prompt, keeping the compiler language and code page unchanged. With the English MSVC language
pack installed, you can run `set VSLANG=1033` before both steps. If using a compiler cache, retry without it. Repeat
the check in the new folder, then rebuild all targets there. Until the check passes, use `cmake --build build --clean-first`
after each header change.

## Numerics across the two builds

The CPU expert kernels are compiled by MSVC on Windows and GCC on Linux, AVX2 and AVX-512 on x86-64 and NEON on Arm64. On one
commit, `expert_parity` and `pool_test` give 0 failures on both, and the pool output matches the serial run bit for bit.

Greedy tokens can differ across the builds. One build matches itself run to run, so the difference is the host compiler's CPU expert code. Quality of the Windows build has not been run ([quality](precision/quality-suite.md)).
