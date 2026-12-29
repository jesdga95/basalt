<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/basalt-lockup-dark.png"><img src="assets/basalt-lockup-light.png" alt="Basalt-T4" width="480"></picture></p>

<h1 align="center">Basalt-T4</h1>

<p align="center">
  Fork of <a href="https://github.com/jesdga95/basalt"><strong>jesdga95/basalt</strong></a> (v0.11.0, MIT) ported for <strong>NVIDIA Tesla T4 (Turing, <code>sm_75</code>, 16 GB GDDR6)</strong>.
</p>

## Status (Honest Summary)

| Check | Status | Details |
| --- | --- | --- |
| Full `sm_75` build (`BASALT_MODELS=all`) | **PASS** | `696/696` Ninja targets, `0` errors (`CUDA 13.0.88`, `GCC 13.3.0`, `-DCMAKE_CUDA_ARCHITECTURES=75`) |
| `bin/basalt` PTX audit (`cuobjdump --dump-ptx`) | **PASS** | `158 .target sm_75`, `0` unsupported Hopper/Blackwell/Ampere PTX hits (`6,556,806` PTX lines) |
| Turing Tensor Core instructions emitted | **Active** | `18,948` `mma.sync.aligned.m16n8k8` (FP16), `74,576` `mma.sync.aligned.m8n8k16` (INT8), `5,108` `ldmatrix` |
| CPU unit test (`tests/cuda/turing_compat_test.cpp`) | **PASS** | Bit-exact E2M1 (16 codes), E4M3FN (256 codes), packed helpers, and arch dispatch |
| Benchmark harness (`benchmarks/t4_bench.py --self-test`) | **PASS (mock)** | Local mock SSE test only — refuses to run without `nvidia-smi` for real runs |
| Physical Tesla T4 inference & benchmarks | **Not yet run** | Built in a CPU-only Linux VM; no GPU inference or tok/s numbers are claimed yet |

> **Important:** No model (especially no MoE model) is claimed as runtime-verified on Tesla T4 until real inference tests pass on physical hardware. Several Hopper/Blackwell-only kernels (TMA, `mbarrier`, thread-block clusters, `mxf8f6f4`, `bf16`/`tf32` MMA in `qwen4exp`/`mistral5`) are guarded with explicit `__trap()` stubs rather than silent no-ops or silent CPU fallbacks.

## What Changed for Turing (`sm_75`)

- **Turing backend & dispatch** (`include/basalt/backend/cuda/turing/`, `include/basalt/backend/cuda/dispatch/arch_dispatch.hpp`):
  - `turing_arch.cuh`: Tesla T4 limits (16 GiB VRAM, 40 SMs, **64 KiB** max opt-in shared memory).
  - `turing_fp_cvt.cuh`: bit-exact software E2M1 (FP4) and E4M3FN (FP8) → IEEE 754 FP16 conversions.
  - `turing_mma.cuh`: native `mma.sync.aligned.m16n8k8` (FP16) & `m8n8k16` (INT8) wrappers + Ampere decomposition.
  - `turing_copy.cuh`: synchronous global→shared copy fallbacks replacing `cp.async` (`sm_80+`).
  - `turing_warp_reduce.cuh`: exact `__shfl_xor_sync` replacements for `redux.sync` / `__reduce_*_sync`.
- **Core, prefill, vision & Gemma 4 active Turing paths**: `libmmq.a` (25/25 `.cu`, `m8n8k16`, smem ≤ 63,808 B), `gqa_attn`, `q8_mma`, `head_topk`, `q6k_vhead`, `q80_screen`, `moe_iq_*` (all 7 converted from zero-PTX stubs to `m8n8k16` ≤ 64 KiB), `fp8_gemm`, `window_gemm`, `vision_kernels`, `expert_tile` (FP16), and `gemma4/kernels/attn_mma.cu` (max **60.5 KiB** smem, `m16n8k8=2016`).
- **Build & CI**: `-DCMAKE_CUDA_ARCHITECTURES=75` (`75-real`), optional `-DPEER_TURING=ON`, CMake preset `t4-sm75` (`cmake/presets/Linux.json`), `scripts/build_t4.sh`, and GitHub Actions workflow `.github/workflows/t4-sm75.yml` (includes `cuobjdump` PTX gate and opt-in self-hosted Tesla T4 smoke job).
- **Docs & audits**:
  - [Tesla T4 Setup Guide](docs/tesla-t4-setup.md)
  - [Turing Compatibility Report](docs/turing-t4-compatibility.md)
  - [Core Kernel Audit](docs/audit-core-kernels.md)
  - [Model Kernel Audit](docs/audit-model-kernels.md) (recommended first real-inference target: **Gemma-4-12B**, `-DBASALT_MODELS=gemma4`)
  - [Initial `nvcc` Error Inventory](docs/t4-nvcc-errors.md)
  - [Static Scanner](tools/t4_compat_check.py) & [Benchmark Harness](benchmarks/t4_bench.py)

## Quick Start (Linux + Tesla T4)

```sh
git clone -b basalt-t4 https://github.com/kfkhyustargazee/basalt-t4.git
cd basalt-t4

# Build (recommended first real-inference target for 16 GB VRAM: gemma4)
./scripts/build_t4.sh build-t4 gemma4
# Or build all 11 architectures:
# ./scripts/build_t4.sh build-t4 all

# Check driver, GPU, cuBLAS, Python env, and ports
./bin/basalt doctor

# Run static sm_75 compatibility scanner
python3 tools/t4_compat_check.py --summary
```

Once the OpenAI-compatible server (`GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions` with SSE streaming) is running on a real Tesla T4 host:

```sh
./bin/basalt serve --config basalt_config.json
python3 benchmarks/t4_bench.py --require-t4 --url http://127.0.0.1:8080
```

---

## Upstream Basalt README

Basalt is a local inference engine for large language models: **Qwen3.8-Flash-Next**, **DeepSeek-V4.1-Flash**, **Qwen3.8-27B**, **Qwen4-35B-A3B**, **Qwen3.6-35B-A3B** (opt-in), **Hy4.1-flash**, **Hy4-flash**, **Inkling 2 Mini**, **ERNIE-5.5-Flash**, **Gemma 4**, **GLM-5.3-Flash**, **Mistral 5 Nano** and **Muse Glimmer 1.5**. It runs
on an NVIDIA Blackwell GPU (sm_120) on Linux and Windows x64, and on the integrated Blackwell of the DGX Spark and the RTX Spark
(Arm64, sm_121), with what does not fit in VRAM
(the experts of a mixture-of-experts model) in system RAM, and optionally on more GPUs. The server speaks the OpenAI and Anthropic APIs. Website: [basaltllm.com](https://basaltllm.com).

<p align="center"><img src="docs/img/frontend.webp" alt="The Basalt web UI while a reply streams" width="720"></p>

**Help wanted:** spare Blackwell compute for testing? See [Contributing](CONTRIBUTING.md#other-ways-to-help).

Questions, help or just hanging out: join the [Discord](https://discord.gg/HMakYWw9G6).

<p align="center">
  <a href="https://github.com/sponsors/jesdga95"><img src="assets/donate/github.svg" height="44" alt="Sponsor on GitHub"></a>
  <a href="https://ko-fi.com/jesdga"><img src="assets/donate/kofi.svg" height="44" alt="Support on Ko-fi"></a>
  <a href="https://paypal.me/jesdga"><img src="assets/donate/paypal.svg" height="44" alt="Donate on PayPal"></a>
</p>

Installing a release for the first time? Follow the [step-by-step installation guide](docs/install.md).

## Requirements (Upstream Blackwell)

- Linux x86-64 with AVX2, or Windows 10 1903+ x64, with an NVIDIA Blackwell GPU (compute capability 12.0) ([platforms](docs/platforms.md)).
- Or a DGX Spark or another GB10 machine: Linux Arm64 with its integrated Blackwell GPU (12.1) ([Arm64](docs/arm64.md)).
- Or an RTX Spark laptop: Windows on Arm with the N1X's integrated Blackwell GPU (12.1) and CUDA 13.4+ ([Arm64](docs/arm64.md#windows-on-arm)).
- Use an R580 or newer NVIDIA driver on x64 and Linux Arm64. Windows Arm64 needs R616 or newer. See [driver and library requirements](docs/platforms.md#release-archives).
- Native installs need CUDA 13 cuBLAS at runtime. Source builds need the CUDA 13 toolkit, CMake 3.30+ for presets or 3.24+ for [manual configuration](docs/building.md), and GCC 13+ on Linux or MSVC 19.44+ on Windows. The presets use Ninja on Linux and Visual Studio 2022+ with the C++ workload on Windows.
- Check [memory sizing](docs/metrics.md) and [GPU placement](docs/configuration/gpus.md) before downloading a pack. With `-DPEER_ADA=ON` or `-DPEER_AMPERE=ON`, [supported older cards](docs/configuration/gpus.md#an-older-peer-card) can handle experts for selected models. The main GPU must be Blackwell.
- The prebuilt Linux archives need glibc 2.38 and a libstdc++ with `GLIBCXX_3.4.32` (GCC 13's), so they do not run on Ubuntu 22.04 (glibc 2.35). Build from source or use the container image there ([platforms](docs/platforms.md#release-archives)).
- For the v0.9.0 Windows archives, install the
  [Visual C++ v14 Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist)
  matching the archive (x64 or Arm64). Without it, even `basalt.exe doctor` can exit silently with `0xC0000135`.
  Current source builds link the MSVC runtime statically by default.

## Quick start

Choose a [release](#prebuilt-release), [Docker](#docker) or a [source build](#build-from-source), then [load Qwen4](#load-qwen4).
This README follows `main`. For example, Hy4.1-flash support arrived after [v0.11.0](https://github.com/jesdga95/basalt/releases/tag/v0.11.0).
Check the README at your release tag for the features in that archive.

### Prebuilt release

Download the [latest archive](https://github.com/jesdga95/basalt/releases/latest) for your OS and CPU (Linux or Windows, x64 or Arm64).
Extract it and install [uv](https://docs.astral.sh/uv/getting-started/installation/). Substitute your extracted folder name below.
Run `uv sync` in the folder containing `pyproject.toml`, `uv.lock` and `serve/`.

```sh
cd basalt-vX.Y.Z-linux-x64
uv sync                                 # .venv with the packages uv.lock pins, and a Python 3.12-3.14 if the machine has none
```

Continue with [the native installation check](#check-a-native-installation).

### Docker

Install Docker and the NVIDIA container runtime on the host. From a clean checkout, build the image before adding local
configuration or secrets. It includes the Python environment, cuBLAS and FFmpeg runtime libraries.

```sh
git clone https://github.com/jesdga95/basalt
cd basalt
docker build -t basalt .
mkdir -p appdata/basalt models
```

To build just the Qwen4 and Flash-Next adapter, add `--build-arg BASALT_MODELS=qwen4exp` before the final dot.
See [architecture IDs](docs/building.md#building-only-some-models) for other choices. Skip ahead to [load Qwen4](#load-qwen4).

### Build from source

The release preset creates `.venv` and fetches uv if needed.

```sh
git clone https://github.com/jesdga95/basalt
cd basalt
cmake --workflow --preset release       # default models: bin/basalt, bin/basalt-bench, bin/basalt-vision, and .venv
```

See [building](docs/building.md#building-only-some-models) to select architectures or opt into the deprecated Qwen3.6-35B-A3B with `-DBASALT_MODELS=qwen35moe`.

### Check a native installation

Run `bin/basalt doctor` (PowerShell `.\bin\basalt.exe doctor`) after installing a release or building from source.
It checks the driver, GPU, cuBLAS and Python packages and warns if FFmpeg is missing. See the
[installation guide](docs/install.md) and [cuBLAS setup](docs/platforms.md#release-archives) for missing libraries.

### Load Qwen4

This example uses one Blackwell card. From the Basalt folder on the host, use [uv](https://docs.astral.sh/uv/getting-started/installation/) to download the [Qwen4 NVFP4 pack](docs/models/qwen4-35b-a3b.md):

```sh
uv tool run --from huggingface-hub hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --local-dir models
```

`uv tool run` runs the Hugging Face CLI in a separate Python environment. If CMake fetched `uv` during a source build,
replace `uv` in the command with the executable path printed after `made by` in the configure output. Quote the path if it
contains spaces. In PowerShell, use `& "<path-to-uv.exe>" tool run ...`.

For a native install, save this as `basalt_config.json` in the Basalt folder. Relative paths start at the config file's directory.
For Docker, save it as `appdata/basalt/basalt_config.json` and change `model` to `/models/Qwen4-35B-A3B-NVFP4.basalt`.

```json
{
  "version": 2,
  "models": [{ "model": "models/Qwen4-35B-A3B-NVFP4.basalt", "alias": "qwen4", "gpu": 0, "kv": "int8", "max-context": 8192 }],
  "server": { "port": 8080 }
}
```

### Start the server

For **native installs**, [check the configuration](docs/configuration/config-check.md) before starting. In PowerShell use `.\bin\basalt.exe` in both commands.

```sh
bin/basalt config check basalt_config.json
bin/basalt serve --config basalt_config.json
```

For **Docker**, make sure UID 1000 can write to `appdata/basalt` (mounted at `/data`) and read the pack under `models/`.
Run these commands from the checkout. See [container permissions](docs/platforms.md#container-image) and [hardened deployment](docs/platforms.md#hardened-deployment).

```sh
docker run --rm -v "$PWD/appdata/basalt:/data" -v "$PWD/models:/models:ro" \
  --entrypoint basalt basalt config check /data/basalt_config.json

docker run --rm --runtime=nvidia \
  -e NVIDIA_VISIBLE_DEVICES=all \
  -v "$PWD/appdata/basalt:/data" \
  -v "$PWD/models:/models:ro" \
  -p 127.0.0.1:8080:8080 \
  basalt
```

### Try a chat

The server can answer requests at <http://127.0.0.1:8080/health> while weights are loading. Wait for `"loaded": true`,
then open the [web console](docs/console.md) at <http://127.0.0.1:8080> or use a second terminal.

Send the first message with the OpenAI-compatible API:

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"Reply with the word ready."}],"max_tokens":32,"reasoning_effort":"none"}'
```

In PowerShell:

```powershell
$body = '{"model":"qwen4","messages":[{"role":"user","content":"Reply with the word ready."}],"max_tokens":32,"reasoning_effort":"none"}'
(Invoke-RestMethod -Uri 'http://127.0.0.1:8080/v1/chat/completions' -Method Post -ContentType 'application/json' -Body $body).choices[0].message.content
```

See [configuration](docs/configuration/index.md) and [example configurations](docs/configuration/examples.md) for other context sizes and multi-GPU setups.
The server's own API reference is at `/openapi.json`, rendered as Swagger UI at `/docs` and ReDoc at `/redoc` ([api](docs/api.md)).

## Models

| Model | Context | Drafter | Images | Pack | Precision |
|---|---|---|---|---|---|
| [Qwen3.8-Flash-Next](docs/models/qwen38-flash-next.md) | 262K, longer with YaRN | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) | [precision](docs/precision/qwen38-flash-next.md) |
| [DeepSeek-V4.1-Flash](docs/models/deepseek41.md) | 1M | DSpark | yes | [1214](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1214-Basalt), [1017](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1017-Basalt) ([STQ](docs/models/deepseek41.md#community-stq-packs)) | [precision](docs/precision/deepseek41.md) |
| [Qwen3.8-27B](docs/models/qwen38-27b.md) | 262K | DFlash 2 | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt) | [precision](docs/precision/qwen38-27b.md) |
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) | 1M | DFlash 2, MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) ([STQ](docs/models/qwen4-35b-a3b.md#community-stq-packs)) | [precision](docs/precision/qwen4-35b-a3b.md) |
| [Qwen3.6-35B-A3B (deprecated, opt-in)](docs/models/qwen36-35b-a3b.md) | 262K | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.6-35B-A3B-Basalt) | [precision](docs/precision/qwen36-35b-a3b.md) |
| [Hy4.1-flash](docs/models/hy41-flash.md) | 1M | DFly2.1 | yes | [NVFP4](https://huggingface.co/jesdga/Hy4.1-flash-Basalt), [standard Q6_K/Q5_K conversion](docs/models/hy41-flash.md#convert-from-bf16), or [community STQ](docs/models/hy41-flash.md#community-stq-packs) | [precision](docs/precision/hy41-flash.md) |
| [Hy4-flash](docs/models/hy4-flash.md) | 1M | DFly2 | yes | [Hugging Face](https://huggingface.co/jesdga/Hy4-flash-Basalt) ([hybrids](docs/models/hy4-flash.md#community-hybrid-packs), [STQ](docs/models/hy4-flash.md#community-stq-packs)) | [precision](docs/precision/hy4-flash.md) |
| [Inkling 2 Mini](docs/models/inkling2.md) | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt) | [precision](docs/precision/inkling2.md) |
| [ERNIE-5.5-Flash](docs/models/ernie55.md) | 1M | DSpark | no | [Hugging Face](https://huggingface.co/florian862-art/ERNIE-5.5-Flash-Preview-Basalt) ([STQ](docs/models/ernie55.md#community-stq-packs)) | [precision](docs/precision/ernie55.md) |
| [Gemma 4](docs/models/gemma4.md) | 262K | assistant drafter | 26B A4B and 31B | [Hugging Face](https://huggingface.co/jesdga/Gemma-4-Basalt) | [precision](docs/precision/gemma4.md) |
| [Mistral 5 Nano](docs/models/mistral5.md) | 1M | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt) | [precision](docs/precision/mistral5.md) |
| [Muse Glimmer 1.5](docs/models/museglimmer.md) | 1M | DFlash 2 | yes | [Hugging Face](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt) ([STQ](docs/models/museglimmer.md#stq-packs)) | [precision](docs/precision/museglimmer.md) |
| [GLM-5.3-Flash](docs/models/glm-5-3-flash.md) | the pack's own | next-n, off by default | no | [convert from Unsloth's GGUFs](docs/models/glm-5-3-flash.md#pack) | [precision](docs/models/glm-5-3-flash.md#against-the-bf16-reference) |

Every model reads documents (PDF, text), and its drafter is on by default unless the table says otherwise.

STQ-Trellis packs reduce memory use by storing weights at lower bit rates. Compare [pack sizes and quality against BF16](docs/precision/index.md),
including [DeepSeek 1214 and 1017](docs/precision/deepseek41.md#1214-stq-packs) and [ERNIE 5.5](docs/precision/ernie55.md).
Check the [model guide](docs/models/index.md) for supported GPU layouts and context limits.

## Video

Qwen4-35B-A3B, Qwen3.8-Flash-Next, Qwen3.8-27B, Muse Glimmer 1.5 and the opt-in Qwen3.6-35B-A3B support video.
Enable `--vision` (`--vision dynamic` for Muse Glimmer) and install the FFmpeg runtime libraries for native installs.
See [video requests and limits](docs/running.md#video).

## Documentation

- **About:** [what Basalt is and who makes it](docs/about.md).
- **Setup:** [web console](docs/console.md), [GPU configuration](docs/configuration/gpus.md), [configuration validation](docs/configuration/config-check.md).
- **Run:** [running](docs/running.md), [metrics for sizing](docs/metrics.md), [configuration](docs/configuration/index.md), [models and the router](docs/configuration/models.md),
  [sampling](docs/configuration/sampling.md), [image sources](docs/configuration/image-sources.md),
  [documents](docs/configuration/documents.md),
  [diagnostics](docs/configuration/diagnostics.md), [platforms](docs/platforms.md).
- **Models:** [models](docs/models/index.md), [Flash-Next](docs/models/qwen38-flash-next.md), [DeepSeek](docs/models/deepseek41.md),
  [Qwen3.8-27B](docs/models/qwen38-27b.md), [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md), [Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md), [Hy4.1-flash](docs/models/hy41-flash.md), [Hy4-flash](docs/models/hy4-flash.md), [Inkling 2 Mini](docs/models/inkling2.md),
  [ERNIE-5.5-Flash](docs/models/ernie55.md), [Gemma 4](docs/models/gemma4.md), [Mistral 5 Nano](docs/models/mistral5.md), [Muse Glimmer 1.5](docs/models/museglimmer.md),
  [GLM-5.3-Flash](docs/models/glm-5-3-flash.md), [the `.basalt` file](docs/model-file.md), [file format changes](docs/basalt-file-changelog.md).
- **Quality:** [precision](docs/precision/index.md), [method](docs/precision/quality-suite.md).
- **Build and develop:** [building](docs/building.md), [adding a model](docs/architecture/adding-a-model.md), [community runs](docs/community.md),
  [changelog](docs/changelog/index.md), [contributing](CONTRIBUTING.md).
- **Coding agents:** In a Basalt checkout, ask your agent to read [AGENTS.md](AGENTS.md) and follow [CONTRIBUTING.md](CONTRIBUTING.md) before changing or benchmarking Basalt.

## Credits

- **Code:** [Strata](https://github.com/Niko1221/Strata) (MIT), where Basalt started; [Infernix](https://github.com/Wallawalla47/Infernix)
  (Ian Ranson and contributors, Apache-2.0), whose kernels are adapted; [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp)
  (MIT); and [NInfer](https://github.com/Neroued/ninfer) (Neroued and contributors, Apache-2.0), whose FP8, int8 and expert
  kernels are adapted. Licences: [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
- **Models:** [Qwen](https://huggingface.co/Qwen), [DeepSeek](https://huggingface.co/deepseek-ai), [Tencent](https://huggingface.co/tencent) (Hy4.1-flash and Hy4-flash), Thinking Machines Lab (Inkling 2 Mini), [Baidu](https://huggingface.co/baidu) (ERNIE-5.5-Flash), [Google](https://huggingface.co/google) (Gemma 4), [Mistral AI](https://huggingface.co/mistralai) (Mistral 5 Nano) and [Meta](https://huggingface.co/meta-models) (Muse Glimmer 1.5), under the licences on their cards;
  [Unsloth](https://huggingface.co/unsloth)'s GGUFs; [NVIDIA](https://huggingface.co/nvidia)'s NVFP4 checkpoints;
  [QUASAR-QAT](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4)'s NVFP4 27B (Apache-2.0); [z-lab](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)'s DFlash 2 drafter.
- **Salty:** the animated Salty in the chat is [Cobble](https://github.com/DumiFlex/pixel-mascots), drawn by [DumiFlex](https://github.com/DumiFlex) (MIT).

Thank you to everyone who has [contributed](https://github.com/jesdga95/basalt/graphs/contributors) or
left a [tip](https://github.com/sponsors/jesdga95).

## License

MIT, see [LICENSE](LICENSE).
