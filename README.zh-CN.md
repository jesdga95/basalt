<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/basalt-lockup-dark.png"><img src="assets/basalt-lockup-light.png" alt="Basalt" width="480"></picture></p>

<p align="center"><a href="README.md">English</a> | <b>简体中文</b></p>

Basalt 是一个面向大语言模型的本地推理引擎，支持 **Qwen3.8-Flash-Next**、**DeepSeek-V4.1-Flash**、**Qwen3.8-27B**、**Qwen4-35B-A3B**、**Qwen3.6-35B-A3B**、**Hy4-flash**、**Inkling 2 Mini**、**ERNIE-5.5-Flash**、**Gemma 4**、**GLM-5.3-Flash**、**Mistral 5 Nano** 和 **Muse Glimmer 1.5**。它可运行在 Linux 和 Windows x64 上的 NVIDIA Blackwell GPU（sm_120）上，也可运行在 DGX Spark 和 RTX Spark 集成的 Blackwell 上（Arm64，sm_121）；放不进显存的部分（混合专家模型中的专家）会放在系统内存中，并且可以选择使用更多 GPU。服务器支持 OpenAI 和 Anthropic API。网站：[basaltllm.com](https://basaltllm.com)。

<p align="center"><img src="docs/img/frontend.webp" alt="The Basalt web UI while a reply streams" width="720"></p>

**寻求帮助：** 有空闲的 Blackwell 算力用于测试吗？请参阅[参与贡献](CONTRIBUTING.md#other-ways-to-help)。

问题、求助或只是随便聊聊：加入 [Discord](https://discord.gg/HMakYWw9G6)。

<p align="center">
  <a href="https://github.com/sponsors/jesdga95"><img src="assets/donate/github.svg" height="44" alt="Sponsor on GitHub"></a>
  <a href="https://ko-fi.com/jesdga"><img src="assets/donate/kofi.svg" height="44" alt="Support on Ko-fi"></a>
  <a href="https://paypal.me/jesdga"><img src="assets/donate/paypal.svg" height="44" alt="Donate on PayPal"></a>
</p>

首次安装发布版本？请按照[分步安装指南](docs/install.md)操作。

## 环境要求

- Linux x86-64（支持 AVX2），或 Windows 10 1903+ x64，配备 NVIDIA Blackwell GPU（计算能力 12.0）（[平台](docs/platforms.md)）。
- 或者 DGX Spark 或其他 GB10 机器：Linux Arm64，配备其集成的 Blackwell GPU（12.1）（[Arm64](docs/arm64.md)）。
- 或者 RTX Spark 笔记本：Windows on Arm，配备 N1X 集成的 Blackwell GPU（12.1）和 CUDA 13.4+（[Arm64](docs/arm64.md#windows-on-arm)）。
- R580 分支或更新的 NVIDIA 驱动，以及 CUDA 13 工具包（或其 cuBLAS 包）：Basalt 在运行时加载 cuBLAS。
- 构建需要：Linux 上的 CMake 3.30+、Ninja 和 GCC 13+；或 Windows 上的 Visual Studio 2022+ 及其 C++ 工作负载。
- 足够容纳放不进显存的专家的系统内存。
- 预编译的 Linux 压缩包需要 glibc 2.38 和带 `GLIBCXX_3.4.32`（GCC 13 的）的 libstdc++，因此无法在 Ubuntu 22.04（glibc 2.35）上运行。请在该平台上从源码构建或使用容器镜像（[平台](docs/platforms.md#release-archives)）。
- 对于 v0.9.0 的 Windows 压缩包，请安装与压缩包架构（x64 或 Arm64）匹配的
  [Visual C++ v14 可再发行组件](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist)。
  否则，连 `basalt.exe doctor` 也可能以 `0xC0000135` 静默退出。
  当前的源码构建默认静态链接 MSVC 运行时。

## 快速开始

从 [release](https://github.com/jesdga95/basalt/releases) 解压预编译压缩包（Linux 和 Windows，x64 和 Arm64），并在其文件夹中使用
[uv](https://docs.astral.sh/uv/getting-started/installation/) 创建服务器的 Python 环境：

以下命令请使用 **v0.8.0 或更新**的预编译压缩包。将 `X.Y.Z` 和平台替换为你解压的文件夹名。
在包含 `pyproject.toml`、`uv.lock` 和 `serve/` 的文件夹中运行 `uv sync`。
如果 uv 找不到 `pyproject.toml`，请检查你是否位于 `bin/` 中，或位于解压文件夹的上一级目录。

v0.7.3 压缩包附带的是 `requirements.txt`。对于该版本，请遵循 [v0.7.3 说明](https://github.com/jesdga95/basalt/blob/v0.7.3/README.md#quick-start)，
或者把较新的压缩包解压到一个全新的文件夹。从 main 复制单个文件会混用不同版本。

```sh
cd basalt-vX.Y.Z-linux-x64
uv sync                                 # .venv with the packages uv.lock pins, and a Python 3.12-3.14 if the machine has none
```

或者从源码构建，这同样会创建 `.venv`（并在未安装 uv 时获取 uv）：

```sh
git clone https://github.com/jesdga95/basalt
cd basalt
cmake --workflow --preset release       # every model: bin/basalt, bin/basalt-bench, bin/basalt-vision, and .venv
```

可选：只构建部分模型：

```sh
cmake --preset release -DBASALT_MODELS=qwen4exp
cmake --build --preset release
```

该预设会在 Linux 上使用 Ninja、在 Windows 上使用 Visual Studio 构建，因此无需打开 Developer 命令提示符。只构建部分模型、运行测试或使用自己的生成器：[构建](docs/building.md)。

然后检查机器。`basalt doctor` 会用一行列出每个缺失的部分（驱动、GPU、cuBLAS、Python 包）及其修复方法，并在缺少用于视频的 FFmpeg 时发出警告；`basalt serve` 在启动前会运行相同的检查。Windows 压缩包在运行时需要 CUDA 13 的 cuBLAS DLL：从 NVIDIA 的 redist 目录下载 CUDA 13 的 `libcublas` zip
（`https://developer.download.nvidia.com/compute/cuda/redist/libcublas/windows-x86_64/`，Arm64 上为 `windows-arm64/`），
并将 `bin\x64\cublas64_13.dll` 和 `bin\x64\cublasLt64_13.dll`（Arm64 上为 `bin\arm64\`）复制到 `basalt.exe` 旁边（或将该文件夹加入 `PATH`），
或者安装 CUDA 13 工具包；`doctor` 会指出它无法加载的 cuBLAS DLL：

```sh
bin/basalt doctor
```

在 Windows 上，请在 PowerShell 中运行 `.\bin\basalt.exe doctor`。

本示例使用一张 Blackwell 显卡。在 Basalt 文件夹中，下载 [Qwen4 NVFP4 包](docs/models/qwen4-35b-a3b.md)：

```sh
uv tool run --from huggingface-hub hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --local-dir models
```

`uv tool run` 会在单独的 Python 环境中运行 Hugging Face CLI。如果 CMake 在源码构建期间获取了 `uv`，
请将命令中的 `uv` 替换为配置输出中 `made by` 之后打印的可执行文件路径。如果路径包含空格，请给路径加引号。
在 PowerShell 中，使用 `& "<path-to-uv.exe>" tool run ...`。

将设置写入 `basalt_config.json`：

```json
{
  "version": 2,
  "models": [{ "model": "models/Qwen4-35B-A3B-NVFP4.basalt", "alias": "qwen4", "gpu": 0, "kv": "int8", "max-context": 8192 }],
  "server": { "port": 8080 }
}
```

```sh
bin/basalt serve --config basalt_config.json
```

在 Windows 上，使用 `.\bin\basalt.exe serve --config basalt_config.json` 启动。权重就绪时，控制台会记录 `loaded`。客户端可以检查 `http://127.0.0.1:8080/health` 中的 `loaded` 字段。

使用兼容 OpenAI 的 API 发送第一条消息：

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"Reply with the word ready."}],"max_tokens":32,"reasoning_effort":"none"}'
```

在 PowerShell 中：

```powershell
$body = '{"model":"qwen4","messages":[{"role":"user","content":"Reply with the word ready."}],"max_tokens":32,"reasoning_effort":"none"}'
(Invoke-RestMethod -Uri 'http://127.0.0.1:8080/v1/chat/completions' -Method Post -ContentType 'application/json' -Body $body).choices[0].message.content
```

有关其他上下文大小和多 GPU 配置，请参阅[配置](docs/configuration/index.md)和[示例配置](docs/configuration/examples.md)。
服务器自身的 API 参考位于 `/openapi.json`，并在 `/docs` 渲染为 Swagger UI、在 `/redoc` 渲染为 ReDoc（[api](docs/api.md)）。

## 模型

| 模型 | 上下文 | 草稿模型 | 图像 | 权重包 | 精度 |
|---|---|---|---|---|---|
| [Qwen3.8-Flash-Next](docs/models/qwen38-flash-next.md) | 262K，使用 YaRN 可更长 | MTP | 是 | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) | [精度](docs/precision/qwen38-flash-next.md) |
| [DeepSeek-V4.1-Flash](docs/models/deepseek41.md) | 1M | DSpark | 是 | [Hugging Face](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1017-Basalt)（[STQ](docs/models/deepseek41.md#community-stq-packs)） | [精度](docs/precision/deepseek41.md) |
| [Qwen3.8-27B](docs/models/qwen38-27b.md) | 262K | DFlash 2 | 是 | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt) | [精度](docs/precision/qwen38-27b.md) |
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) | 1M | DFlash 2、MTP | 是 | [Hugging Face](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt)（[STQ](docs/models/qwen4-35b-a3b.md#community-stq-packs)） | [精度](docs/precision/qwen4-35b-a3b.md) |
| [Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md) | 262K | MTP | 是 | [Hugging Face](https://huggingface.co/jesdga/Qwen3.6-35B-A3B-Basalt) | [精度](docs/precision/qwen36-35b-a3b.md) |
| [Hy4-flash](docs/models/hy4-flash.md) | 1M | DFly2 | 是 | [Hugging Face](https://huggingface.co/jesdga/Hy4-flash-Basalt)（[混合包](docs/models/hy4-flash.md#community-hybrid-packs)） | [精度](docs/precision/hy4-flash.md) |
| [Inkling 2 Mini](docs/models/inkling2.md) | 1M | DSpark | 是 | [Hugging Face](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt) | [精度](docs/precision/inkling2.md) |
| [ERNIE-5.5-Flash](docs/models/ernie55.md) | 1M | DSpark | 否 | [Hugging Face](https://huggingface.co/florian862-art/ERNIE-5.5-Flash-Preview-Basalt) | [精度](docs/precision/ernie55.md) |
| [Gemma 4](docs/models/gemma4.md) | 262K | assistant 草稿模型 | 26B A4B 和 31B | [Hugging Face](https://huggingface.co/jesdga/Gemma-4-Basalt) | [精度](docs/precision/gemma4.md) |
| [Mistral 5 Nano](docs/models/mistral5.md) | 1M | MTP | 是 | [Hugging Face](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt) | [精度](docs/precision/mistral5.md) |
| [Muse Glimmer 1.5](docs/models/museglimmer.md) | 1M | DFlash 2 | 是 | [Hugging Face](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt)（[STQ](docs/models/museglimmer.md#stq-packs)） | [精度](docs/precision/museglimmer.md) |
| [GLM-5.3-Flash](docs/models/glm-5-3-flash.md) | 由权重包自身决定 | next-n，默认关闭 | 否 | [从 Unsloth 的 GGUF 转换](docs/models/glm-5-3-flash.md#pack) | [精度](docs/precision/glm-5-3-flash.md#against-the-bf16-reference) |

每个模型都能读取文档（PDF、文本）；除非表中另有说明，草稿模型默认启用。

STQ-Trellis 权重包采用 Hadamard 旋转的 trellis 编码与混合比特率分配（1.50 至 4.00 bpw），以减小显存/内存占用（实测权重、大小和 BF16 KLD 对比见[精度](docs/precision/index.md)）：[DeepSeek-V4.1-Flash](docs/precision/deepseek41.md#1214-stq-packs)（`1214` 1.75 至 3.25 bpw 和 `1017`；单 GPU、双 GPU `--gpu-mode split` 及多 GPU `--gpu-mode peer`）和 [Qwen4-35B-A3B](docs/precision/qwen4-35b-a3b.md#stq-packs)（`v3` 2.00 至 4.00 bpw，适用于 6 至 24 GB 单 GPU）使用逐专家（`v8`）方案，[Muse Glimmer 1.5](docs/precision/museglimmer.md#stq-packs) 使用逐投影稠密（`PAIR1`）方案（MLP 2.00 至 3.50 bpw / 注意力 2.50 至 4.00 bpw，适用于 12 至 24 GB 单 GPU 及多 GPU `--gpu-mode split`），后续还会有更多模型。

所有模型的对比，包括各自的上下文上限、参数标志和模型卡：[模型](docs/models/index.md)。

## 视频

Qwen4-35B-A3B、Qwen3.8-Flash-Next、Qwen3.8-27B 和 Muse Glimmer 1.5 支持读取视频；DeepSeek、Hy4-flash、Inkling 2 Mini、ERNIE-5.5-Flash、Gemma 4、GLM-5.3-Flash 和 Mistral 5 Nano 不支持。视频在聊天消息中的指定方式与图像相同，并且需要
`--vision` 以及机器上安装 FFmpeg。Flash-Next 使用 NVDEC 在 GPU 上解码帧；27B 在 CPU 上解码。
请求中如何指定视频，以及相关限制：[视频](docs/running.md#video)。

## 文档

- **关于：** [Basalt 是什么以及由谁制作](docs/about.md)。
- **运行：** [运行](docs/running.md)、[用于容量规划的指标](docs/metrics.md)、[配置](docs/configuration/index.md)、[模型与路由器](docs/configuration/models.md)、
  [采样](docs/configuration/sampling.md)、[图像来源](docs/configuration/image-sources.md)、
  [文档](docs/configuration/documents.md)、
  [诊断](docs/configuration/diagnostics.md)、[平台](docs/platforms.md)。
- **模型：** [模型](docs/models/index.md)、[Flash-Next](docs/models/qwen38-flash-next.md)、[DeepSeek](docs/models/deepseek41.md)、
  [Qwen3.8-27B](docs/models/qwen38-27b.md)、[Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md)、[Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md)、[Hy4-flash](docs/models/hy4-flash.md)、[Inkling 2 Mini](docs/models/inkling2.md)、
  [ERNIE-5.5-Flash](docs/models/ernie55.md)、[Gemma 4](docs/models/gemma4.md)、[Mistral 5 Nano](docs/models/mistral5.md)、[Muse Glimmer 1.5](docs/models/museglimmer.md)、
  [`.basalt` 文件](docs/model-file.md)、[文件格式变更](docs/basalt-file-changelog.md)。
- **质量：** [精度](docs/precision/index.md)、[方法](docs/precision/quality-suite.md)。
- **构建与开发：** [构建](docs/building.md)、[添加模型](docs/architecture/adding-a-model.md)、[社区运行结果](docs/community.md)、
  [变更日志](docs/changelog/index.md)、[参与贡献](CONTRIBUTING.md)。
- **编程智能体：** 在 Basalt 检出目录中，请让你的智能体在修改或基准测试 Basalt 之前先阅读 [AGENTS.md](AGENTS.md) 并遵循 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 致谢

- **代码：** [Strata](https://github.com/Niko1221/Strata)（MIT），Basalt 的起点；[Infernix](https://github.com/Wallawalla47/Infernix)
  （Ian Ranson 及贡献者，Apache-2.0），其内核经改编而来；[ggml 和 llama.cpp](https://github.com/ggml-org/llama.cpp)
  （MIT）；以及 [NInfer](https://github.com/Neroued/ninfer)（Neroued 及贡献者，Apache-2.0），其 FP8、int8 和专家
  内核经改编而来。许可证：[THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES)。
- **模型：** [Qwen](https://huggingface.co/Qwen)、[DeepSeek](https://huggingface.co/deepseek-ai)、[Tencent](https://huggingface.co/tencent)（Hy4-flash）、Thinking Machines Lab（Inkling 2 Mini）、[Baidu](https://huggingface.co/baidu)（ERNIE-5.5-Flash）、[Google](https://huggingface.co/google)（Gemma 4）、[Mistral AI](https://huggingface.co/mistralai)（Mistral 5 Nano）和 [Meta](https://huggingface.co/meta-models)（Muse Glimmer 1.5），均遵循其模型卡上的许可证；
  [Unsloth](https://huggingface.co/unsloth) 的 GGUF；[NVIDIA](https://huggingface.co/nvidia) 的 NVFP4 检查点；
  [QUASAR-QAT](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4) 的 NVFP4 27B（Apache-2.0）；[z-lab](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2) 的 DFlash 2 草稿模型。

感谢所有为本项目[贡献](https://github.com/jesdga95/basalt/graphs/contributors)或
[赞助](https://github.com/sponsors/jesdga95)的人。

## 许可证

MIT，见 [LICENSE](LICENSE)。
