# Install Basalt from a release

This walkthrough uses one Blackwell GPU and an x64 computer. For an Arm64 computer use the [Arm64 guide](arm64.md).
Use a terminal on Linux or PowerShell on Windows. Run one command at a time and stop at the first error.

## 1. Check your computer

Run `nvidia-smi`. If it cannot see your card, install or update the NVIDIA driver first. Check the GPU, driver,
CUDA 13 runtime libraries and operating system against the [platform requirements](platforms.md).
The CUDA version in the driver report alone does not tell you whether cuBLAS is installed.

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), reopen the terminal and run `uv --version`.
The release contains a compiled engine. You can skip the compiler and CMake steps.

## 2. Extract the engine

Open [Releases](https://github.com/jesdga95/basalt/releases/latest) and expand **Assets**. Choose the archive
whose name contains `windows-x64` or `linux-x64` for your system. Skip the source code downloads.
Use **Extract All** on Windows or your archive manager on Linux. Open a terminal in the extracted folder
where you see `bin`, `serve`, `pyproject.toml` and `uv.lock` together (v0.8.0 onward).

Run `uv sync` there. This creates a private Python environment in `.venv`. Leave it in place.
Check the installation before downloading a model.

| System | Command |
| --- | --- |
| Windows | `.\bin\basalt.exe doctor` |
| Linux | `./bin/basalt doctor` |

Resolve any failed check first. If Windows reports a missing cuBLAS DLL, check that the CUDA 13 library folder
is on PATH and reopen PowerShell after changing it.

## 3. Load one model

Check free disk space against the [pack size](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt/tree/main).
In the same folder, run the download command below. It creates the `models` folder.

```sh
uv tool run --from huggingface-hub hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --local-dir models
```

Create a plain text file named `basalt_config.json` next to `pyproject.toml`. On Windows, show file extensions
and check that the name does not end in `.txt`. Paste the following into the file and save it.

```json
{
  "version": 2,
  "models": [{"model": "models/Qwen4-35B-A3B-NVFP4.basalt", "alias": "qwen4", "gpu": 0, "kv": "int8", "max-context": 8192}],
  "server": {"port": 8080}
}
```

Run the [configuration check](configuration/config-check.md) first. Fix any reported settings before starting the server.

| System | Check the file | Start the server |
| --- | --- | --- |
| Windows | `.\bin\basalt.exe config check basalt_config.json` | `.\bin\basalt.exe serve --config basalt_config.json` |
| Linux | `./bin/basalt config check basalt_config.json` | `./bin/basalt serve --config basalt_config.json` |

## 4. Check that it works

Leave the terminal open. Visit <http://127.0.0.1:8080/health> in a browser. The server can answer before the
weights are ready. Refresh until `loaded` is true. If the server exits, look for the first error in the terminal.
For a missing pack, check the filename inside `models` against the path in the JSON file.

Open the [web console](console.md) at <http://127.0.0.1:8080> and send a message.

Set your OpenAI-compatible client's base URL to `http://127.0.0.1:8080/v1` and model to `qwen4`.
Or send the [sample request](../README.md#try-a-chat) from a second terminal. Stop the server with Ctrl+C
in the first terminal. Next time, reopen the same folder and run only the start command in step 3.
