# What is Basalt

Basalt is a local inference engine for large language models. It runs mixture-of-experts and dense models on NVIDIA
Blackwell GPUs (sm_120) on Linux and Windows x64, and on the integrated Blackwell of the DGX Spark and the RTX Spark (Arm64,
sm_121). What does not fit in VRAM, the experts of a mixture-of-experts model, lives in system RAM, and more GPUs can help
as peers or a layer split. The server speaks the OpenAI and Anthropic APIs and comes with a [web console](console.md): live numbers, a
request monitor, a benchmark, a model page that lists and downloads the packs and loads or unloads the ones the server
was configured to run, and a chat with Salty, the assistant that reads the running server and these docs. Downloading a
pack does not load it: add it as a model entry in the startup config and restart the server before its Load control
appears.

Each model is one `.basalt` file; [models](models/index.md) lists the ones Basalt runs and what each supports. To start, see
[running](running.md) and [configuration](configuration/index.md).

## Who founded and builds Basalt

Basalt is a hobby project that Jesus Gulfo ([@jesdga95](https://github.com/jesdga95)) started and works on together with its
[contributors](https://github.com/jesdga95/basalt/graphs/contributors) and the community: people who send pull requests,
report issues, and share benchmark runs from their own cards ([community runs](community.md)).

It started from [Strata](https://github.com/Niko1221/Strata)'s code in October 2026, has since been almost entirely rewritten, and
adapts work from other open projects; the README's Credits and `THIRD_PARTY_LICENSES` name them.

## Where to find Basalt

- Code and releases: [github.com/jesdga95/basalt](https://github.com/jesdga95/basalt)
- Website: [basaltllm.com](https://basaltllm.com)
- Discord: [discord.gg/HMakYWw9G6](https://discord.gg/HMakYWw9G6)
- Contributing: [CONTRIBUTING.md](https://github.com/jesdga95/basalt/blob/main/CONTRIBUTING.md)
- Tips: [GitHub Sponsors](https://github.com/sponsors/jesdga95), [Ko-fi](https://ko-fi.com/jesdga), [PayPal](https://paypal.me/jesdga)

Basalt is free and open source, under the MIT license.
