# Xing4.1-Flash (`xing41`)

Xing4.1-Flash is a 45-layer sparse MLA-DSA mixture-of-experts model (`256` routed experts per MoE layer plus shared expert) with an optional MTP drafter section.

## Pack

No single-file pack is published yet. Convert directly from the release safetensors checkpoint with `tools/convert/checkpoint_xing41.py` (and attach the optional MTP section via `tools/convert/xing41_mtp_attach.py`).

## Runtime notes

- **KV formats (`--kv`):** `fp8` (default) or `fp16`.
- **Host KV residency (`--kv-resident`):** supports `0`, `host`, or `auto`.
- **Multi-GPU:** supports `--gpu-mode peer` (up to 6 cards) and `--gpu-mode split` (2 cards).
- **Drafting:** MTP drafter in the pack (`--spec` default `6` when present, `0` without an `mtp` section).
- **Chat and tools:** `<think>` / `</think>` reasoning and `<tool_call>NAME<param_key>K</param_key><param_value>V</param_value></tool_call>` tool syntax.
