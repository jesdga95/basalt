# Xing4.1-Flash (`xing41`)

Xing4.1-Flash is a 45-layer sparse MLA-DSA mixture-of-experts model (`256` routed experts per MoE layer plus shared expert) with an optional MTP drafter section.

## Pack

No single-file pack is published yet. Convert directly from the release safetensors checkpoint with `tools/convert/checkpoint_xing41.py` (and attach the optional MTP section via `tools/convert/xing41_mtp_attach.py`).

## Runtime notes

- **KV formats (`--kv`):** `fp8` (default) or `fp16`.
- **Host KV residency (`--kv-resident`):** supports `0`, `host`, or `auto`.
- **KV reservation** uses `--kv-pool on` for elastic growth, a token count to hold a minimum, or `full` to hold all slots. Use `--gpu-plan` with the same options to check placement. The floor counts device pages for MLA, indexer and active MTP caches. Host-backed layers use no device pages.
- **Conversation reuse** saves MLA and indexer rows when a conversation parks. With MTP it also saves the last accepted hidden row so the next turn can continue drafting.
- **Diagnostics** with `--diag-tier-frozen` keep both target and draft experts in their initial placements.
- **Multi-GPU:** supports `--gpu-mode peer` (up to 6 cards) and `--gpu-mode split` (2 cards).
- **Drafting** uses `--spec 6` by default with MTP or suffix lookup. A pack without MTP uses prompt lookup alone unless `--suffix-draft 0` disables it. With neither, `--spec` defaults to `0`.
- **Chat and tools:** `<think>` / `</think>` reasoning and `<tool_call>NAME<param_key>K</param_key><param_value>V</param_value></tool_call>` tool syntax.
