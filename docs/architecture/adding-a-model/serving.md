# Serve conversations correctly

[Adding a model](../adding-a-model.md) · Next [Validation](validation.md)

Keep the common [serving loop](../serving.md). Put model-specific chat behavior in `serve/models/`
and engine work in C++. A router entry selects a service. It does not establish how a prompt is encoded.

## Follow a request from template to tokens

1. Check architecture aliases and the pack's protocol metadata. Inspect
   [dialect_for](../../../serve/models/__init__.py) and register a new dialect there when needed.
   Test dispatch with explicit metadata and older packs whose protocol must be inferred.
2. Compare adapter token names, pre-tokenizer behavior, tool form and exact prompt IDs with upstream.
   Check whitespace, Unicode, adjacent special tokens, segment boundaries, empty turns and the final
   generation header. A valid vocabulary range alone cannot catch incorrect segmentation.
3. Render user, assistant, tool and reasoning turns. Verify stop texts and token IDs. Parse the same
   response whole and split across streaming boundaries, including partial tags, a required tool,
   named tools, truncation and a tool call opened inside thinking. Check both supported API surfaces.
4. Map client tiers in `effort_level` and set `minimal_effort` and `none_effort` when applicable.
   The rendered behavior determines advertised efforts and the default in `/v1/models`.
   Add each distinct template to `dialect_services()` in the
   [reasoning tests](../../../serve/tests/test_reasoning_effort.py). Store an external template fixture
   under `serve/tests/fixtures`. Check the default, aliases and unsupported tiers.

The [shared Qwen forms](../../../include/basalt/program/qwen_forms.hpp) and
[Qwen dialect](../../../serve/models/qwen.py) do not identify every Qwen protocol. Qwen4 uses
[its own dialect](../../../serve/models/qwen4.py). Check the
[encoder](../../../serve/tests/test_qwen4_encoder.py) and [streaming tests](../../../serve/tests/test_qwen4_dialect.py).
Conversely, Hy4 and Hy4.1 share a dialect but expose different effort levels through their
[templates](../../../serve/tests/test_hy4flash_dialect.py).

## Conversation state

A slot keeps its session across conversations. For every buffer record its owner, first read and
first write, valid positions and what survives a failed or rejected window.

| Event | Decision and test |
| --- | --- |
| Fresh conversation | Reset forward-only history read before overwrite at `pos == 0` on both prompt and decode entry |
| Checkpoint | Save the required device regions in a fixed order and include the host metadata needed to interpret them |
| Park and resume | Restore cells and token history, then compare the continuation with a fresh read |
| Draft rejection | Commit only accepted state and test the following window |
| Chunk transition | Compare around ring wraps, attention boundaries and partial final chunks |
| Slot reuse | Alternate unrelated A, B, A requests in one slot and compare each with an isolated session |
| Concurrency | Interleave slots at different positions and verify that scratch and persistent state cannot leak |

For example, reset recurrent and convolution history that a new read would consume. A row overwritten
before every read needs no clearing. Check both entry points even when checkpointing is unsupported.
When a restore is declined the server can reread from the beginning. See `GlmCaches::reset` in
`glm5next` and the [restoration path](../serving.md#restored-conversation-buffers).

Expose running device regions and a host head in `running_state`. The shared checkpoint transfer
uses page-locked blocks. Take the restored head in `running_restored`. Use `save_cells` and
`restore_cells` for RAM and disk tiers. Exercise eviction, edited prefixes and recovery after a
failed restore. Prime the cache with an ordinary request before scoring a resumed prompt. See
[Qwen4's checkpoint experiment](../../precision/qwen4-35b-a3b.md#checkpoints-inside-a-message---prompt-cache-every).

## Images and video

For each supported modality verify projector conversion, encoder reuse, resize filter, canvas and patch
ordering against the source. Compare preprocessing and embedding rows on a known image. Check placeholder
counts, position tracks, video frame grouping and text following the last image. Include an odd aspect
ratio, a prompt split through an image where supported and an oversized input.

Account for encoder placement, scratch and cache growth. Compare CPU and GPU outputs where offered.
Check that a text-only pack runs text and refuses missing modalities clearly. See
[Hy4 vision tests](../../../src/models/hy4flash/vision_test.cpp).
