# Adapters

An adapter changes how a model answers without a second copy of it: a LoRA adapter, or a control vector. The model's weights are
read once and stay as they are. Each adapter is a small set of numbers beside them, and it gets a model name of its own.
Qwen3.8-Flash-Next, Qwen4-35B-A3B, Muse Glimmer 1.5, Mistral 5 Nano, DeepSeek 4.1, Hy4-flash / Hy4.1-flash and GLM-5.3-Flash take adapters.

```json
{
  "version": 2,
  "models": [
    { "alias": "Qwen4", "model": "qwen4.basalt", "max-running": 4 },
    { "alias": "Qwen4-plain", "base": "Qwen4", "adapter": "antislop/adapter_model.safetensors" },
    { "alias": "Qwen4-agent", "base": "Qwen4", "adapter": [{ "file": "agent.gguf", "scale": 0.8 }, "languages.gguf"],
      "temperature": 0.3 },
    { "alias": "Qwen4-steered", "base": "Qwen4", "adapter": { "file": "vector.gguf", "mode": "project", "layers": [12, 29] } }
  ]
}
```

A request picks one by its `model`: `Qwen4` is the model itself, `Qwen4-plain` the same engine with that adapter. Going from one
name to another swaps nothing, and requests for all of them run at the same time.

## Automatic selection for chat

A model entry can route chat requests to one of its named adapters. Without `adapter-routes`, selection stays manual.

```json
{
  "version": 2,
  "models": [
    {
      "alias": "local", "model": "model.basalt",
      "adapter-routes": [
        {"adapter": "planner", "marker": "PLAN", "match": ["make a plan", "спланируй"]},
        {"adapter": "coder", "marker": "CODE", "match": ["write code", "refactor*", "C++"]}
      ]
    },
    {"alias": "planner", "base": "local", "adapter": "planner.gguf"},
    {"alias": "coder", "base": "local", "adapter": "coder.gguf"}
  ]
}
```

For `/v1/messages`, `/v1/chat/completions` and `/v1/responses`, the first rule matching any of its terms wins.
Matching uses the last nonempty user text in the submitted history. It ignores case, collapses whitespace
and matches whole words or phrases. A final `*` allows a word ending. Quoted text and code in user messages
can also match. System messages, assistant replies, tool results and Claude Code system-reminder tags are skipped.
A new user instruction is evaluated independently, including a short follow-up. Unmatched requests use the base entry.

The response keeps the base name and the request uses the base sampling and thinking defaults.
The adapter supplies its own weights, just as when selected explicitly. The engine's usual adapter cache
isolation applies, so changing the selection can require reading the prompt again.
An explicit adapter alias keeps its own settings and bypasses selection by default.
Set `"auto-route": true` on an adapter entry to use the routes of its parent while keeping the requested
alias and its sampling and thinking defaults. For example, add this entry to the models above.

```json
{"alias": "assistant", "base": "local", "adapter": "assistant.gguf", "auto-route": true}
```

With `model=assistant`, a planning match uses the planner weights, a coding match uses the coder weights,
and an unmatched task uses assistant.gguf. Only one entry supplies weights for a request.
With markers configured, `[BASE]` selects the parent weights, including any always-on adapter on the parent.
The public model name stays `assistant` in all cases. Disabling automatic selection keeps assistant.gguf.

For a control run on the base, send the HTTP header `X-Basalt-Auto-Adapter: off`.
A chat using a named adapter returns its URL-encoded name in `X-Basalt-Adapter`.
Automatic matches also print the selected name in the server terminal.

### Explicit routing markers

A rule can declare a unique uppercase `marker` (letters, digits and underscores, starting with a letter,
up to 32 characters). With the example above, a user message starting with `[PLAN] Write code for a parser`
selects the planner even though the text matches the coder. When markers are configured, `[BASE]`
selects the base entry and skips keyword matching. Follow a marker with whitespace.

Basalt strips recognized leading markers from user turns before rendering and counting the prompt.
The last user task in the submitted history selects the adapter, including when a tool result follows it.
Later system messages are ignored for routing even when the chat template renders them as user turns.
Adapter aliases without `auto-route` and requests with automatic selection disabled bypass marker processing.
Markers are routing hints only. They grant no tools or permissions and do not start extra requests.

## An adapter entry

- `alias`: the name requests ask for. Required.
- `base`: the alias of the model entry it runs on. That entry has a `model`; it cannot be an adapter entry itself.
- `adapter`: what it runs with. Required.
- Its own sampling defaults and thinking settings: `temperature`, `top-p`, `top-k`, `min-p`, the penalties, `seed`,
  `reasoning-effort`, `reasoning-budget-tokens`, `reasoning-wrap-up`, `thinking-loop-tokens`, `thinking-max-codeblocks`, `answer-room`,
  `max-output-tokens` and `fit-max-tokens`. It takes the top-level `engine`'s values for these, not the base entry's.

Every other setting (`kv`, `gpu`, `max-running`, `vision`, ...) belongs to the engine. Set it in the base entry; in an adapter
entry it stops the start.

An `adapter` in an entry with a `model` is always on for that name. Adapter entries on it run with their own files only, not with
the base's as well.

## The `adapter` setting

A file name, an object, or a list of these. A list is added up into one adapter.

| Key | Meaning |
|---|---|
| `file` | The adapter, relative to the config file. For PEFT, give the folder or its `adapter_model.safetensors` file with `adapter_config.json` beside it. GGUF adapters and control vectors take the file path. |
| `scale` | How strongly it applies. `1` by default; not `0` |
| `layers` | `[first, last]`: only these layers. All by default |
| `mode` | For a control vector, and required unless its file names one: `add` adds it to the residual stream, `project` removes its direction from it. A LoRA takes none |
| `decode-only` | For a control vector only (`false` by default). When `true`, prompts run neutrally on the base model so KV, RAM, and disk caches are shared with the base model, and the vector steers only decode; the neutral prompt state is restored when the reply ends. A vector that has to act on the prompt, such as a refusal direction, loses most of its effect this way. Refused on weight or embedding LoRAs |

Two strengths of one adapter are two entries.

Without a config file, `--adapter FILE[,scale=S][,layers=A-B][,mode=add|project][,decode-only=1|0]` on the `basalt serve` command line is always on.

### Using a LoRA with another quantization

For Muse Glimmer 1.5, a LoRA trained on a GGUF base can run on an STQ pack of the same checkpoint on one card.
Keep the adapter separate when you export it. Pass the PEFT folder or a standalone GGUF LoRA to `--adapter`.
A full GGUF with the changes merged into its weights has no separate factors for Basalt to apply.

Check that the [target modules](#what-a-file-may-change) and tensor dimensions match the pack. A successful load
doesn't tell you how well the LoRA transfers. Compare answers on held-out prompts with and without the adapter.

## What a file may change

| Model | An adapter may change |
|---|---|
| Qwen3.8-Flash-Next, Qwen4-35B-A3B | The attention and DeltaNet projections, the shared expert, the routed experts' down projection, the output head, the token embedding |
| Muse Glimmer 1.5 | The attention projections with their gate, the MLP, the token embedding |
| Mistral 5 Nano | The attention and DeltaProduct projections, the dense MLP, the shared expert, the routed experts' two latent projections |
| DeepSeek 4.1 | The attention's latent, query and output projections, the shared expert, the routed experts' down projection, the Engram projection |
| Hy4-flash, Hy4.1-flash | The attention projections with their gate, the dense MLP, the shared expert, the routed experts' two latent projections, the Engram projection |
| GLM-5.3-Flash | The KDA and MLA attention projections (except per-head `k_b`/`v_b` and the DSA indexer), the dense MLP, the shared expert, the output head, the token embedding |

A control vector changes the residual stream, on every one of them. On DeepSeek 4.1, a `direction.<layer>` tensor may be either
one hidden width (`5120`, applied to each Hyper-Connection stream independently) or four concatenated streams (`20480`, projected or
added across all four streams jointly). One with several directions a layer takes `mode` `project`,
and they must stand at right angles to each other. The start checks this within one file. Two files in one `adapter` list are not
checked against each other. Their projections are added up, so directions that overlap are subtracted too much; the same direction
twice at scale 1 is reversed, not removed.

An edit published as `abliteration-edit.npz` or a `.safetensors` file of directions and strengths changes what a projection writes, not
its weights. For Mistral 5 Nano, DeepSeek 4.1, Hy4-flash / Hy4.1-flash and GLM-5.3-Flash, `python3 tools/edit_to_gguf.py EDIT PACK.basalt OUT.gguf` makes an adapter of it.

A file that changes anything else stops the start with a line that names it: the router, the routed experts' gate and up
projections, the hyper-connection matrices, normalization layers, the vision encoder. So do DoRA, a trained bias, whole modules
saved beside the factors, a rank above 256, pickled files (`.bin`, `.pt`) and an adapter made for another model. A control vector
says which model it is for in `controlvector.model_hint`; without that key only its width is checked. Nothing is skipped silently.

`basalt config check FILE` finds a wrong entry without starting anything: an unknown `base`, a `base` that is an adapter entry, an
engine setting in an adapter entry, a wrong value under `adapter`. The adapter files themselves are read at the start.

## The model list

`/v1/models` lists every name. An adapter entry's row has `parent`, the name of its base:

```json
{ "id": "Qwen4-plain", "object": "model", "parent": "Qwen4", ... }
```

With an adapter entry configured, a request must name its model: a missing or unknown name is a 404, never an answer from the
wrong one. An adapter shares its base model's engine: sleep, wake, load and unload naming either act on the base model and every
adapter on it, so the Console shows an `adapter` label on adapter rows in place of their power and sleep icons.
`/metrics?model=NAME` keeps the adapter's name but reports the base model's shared capacity and activity across
all replicas, not just requests for that adapter.

## Limits

- **Adapters are chosen at the start.** To add or change one, restart the server.
- **They take VRAM for as long as the server runs:** from about 1 MB for a small one to several hundred MB for a high rank over every
  layer. Single-step BF16 and F16 LoRA factors stay 16-bit in VRAM (widened as kernels read them), while FP32 files, Q8_0 files,
  mixed-type pairs and steps summed at the same projection stay FP32. The expert cache gets that much less, and the first requests with an adapter take a little more of it. On a card that does not
  hold every expert, that can change a word of the plain model's answers too, as any other cache size does. With `gpu-mode` `split`, each
  card holds a copy, except that the factors for routed experts are only on the card that has their layers.
- **A request with an adapter is slower than one without.** The adapter adds work to each layer it changes, more with a higher rank. A
  small one usually costs 5 to 15 percent. Rank 64 on every projection can halve both the reading and the writing speed. With `gpu-mode` `peer`, a
  single request with an adapter also does not use the fastest path the plain model has when it runs alone, if any loaded adapter
  changes routed experts or a DeltaNet layer's projections. A control vector changes neither.
- **Plain and adapted requests take turns.** They run at the same time, but not in one batch, so a mix of both is slower than the same
  number of either. Requests with different adapters do share a batch.
- **With `gpu-mode` `peer`, an adapter that changes routed experts slows down every adapter on that model**, also those that leave the
  experts alone. Plain requests run as before. If you do not need it, leave that adapter out. It works with one peer card, not with two or
  more, and not with a peer card of an older GPU generation.
- **Long prompts with such an adapter** are read by one card alone, without the peer's or the CPU's help.
- **Not with** `gpu-mode` `tensor`, `kv` `k8v4` or `kv` `fp16` together with `kv-resident`.
- **Speculative decoding stays on.** Drafts come from the plain model, so an adapter that changes the text a lot has fewer of them
  accepted. The output is the adapted model's either way.
- **Muse Glimmer 1.5** takes adapters on one card with an NVFP4 or STQ pack. The gate, up and down projections
  within a single MLP cannot mix STQ and NVFP4. An 8-bit pack or a split across cards cannot use adapters.
- **Mistral 5 Nano** takes them on one card and with `gpu-mode` `peer`, not with `tensor`.
- **Mistral 5 Nano** and **Hy4-flash / Hy4.1-flash** do not take factors for routed experts yet: a file that has them stops the start.
- **GLM-5.3-Flash** takes adapters on one card and with `gpu-mode` `peer`. It does not take factors for routed experts, per-head `k_b`/`v_b`, the DSA indexer or the next-n drafter block: a file that has them stops the start.
- **Conversations are kept per adapter.** A chat that goes on under another name is read again from its start, except for `decode-only` control vectors, which share the base model's prompt caches and restore the neutral prompt state after each reply.
