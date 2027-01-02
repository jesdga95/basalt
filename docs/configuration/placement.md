# Frozen tier and reproducible mode

`--diag-tier-frozen` and `--reproducible` are diagnostic flags for comparing runs. They are not serving settings, and a run
with either is not a run at the placement a user gets. They act on different things, and neither is a guarantee of
identical output: each states an intent that holds for the paths named below.

| | `--diag-tier-frozen` | `--reproducible` |
| --- | --- | --- |
| Binary | CLI and serve | serve |
| What it does | Stops the expert tier's promotions and bus fetches of missed experts. | Replaces decisions that follow measured times with fixed costs and fixed rounds. |
| Placement | Not moved by those two paths. | Still learned; on Flash-Next and Qwen4-35B-A3B, at fixed rounds. |
| Models | DeepSeek V4.1, ERNIE-5.5, Gemma 4, GLM-5.3-Flash, Hy4-flash, Mistral 5 | Each part is scoped below. |

## `--diag-tier-frozen`

In the shared expert tier, `fetch` and `promote` return at once (`src/core/expert_tier_lookup.cpp`). An expert that misses the
VRAM tier is then neither copied over the bus for a lookup nor promoted into a slot afterwards.

What the flag does not cover:

- The start still fills the tier, sized from the free VRAM. Two starts can hold different sets. `--diag-tier-vram` and
  `--diag-tier-ram` fix the size.
- Experts still reach the CPU pool through host memory, and a file-backed RAM tier still reads its misses from the file.
- Paths that give slots up or take them are gated only where a model's code checks the flag. Hy4-flash and Mistral 5 check
  it when a growing KV cache would take tier slots, and refuse the growth instead. With several slots, Mistral 5 also keeps
  start room for every slot's state, so its tier holds fewer experts than a learning one on the same card, and it plans no
  lendable KV past the default context on one card.
- GLM-5.3-Flash: a prompt chunk stages the experts it needs on the card whatever the tier holds, and a peer's scratch slots
  come from promotions, so a frozen peer computes only the experts it holds and understates a peer
  ([GLM-5.3-Flash](../models/glm-5-3-flash.md#two-cards)).
- Flash-Next and Qwen4-35B-A3B have their own tier and reject this flag, `--diag-tier-vram` and `--diag-tier-ram`.
  `--expert-cache` sets a total slot count, not a per-layer limit.
  `--adapt-swaps 0` and `--peer-adapt-swaps 0` stop their adaptive swaps ([adaptive](adaptive.md)).

Output: the card and the CPU pool round differently, so a frozen run's text differs from an unfrozen run's. Existing
identity checks pin the tier this way and add the other pins their page names
([DeepSeek](../precision/deepseek41.md), [Hy4-flash](../precision/hy4-flash.md)). That is how those checks are run, not a
promise for every model, window width or request mix.

## `--reproducible`

The intent, from the [flag reference](diagnostics.md#timing-and-profiles): decisions that follow measured times use fixed
costs and fixed rounds, so greedy requests replayed one at a time from the same start repeat their text and expert
placement. It is not a bitwise or generated-text guarantee, and it does not freeze placement.

What it changes depends on the model:

- Draft policy (`src/program/serve/session_engine.cpp`): windows are priced by the prior shape alone, for every model whose
  session reports timed windows. Flash-Next and Qwen4-35B-A3B do not; their own serve loop sets fixed costs for the expert
  dispatch.
- Batch rounds (`src/program/serve/batch_round.cpp`): the fixed rules replace measured rounds, for the models that measure
  rounds: DeepSeek V4.1 and Mistral 5.
- Mistral 5: a prompt's chunks copy in every expert the card lacks. Otherwise a short read lets the CPU pool compute some of them,
  chosen by measured times, and the pool rounds differently. `--diag-tier-frozen` does the same.
- Flash-Next and Qwen4-35B-A3B only: adaptive swaps take their next phase at each round, the expert split plans with the link
  rate the driver reports instead of a probe, the prompt split's stage cut is not retuned, and the elastic KV plans from the
  free VRAM at startup.
- Mistral 5 skips temporary decode copies because each layer becomes available when its transfers finish.
- DeepSeek V4.1 reads a slot's lone prompt in parts of 8,192 tokens; without the flag the parts behind the first are as long as the
  cards' free memory allows, and other chunks round differently.
- Other models: no further effect.

Limits:

- Placement depends on history. The same prompt later in a session can give different text because earlier requests moved
  experts. Replay from a fresh start, or add `--adapt-swaps 0` and `--peer-adapt-swaps 0`.
- Concurrent requests repeat only when they are admitted at the same windows.
- With `--expert-cache auto` the slot count can differ between starts. Pass an explicit count.
- It changes which path computes an expert, not the arithmetic of either path.

## Performance tradeoff

Both flags cost speed the default path has. Neither run is a headline result.

- **Frozen:** a lookup that misses the card cannot be fixed by a copy, so it runs on the CPU pool (or a peer), and placement
  does not follow a change of topic.
- **Reproducible:** decisions that measurement would improve use priors. On Flash-Next and Qwen4-35B-A3B, adaptive steps
  wait for their copies instead of overlapping decode, and some overlap paths are not used: the second chain of windows on
  two cards ([GPUs](gpus.md)), the single-slot prompt read's loan return, and the batch windows' link-rate measurement.

Benchmark numbers are taken without either flag, at the placement users get ([CONTRIBUTING](../../CONTRIBUTING.md)). Use the
flags to repeat a run, check greedy identity ([quality suite](../precision/quality-suite.md)) or bisect a change.
