# Frozen tier and reproducible mode

`--diag-tier-frozen` and `--reproducible` are diagnostic flags for comparing runs. They are not serving settings, and a run
with either is not a run at the placement a user gets. They act on different things, and neither is a guarantee of
identical output: each states an intent that holds for the paths named below.

| | `--diag-tier-frozen` | `--reproducible` |
| --- | --- | --- |
| Binary | CLI and serve | serve |
| What it does | Stops the expert tier's promotions and bus fetches of missed experts. | Replaces decisions that follow measured times with fixed costs and fixed rounds. |
| Placement | Not moved by those two paths. | Still learned, at fixed points. |
| Models | DeepSeek V4.1, ERNIE-5.5, Gemma 4, GLM-5.3-Flash, Hy4-flash, Mistral 5 | Draft policy and batch rounds: every model. The rest: Flash-Next and Qwen4-35B-A3B. |

## `--diag-tier-frozen`

In the shared expert tier, `fetch` and `promote` return at once (`src/core/expert_tier_lookup.cpp`). An expert that misses the
VRAM tier is then neither copied over the bus for a lookup nor promoted into a slot afterwards.

What the flag does not cover:

- The start still fills the tier, sized from the free VRAM. Two starts can hold different sets. `--diag-tier-vram` and
  `--diag-tier-ram` fix the size.
- Experts still reach the CPU pool through host memory, and an SSD-backed tier still reads its misses. A prompt chunk still
  stages experts on the card for its own use ([GLM-5.3-Flash](../models/glm-5-3-flash.md)).
- Other paths that move slots, such as a lend for a prompt, are gated only where a model's code checks the flag. Hy4-flash and
  Mistral 5 check it when a growing KV cache would take tier slots: they refuse the growth instead. Mistral 5 also keeps
  start room for every slot's state, so its tier holds fewer experts than a learning one on the same card.
- Flash-Next and Qwen4-35B-A3B have their own tier and never read the flag, `--diag-tier-vram` or `--diag-tier-ram`.
  `--adapt-swaps 0` and `--peer-adapt-swaps 0` stop their adaptive swaps ([adaptive](adaptive.md)).
- A peer's scratch slots come from promotions, so a frozen peer computes only the experts it holds. A frozen
  comparison understates a peer ([GLM-5.3-Flash](../models/glm-5-3-flash.md#two-cards)).

Output: the card and the CPU pool round differently, so a frozen run's text differs from an unfrozen run's. Existing
identity checks pin the tier this way and add the other pins their page names
([DeepSeek](../precision/deepseek41.md), [Hy4-flash](../precision/hy4-flash.md)). That is how those checks are run, not a
promise for every model, window width or request mix.

## `--reproducible`

The tier keeps learning, but each step runs at a fixed round and waits for its copies, and the cost models use their priors
instead of measured times. The intent, from the [flag reference](diagnostics.md#timing-and-profiles): greedy requests
replayed one at a time from the same start repeat their text and expert placement. It is not a bitwise guarantee.

- Placement depends on history. The same prompt later in a session can give different text because earlier requests moved
  experts. Replay from a fresh start, or add `--adapt-swaps 0` and `--peer-adapt-swaps 0`.
- Concurrent requests repeat only when they are admitted at the same windows.
- With `--expert-cache auto` the slot count can differ between starts. Pass an explicit count.
- It changes which path computes an expert, not the arithmetic of either path.
- Per path: the draft policy and batch rounds use fixed rules on every model. Only Flash-Next and Qwen4-35B-A3B also
  use fixed prompt-split and expert-split plans and elastic-KV budgets, and have the pipeline and prompt-read changes below.

## Performance tradeoff

Both flags cost speed the default path has. Neither run is a headline result.

- **Frozen:** a lookup that misses the card cannot be fixed by a copy, so it runs on the CPU pool (or a peer), and placement
  does not follow a change of topic.
- **Reproducible:** decisions that measurement would improve use priors, adaptive steps wait for their copies instead of
  overlapping decode, and some overlap paths are not used: on Flash-Next and Qwen4-35B-A3B the second chain of windows on
  two cards ([GPUs](gpus.md)), the single-slot prompt read's loan return, and the inline copies of host-planned windows.

Benchmark numbers are taken without either flag, at the placement users get ([CONTRIBUTING](../../CONTRIBUTING.md)). Use the
flags to repeat a run, check greedy identity ([quality suite](../precision/quality-suite.md)) or bisect a change.
