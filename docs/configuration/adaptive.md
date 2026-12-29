# Adaptive expert tier

The adaptive tier on Qwen3.8-Flash-Next and Qwen4-35B-A3B counts how often the conversation routes to each expert.
In rounds beside decode it moves frequently used experts into VRAM. The defaults are the fastest the project measured.

## How a round works

Routing counts rank experts outside the card's own cache. A round swaps the most-routed ones in for the least-routed resident ones. A server round
takes three windows: copy out, copy in on a side stream, then use. Counts decay after each round. On the main card every layer ranks
together; on a peer card the main card takes its share first. Moving experts changes rounding, so a token's output depends on where the experts were when it ran. Rounds count windows and the window sizes follow the
drafts' outcomes, never the clock, so greedy replay depends on both the [starting expert placement](diagnostics.md#timing-and-profiles)
and the session history (the same requests in the same order). A
different history, or a different `adapt-every`, places the experts differently and can change it. Requests running at the same time in several
slots still depend on when each arrives.

On a single-slot Qwen4-35B-A3B server, a long prompt can borrow expert cache slots for its buffers. When the copies back to
VRAM overlap decode and adaptive routing counts are available, each window gives priority to the experts it just used
among the copies still waiting to start.
An expert can run on the CPU until its batch of copies lands. This makes the first windows' hit rate and rounding depend
on copy timing. `--reproducible` and `--adapt-swaps 0` make the prompt return the slots before decode.

[Frozen tier and reproducible mode](placement.md) compares the two flags that make runs repeatable, their limits and their cost.

## Settings

| Setting | Default | Trade-off |
| --- | --- | --- |
| `adapt-every` | 1 on a server, 4 with `gpu-mode split` | Fewer, later rounds cost less link, but a topic change or a fresh engine waits N windows. |
| `adapt-swaps` | 96 | Bigger rounds catch up faster and move more bytes (about 2.6 MiB per NVFP4 expert each way). The RAM copy keeps four times N free places for the evicted experts; when the RAM has no room beside the experts, the copy gives back the coldest ones to keep them and warns when it cannot. |
| `peer-adapt-swaps` | `adapt-swaps` | Same, on the peer's link. `0` freezes the peer tier. |
| `adapt-decay` | 0.85 (0.7 with `gpu-mode split`) | Lower follows topic changes sooner. Higher keeps a long-run placement. |
| `expert-profile-save` | off | Saves the placement; a continuing workload starts on it, a different one starts wrong. |

## Two cards in peer mode

Even when all experts fit across both cards, the main card can promote a busy expert that the peer holds.
The `hit=` rate in the `done` line excludes lookups served by the peer. It can stay at 100% while work shifts
from one card to the other.

On two cards of similar speed, compare the token rate beside `tg=` at the default cadence and with `adapt-every`
set to `0` to stop adaptive rounds. Start each run with the same expert profile and replay the same requests in order.
The `basalt batch` line shows the work per layer as `CPU experts`, `VRAM hits`, `over PCIe` and `on the peer GPU`.

## Cadence

A long cadence is what hurts: the first round of a fresh engine and every topic change wait for it. Small rounds can win where the card is small, since each round moves fewer experts over the link.
