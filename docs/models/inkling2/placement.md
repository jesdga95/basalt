# Inkling 2 Mini placement and long prompts

Back to [Inkling 2 Mini](../inkling2.md).

## Two cards

`gpu` names two cards and `gpu-mode` what they do ([GPUs](../../configuration/gpus.md)): `"gpu": "0,1", "gpu-mode": "peer"` or
`"split"`. The model runs both on two cards and refuses `tensor` and a third card. With `gpu` unset and two cards visible the start warns once that GPU 1 is unused.
At default settings one card is the fastest setup up to 1M tokens of context: the experts that do not fit are computed on the CPU
and the elastic copies bring them back while the caches leave room, so most runs need neither mode. Use a mode when a card is too
small or held back (a desktop, another process).

- **Peer:** the main card runs every layer, and the hottest experts that spilled from it live in the second card's VRAM (no RAM
  copy). In decode the peer computes those experts' rows beside the CPU pool and the card merges them; in a prompt a layer the arena
  does not cover sends its peer-held rows to the peer and its partial sums come back. The elastic copies also bring a peer's experts
  to the main card while it has room, and a layer all of whose experts are copied runs on the main card alone. A peer that would
  hold nothing (the main card holds every expert) is refused with `use gpu 0`. A layer is held in the peer prefill arena when the
  second card's host link is the slower of the two and the price's win clears the margin, and the price then decides, per chunk, how
  many of the layer's second-card experts the second card computes; a layer whose share does not clear it is not held in the peer
  prefill arena and crosses to the second card as before, and the load logs how many layers declined
  ([GPUs](../../configuration/gpus.md)).
  - Speed (RTX 5090 at 400 W, RTX 5060 Ti at 180 W, `--max-context 262144 --kv fp8`, ABBA x1, one card with the CPU experts against
    the peer, with `--expert-cache` forcing the spill):

    | | 1,572 spilled (`--expert-cache 1500`) | 672 spilled (`--expert-cache 2400`) |
    | --- | --- | --- |
    | Prompt read, 16K | 6,234 against 7,445 tok/s | 9,855 against 10,393 |
    | Prompt read, 64K | 5,670 against 6,560 | 8,514 against 8,488 |
    | Conversation | 116.5 against 290.5 | 244 against 345.5 |
    | Struct | 112.5 against 404 | 246.5 against 597.5 |
    | Prose | 128.5 against 254.5 | 242 against 297.5 |

    At 1M tokens, where the elastic copies bring all 1,938 spilled experts back, one card reads 8,992 tok/s and decodes 365, 650 and
    313 (conversation, struct, prose) and the peer 8,895 and 357, 645 and 311: the peer buys nothing there.
  - Quality: with the experts on the peer the BF16 KLD is level with the CPU's (`--expert-cache 1500`: 0.00440 and 97.25% top-1
    against 0.00444 and 97.15% on one card, 100 chunks of wikitext KLD). A peer's prompt differs from a resident card's at summation-order rounding
    (about 0.01 KLD on `--diag-gpu-check`, the same as reordering any expert sum); its decode rows are exact, and with every spilled
    expert copied back it is bitwise one card.
- **Split:** the second card runs the layers from the cut on, with their experts, caches and rings; the first runs the rest, the
  embedding gather, the head and the drafter. Every expert stays on a card: the cut divides each layer's experts, dense rows and
  caches at the asked context by the shares (free VRAM by default), and a part that does not fit its card is refused with its
  numbers. Nothing is priced against the main card alone.
  - **Crossings:** the rows a card reads that the other wrote go through page-locked RAM (no peer access needed): 2 crossings a
    window at a loop edge, 6 with the cut inside the loop. A window, both cards' launches and its crossings, is one graph; prompt
    chunks cross the same way.
  - **Speed:** about 25% slower than one card where one card holds or copies back its experts (768K tokens: prompt 6,985 against
    9,083 tok/s, conversation 276 against 356); it does not fit at 1M. The split's value is a card too small to hold the model.
  - **Exact:** the crossings change no bit: the same tokens and logit rows as one card (a diagnostic with both halves on one card,
    drafting on or off). A second card of another model can round differently, so greedy tokens may part: layers 12 to 23 on an
    RTX 5060 Ti score 0.00304 KLD and 97.70 % top-1 over 100 chunks, level with one card ([precision](../../precision/inkling2.md)).
  A conversation on disk belongs to the cut that saved it (one card is a cut too): under another one its rings would lie in another
  order, so it is not used there and the prompt is read again.
- `--diag-gpu-cut L` (diagnostic) forces the cut at layer L.
- **Pictures and sleep:** a picture borrows its room from the first card's experts; a sleep moves both cards' state.

Decode and a 16K prompt (`basalt-bench`, seeded, the RTX 5090 held to 16 GB by another process, 400 W + 180 W):

| | RTX 5060 Ti alone, ~1,100 experts in RAM | RTX 5090 at 16 GB + RTX 5060 Ti, split | split at 12 (`--diag-gpu-cut 12`) |
| --- | --- | --- | --- |
| Conversation | 59.8 tok/s | 246 | 176 |
| Struct | 109 | 430 | 323 |
| Prose | 49.1 | 209 | 142 |
| Prompt read, 16K | 2,770 tok/s | 9,140 | 6,180 |

From the two cuts, two RTX 5060 Ti (each layer on a 5060 Ti, 2 crossings) would decode conversation at about 120 tok/s,
struct 245 and prose 95, and read a 16K prompt at about 4,100 tok/s: an estimate, not a run. An RTX 5090 next to an
RTX 5060 Ti runs the 5090 alone (355, 642 and 306 tok/s); a split forced at 12 there decodes at the middle column's speed.

## Long prompts

Prompts of more than 16 tokens read in chunks of up to 4,096 rows on the tensor cores: the NVFP4 experts on the FP4 block-scaled
tensor cores (each activation row as two FP4 terms, [precision](../../precision/inkling2.md#where-each-stage-rounds)), the other
products through MMQ. With experts in RAM the cut is 64 tokens: a shorter read, such as a turn's new tokens, runs as decode
windows, because a chunk's fixed cost there is more than eight windows. The drafter sees every chunk. With experts in RAM a
chunk stages each spilled layer's experts on the card, each from its card copy while the spill still holds one and from RAM
where the caches' growth sent it back; a chunk of at most 1,024 rows (a tool result, a short turn) stages only the experts its
rows route to; a longer chunk copies a layer's experts on a second stream once the spilled visit before it has read the
staging, under the kernels in between. A single session's read of more than 4,096 tokens with experts in RAM runs chunks of up to 8,192 rows,
half the stagings, when the card's copies can make room for the wider buffers (about 1 GiB, and the drafter's 288 MiB tap):
the lowest-ranked copies go back to RAM for the read and the same copies return after it, so shorter reads and decode keep
the placement they had. At `--max-context 1048576 --kv fp8` on an RTX 5090, needles at 131K and 400K are found; decode runs
at 264 tok/s on a short chat, 173 at 131K and 108 at 400K (plain decoding), and a 400K prompt reads at about 4,110 tok/s.
Needles at 10, 50 and 90 % of 31,943 and 127,958-token prompts are found through the server
(`--max-context 262144`). On an RTX 5090 at 400 W with every expert on the card, prompts of 2K, 16K, 32K and 128K tokens read at
about 14,100, 13,300, 12,200 and 8,900 tok/s.
