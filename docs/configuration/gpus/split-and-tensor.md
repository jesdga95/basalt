# Split and tensor modes

Back to [GPUs](../gpus.md).

## Split mode

Each card runs a block of layers, one after another, with the window handed to the next card once. The cut is made at start by the
shares, before any weight is placed; every card holds only the dense weights of its own layers, and its leftover VRAM goes to that
model's experts or caches.

- **Flash-Next:** the experts no card holds are read from one pinned RAM copy that all stages share, and each card's adaptive swaps stay
  within its own layers.
- **Flash-Next and Qwen4-35B-A3B:** with a layer split on two cards and two or more chats decoding, the engine runs two chains of windows. One
  chat's window can run beside the other chain's. A single chat runs as before. The pipeline is on by rule, with no flag. It
  starts only when every expert of both cards fits in VRAM with its reserve. If they do not fit, the start log says
  `pipe batch: off: experts would leave VRAM`, and the split runs as before. A new chat's prompt read drains the pipeline first.
  With `--vision cpu`, text batches can use the pipeline. It pauses while any slot holds pictures.
  With the in-engine image encoder or in reproducible mode the second chain is not built.
  The batch line reports it: `pipelined N (chain A a, chain B b)` counts the windows run
  through the pipeline, and `drains D (K for upkeep)` counts the drains, K of them from upkeep, which runs every 256 jobs.
  Measured on Qwen4-35B-A3B only, on two 16 GB cards: the batch identity check gave identical tokens at 2 and 4 slots. When the KV needs room for an expert slot, the second chain gives its VRAM back, and the pipeline stays off until a restart (the log line `pipe batch: off: chain B gave its VRAM to the KV` reports it).
- **Hy4-flash:** two cards divide the layers (dense weights, KV caches, and one expert tier per card) over one shared CPU expert pool,
  including with several slots. On two equal-sized, equal-speed smaller cards (such as two 16 GB Blackwell cards), splitting raises
  per-layer expert VRAM residency and can beat `peer` on decode; on strongly asymmetric pairs (such as a 32 GB main card with a 16 GB
  second card) or where one card already holds most experts, `peer` (or one card) stays faster because the slower card paces the
  split ([Hy4-flash](../../models/hy4-flash.md#cards)).
- **Qwen3.8-27B:** the output is the main card's alone to the bit ([27B](../../models/qwen38-27b.md#cards)).
- **Inkling 2 Mini:** a split holds every expert of its layers on its card; it is slower than one card at the contexts where
  one card holds or copies back its experts ([Inkling](../../models/inkling2.md#two-cards)).
- A split costs a fixed part of a window per crossing: use it for a model or context that does not fit one card (or for Hy4-flash on
  two symmetric 16 GB cards), and a peer where one card is much larger or faster.

## Tensor mode

Qwen4-35B-A3B with `--gpu 0,1 --gpu-mode tensor` splits every layer between two cards: half the attention heads, half of every
expert's rows on each, summed across the cards after each half layer. Every expert stays in VRAM, so two
16 GB cards hold the whole NVFP4 pack, and a decode window reads half the bytes on each card.

- **Needs:** two sm_120 cards, `basalt serve` or `basalt-bench` (a one-shot `basalt` run is refused), and a pack with
  `dense_i8` and `hc_fp8` rows (the published NVFP4 pack).
- **Two different cards:** both hold the same halves, so the card with less free VRAM bounds what fits, and every step
  waits for the slower card at each sum. The start line names both cards and, for two different ones, the card with less
  memory bandwidth: `gpu-mode tensor: GPU 0 (RTX 5090) and GPU 1 (RTX 5060 Ti) link over host memory, paced by GPU 1
  (RTX 5060 Ti)`. Either card may be listed first; the first card plans the window products' splits for both.
- **Link:** with CUDA peer access both ways (`nvidia-smi topo -p2p r` shows `OK`) each card writes its sums straight into
  the other's memory; without it (most consumer boards) they go through pinned host memory. The start line says which
  (`link over P2P` or `link over host memory`). `--diag-tensor-link host|p2p` picks one. In every mode the start copies test
  data over each pair's direct link first; a pair that returns wrong data is named in a warning and uses host memory.
- **Room:** both cards must hold their half of every expert. With several slots the start estimates both cards before
  it reads the weights, takes the largest count estimated to fit and says which card was short. Reserving the memory can
  lower that count again. One slot is tried as it is: when its experts do not fit, the start is refused. Lower
  `vram-reserve-mib` or `max-context` then. The prompt buffers are sized after the load from the memory left, so a start whose halves all fit can still
  stop there; a shorter `max-context` leaves them more room.
- **Drafting:** DFlash 2 and `--drafter mtp` draft on the first card, whole, from the first card's rows; greedy output is the
  same with drafting on or off. `--drafter dmtp` is refused.
- **Prompts:** each card reads every prompt token through its half of the weights. After each half layer each card packs
  its partial's rows (12-bit codes, a BF16 scale per 32 values), sends them to the other and sums both, in row slices that
  overlap the next work: 25/16 bytes an element each way. The copy engines move them on either link, so the link
  does not hold the cards' SMs.
- **A failed sum:** a sum that waits more than 1 s for the other card fails its window or prompt read (its requests
  get an error), and the link is reset before the next one. The engine ends only when a card does not finish its work
  within 5 s of the failure or reports a CUDA error.
- **Rounding:** each card's half of a product stays FP32 until the sum, which adds card 0's partial first and rounds to
  BF16 once, as one card rounds the whole product. The output is not bitwise one card's: the partials split each
  product's sum in a different order ([precision](../../precision/qwen4-35b-a3b-tensor.md)).

Mistral 5 Nano with `--gpu 0,1 --gpu-mode tensor` splits every layer the same way (half the heads and rows on each card,
the head in 128-row stripes), but each routed expert lives whole on one card or the other, with every expert in pinned RAM
and the CPU computing the ones neither card holds ([Mistral 5](../../models/mistral5.md#two-cards)).

- **Needs:** two sm_120 cards, one slot (`max-running 1`), no `vision`, no `kv-pool`; with the drafter, the subset draft
  vocabulary.
- **Link:** as above: P2P with peer access both ways, else pinned host memory; `--diag-tensor-link host|p2p` picks one.
- **Room:** each card holds its half of the dense weights, its KV cells and window buffers; the experts fill what is left
  above `vram-reserve-mib` on each card. `--gpu-plan` prints each card's part ([precision](../../precision/mistral5.md#tensor-mode)).
