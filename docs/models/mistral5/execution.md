# Mistral 5 Nano execution

See the [model guide](../mistral5.md) for pack selection, flags and memory budgets.

## Prompt and decode

- **Prompt processing** normally switches from decode windows to chunks above 320 rows. A fully resident
  tensor pair (TP2) switches above 32 rows. With peer expert storage, the threshold rises to 1,024 rows
  when the GPUs start with at least 75% of all experts and the peers hold at least a quarter of a layer's
  experts. Later expert moves leave this decision unchanged. `--reproducible` and `--diag-tier-frozen`
  keep the peer threshold at 320 rows. The same thresholds apply to a separate final tail.
  Short reads can share batch windows with other requests. A short solo read may keep a ready set
  of decode copies instead.
- **Prompt passes** let adjacent chunks of up to 16,384 rows share a sweep over the experts. Each chunk
  keeps its own residual streams and positions. If one chunk cannot fit, the engine halves the width and
  retries the extra streams at that width. When room permits, a final piece above the window threshold
  and up to 4,096 rows can join the last pass in a separate, smaller buffer.
  With several slots, chunks end on the 16,384-position grid. When no slot is decoding,
  the server can hand over several chunks in one pass, even after a cached prefix or an image.
  Grouping a tail into a prompt pass can change [where rounding occurs](../../precision/mistral5.md#where-each-stage-rounds).
- **Routed reads** let a short prompt or a single remaining chunk use the CPU pool alongside a discrete
  GPU. Each layer sends back its choices. The busiest experts move to the card and the pool computes the
  remaining pairs in RAM. The engine compares measured transfer and compute times with the cost of
  staging a full pass. The estimate times back-to-back copies separately and counts slots borrowed
  from the card in the last pass. A fast link can favor a full pass even for short prompts.
  This needs a single GPU, all off-card experts in RAM, and enough space for the routed buffers
  (about 160 MiB of host memory). The startup log explains when the driver cannot pin enough memory.
  Integrated devices, fixed diagnostic placements and reproducible runs keep the ordinary pass.
  [The precision notes](../../precision/mistral5.md#where-each-stage-rounds) explain how routing affects rounding.
- **Long text reads** can use the empty tail of an already backed, private GPU KV allocation
  for more prompt streams. With a 1M context and at least 524,288 new rows, eligible passes
  of two to four 4,096-row chunks can share staged experts across two passes. A guard chunk
  separates the live cells from the borrowed space. The last pass keeps its usual shape.
  At depths above 524,288, eligible attention panels sample keys to set a cutoff, score all
  visible keys and keep candidates as they go. A row with too few candidates or an overflow
  falls back to full selection.
- **Prompt reuse** saves intermediate checkpoints for repeated text, appends and edits. With enough
  slots and scratch space, a staged read can save a midpoint in the last pass of a long document.
  An early edit may require a full read.
  A single text session with GPU-resident KV can share immutable storage between branches in the RAM cache. After an edit,
  only intact rows before the affected draft key can be reused. The cache counts the whole allocation
  once and still checks available RAM for a full capture. Restores finish on the session stream before
  the next write.
- **Verification** can use 32 positions for a single text session at `--spec 4` on one card, with peer
  experts or in tensor mode. Without thread-block clusters the drafter makes the same greedy pick
  in separate steps. A long suffix match or a repeating record supplies up to 31 proposals after the
  anchor. Repeated fields can also supply tokens from nearby records with the same structure. The neural
  draft limit stays at three. A confident chain can match a previous passage and extend to 8 or 16 positions.
  A partial acceptance replays only the kept prefix from the recorded inputs. The remaining proposals
  are discarded. Batched sessions retain the ordinary per-session width.
- **Memory pressure** limits long history windows to 16 positions while the RAM guard is active. If a cached
  32-position window takes over 1.5 times its rolling average after off-card misses, the next four windows
  also use that limit. Then the engine retries full width. The policy uses request-local observations.
  It cannot prevent the first stall or distinguish paging from other delays.

## Expert placement and transfers

- **Startup** can prepare the resident MXFP4 layout one layer at a time while later weights load. This
  requires one slot, MTP, an SM 120 device, compatible CPU workers and independent RAM and GPU homes.
  The draft layer keeps its original layout. An unsupported exponent restores the original target layout.
- **Decode** runs the resident experts on the card while the worker pool handles the remaining rows.
  When all experts reside on the main card, decode skips the host hand-off until a placement change
  moves experts off the card. Such windows count one hit per selection per row, including rejected
  rows. With a host hand-off the counters count each distinct expert once per layer and window.
  With one slot, one GPU and automatic placement, spare VRAM can hold extra copies of draft experts and
  frequently missed routed experts. The main table changes only after the transfers complete. A prompt or
  growing KV cache can reclaim the copies. The extra copies stay off for fixed budgets, file-backed
  refills, integrated devices and `--reproducible`.
  With multiple slots, automatic placement on a discrete GPU can also keep completed copies
  of the draft layer and up to four early routed layers. Prompt staging and KV growth can reclaim them.
  A long prompt can reuse a finished staging bank to refill the drafter while the last layer runs.
  If the split buffers do not fit, the ordinary staging path stays available.
- **File-backed experts** can load into RAM on demand during a decode window on a single discrete GPU.
  For each layer, the CPU pool starts on resident experts while the engine reads the missing ones in
  parallel. When choosing which expert to replace, the engine can weigh both how often and how
  recently each expert was requested. A failed read ends the request with an error.
  On Linux these reads bypass the OS file cache unless `--resident-budget-gib` leaves enough free RAM
  to cache all the experts still on disk. If the entire file fits in RAM at startup, the engine can
  use the file cache directly.
- **Prompt staging** normally copies off-card experts two layers ahead. With peer GPUs, the first router
  queues only layer zero. Each layer launches its expert products before queuing the next transfer.
  A single text chunk above 10,240 rows on one slot uses the same schedule when the remaining experts
  are in RAM and the pass has no draft refill. A long read that starts with a packed SDSA router can
  load its kernel before the dense blocks so the first transfer can overlap their work.
  Eligible shorter chunks can reuse complete layers from decode and transfer only
  the missing experts they need. Eight warps group routes by expert in stable pair order. Two small
  offset tables track ready and late experts. With enough independent transfers, a pool with AVX-512, VNNI and
  VBMI can compute small groups using the device's quantized inputs.
  The host takes up to eight rows per active worker, capped at 128 rows per layer. Unsupported groups and
  interrupted batches run on the GPU. Peer and file transfers stage all off-card experts in each layer.
  Direct peer transfers use dedicated `cudaMalloc` staging outside the borrowed tier.
  The engine can shrink the chunk size or fall back to decode windows when staging space runs out.
  When the GPU holds permanent expert weights, the engine tries to keep room for prompt staging.
  As the KV cache grows, it releases temporary expert copies first. If needed it can then use the
  staging allowance while keeping `--vram-reserve-mib` free.
  For text-only loads with one GPU and one running slot, if even two layers of staging cannot fit after loading the weights,
  the planner skips the prompt reserve and can keep expert homes for decode. Prompts then use decode windows.
  The context budget and VRAM floor still apply. With `--vision dynamic`, the planner keeps the staging reserve
  because the image encoder can borrow VRAM from expert copies but cannot borrow it from fixed homes.
