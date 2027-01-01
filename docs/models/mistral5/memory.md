# Mistral 5 Nano memory and VRAM lending

Back to [Mistral 5 Nano](../mistral5.md).

## Memory

The projections, the head and the caches sit on the main card. The embedding stays in RAM. With ample RAM, the card
can cache copies of experts held in RAM (about 270 of 512 a layer on a 32 GB card). With less RAM, the shared expert
tier can give some experts a permanent home on the card.

If the startup log shows expert homes on the main card and long prompts fall back to decode windows, a smaller
`--expert-cache` can leave room for prompt staging. This can move more experts to the file tier and slow decode.

- **Decode:** the card computes its resident experts from a table of their weights. When all experts are on the main
  card, windows skip the host hand-off and the copy of routing choices to the CPU. If the tier gives up slots,
  subsequent windows resume the hand-off as needed. Fully resident windows count one hit per selected
  expert per verification row, including rejected rows. The host path counts each distinct expert once
  per layer and window. Absolute lookup counts can therefore differ with drafting. The card itself counts the
  fully resident windows for the console's expert map. Rows routed to the CPU pool go
  through mapped memory while the card computes its own. When there is room for copies, experts a conversation keeps
  routing to can replace cached copies of experts it stopped using.
  For sustained drafting on one discrete GPU with automatic placement, spare VRAM can
  temporarily hold the drafter's remaining RAM experts, then those of up to four early routed layers.
  Each layer switches over after its copies finish. Prompt staging, KV pressure and sleep return the space.
  Fixed expert placement, file-backed experts and `--reproducible` disable these copies.
- **Experts in the file:** on one card with its own memory, the window that needs such an expert reads it into RAM, in
  place of the expert of that layer the CPU was asked for longest ago. A layer's reads run side by side while the CPU pool
  computes its experts already in RAM; each late one is computed as it lands. If a read fails, the request ends with an
  error. On Linux these reads go around the OS file cache, unless `--resident-budget-gib` leaves enough free RAM to cache
  every expert left in the file. A start with the free RAM to keep the whole file
  cached computes these experts from there instead.
- **Prompt:** a chunk reads every expert on the card. Each layer's off-card experts are copied to staging on the card
  two layers ahead of the products. Experts on a second card travel directly when peer access and a test copy succeed,
  otherwise through a page-locked host buffer. When direct peer copies are active, staging uses `cudaMalloc` memory outside
  the borrowed arena when free memory above the tier floor allows it, falling back to the borrowed arena when memory is tight.
  The expert hidden rows reuse the mixer's projection buffer, and DeltaProduct and
  sparse attention share scratch because only one runs in each block. The buffers and staging can borrow VRAM from
  cached copies until decode starts. Expert homes stay in place. If even a 512-row chunk cannot fit, the engine
  returns the borrowed memory and reads the remaining rows in smaller decode windows. This is slower and logs a warning.
  When experts keep homes on the main card, the tier reserves room for at least an 8,192-row chunk plus the staging of
  the experts off the card (two layers' copies ahead), as DeepSeek41 and ERNIE55 do for their homes, and
  elastic KV growth tries to leave that room free above `--vram-reserve-mib` (less what an open prompt's buffers already
  hold), shrinking cached copies first, and uses that room down to `--vram-reserve-mib` rather than refusing a
  conversation when no borrowable copies remain;
  16,384-row chunks run when more free memory is available. On a card where the reserve does not fit beside every
  expert, fewer experts keep VRAM homes and the rest move to RAM or the file tier; `--expert-cache` still caps the homes
  exactly. A card holding only copies keeps no such room: a prompt borrows the copies.
  For text-only loads with one GPU and one running slot, if even two layers of staging cannot fit after loading the weights,
  the planner skips the prompt reserve and can keep expert homes for decode. Prompts then use decode windows.
  The context budget and VRAM floor still apply. With `--vision dynamic`, the planner keeps the staging reserve
  because the image encoder can borrow VRAM from expert copies but cannot borrow it from fixed homes.
- **Repeated documents** can use one extra checkpoint in a single text session with room for at least four checkpoints
  (`--prompt-cache` at least 4) and `--prompt-cache-root` from 1 to 256. On the first read of a single user turn, the
  server saves the prefix through the newline before a final line of 4 to 64 tokens that contains `?` or starts
  with `Task:`, `Query:` or `Request:` followed by one space and text, as in `Task: Return the invoice total.` The prefix must
  span at least 384 tokens from the user marker and the newline must end a token. After restoring a system prompt of
  at least 256 tokens, the server saves a repeated prefix of at least 256 more tokens when the changed suffix is
  1 to 128 tokens long. A later question can reuse that prefix if the tokens match exactly. This uses an existing cache slot and can change
  prompt chunk boundaries, so reproducible mode skips the extra checkpoint.
- **Edits near the end of a document** can reuse an earlier pass with `--late-edit-checkpoint` (off by default).
  This requires the repeated-document settings above, a spare checkpoint block, no separate system checkpoint
  and no RAM or disk conversation tier. On a first read from the start, the server can save one completed pass
  covering at least 32,768 tokens with 8,192 to 49,152 tokens left before the question. This adds a synchronous
  copy of the running state to host memory even if the document is never edited. The server also keeps the
  prefix IDs. After an edit beyond that point the unchanged prefix can be restored and the revised document
  reused for another question. With the option off, ordinary document checkpoints work as before.
- **Context:** the cache is small: the DeltaProduct state does not grow, each sparse attention layer keeps one FP8 row
  of 528 bytes and one indexer row of 132 bytes a position, and the MTP block keeps one BF16 row of 1,024 bytes and one
  indexer row. The pool's cells take about 6.4 KB a position:
  16,384 positions 106 MiB, 262,144 positions 1.6 GiB, 1,048,576 positions 6.4 GiB, besides 201 MiB of state a slot.
  `--kv int8` stores the attention rows as int8 with the same scales and bytes instead of FP8. When parking a
  conversation previously restored into the same slot and retained buffers fit the cache budget and host RAM floor,
  Mistral 5 reuses the restored cell buffers up to 16 tokens before the prior tail (covering the MTP row rewritten at
  `pos - 1`) and copies only the tail delta, in both `--kv-resident host` and packed VRAM layouts. With one slot on one card or
  in tensor mode, or beside a peer, automatic expert copies can use the space for cells beyond 32768 positions a slot until
  a conversation needs it (a peer primary only when its card supports lazy VMM backing for the KV array). The
  engine checks that the full context fits at startup. Fixed placements and expert homes still reserve the full amount.
  Extra copies can speed up decode, but reclaiming their space for a long prompt can delay the first token.
- **Host KV (`--kv-resident host`):** keeps the small indexer keys in VRAM and backs the larger SDSA KV rows in pinned host
  RAM mapped via NVIDIA host NUMA VMM, staging them incrementally during prompt prefill. At `--max-context 1048576` with
  `--kv fp8`, this shrinks the KV pool from `5,581` to `1,361 MiB` (`-4.12 GiB`), freeing VRAM for more resident expert homes
  (e.g., `133` -> `185` experts/layer on a 32 GiB card). Tradeoff: reads over PCIe add latency during long-context prefill
  and decode (~`10%` prefill and ~`14–31%` decode slower depending on placement and context length), so use it when you need
  more VRAM for experts or longer contexts rather than peak single-slot speed. With multiple slots on non-TP2 VMM starts, the
  shared KV pool cap grows lazily across slots up to `slots × max_context` (startup still reserves one context), so pinned
  host RAM grows with live conversations within the host RAM budget. It is also accepted with `--gpu-mode peer` (where the
  peer holds only experts, with indexer keys on the main GPU and SDSA rows in pinned host RAM), with the same
  speed-for-VRAM tradeoff.
- **Reserve:** 512 MiB of the card stay free beside the copies (`--vram-reserve-mib`), for the kernels loaded at their
  first launch, the prompt products' pools and the graphs. When RAM holds all experts and only some copies fit back
  after a prompt, the tier leaves room for kernel modules without reserving the session a second time.

### Lending VRAM

With one running slot and a segmented, unfrozen expert cache, the server advertises `vram.elastic` in
`GET /v1/status`. Send `{"reserve_mib": 5376}` to [`POST /v1/vram`](../../running.md#lending-vram-post-v1vram)
to ask for 5376 MiB of free space on the main card. Wait for the resize to apply before starting the other
workload. Send `{"reserve_mib": null}` after it finishes to return to the startup reserve.

Raising the reserve above the startup value first backs the slot's full context. A large context leaves fewer
expert copies to lend and can make the request too large. While the reserve is raised, prompt staging borrows
from the remaining copies one layer at a time. Long prompts can slow down or fall back to decode windows.
The reserve is a free-memory target at resize time. Other processes can use that memory.
