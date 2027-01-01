# Mistral 5 Nano on multiple cards

The multi-card material from [Mistral 5 Nano](mistral5.md): peer cards, a layer split, and tensor mode.

## Two cards

`--gpu-mode peer` puts the experts on up to five peer cards beside the main one; the [Speed](mistral5.md#speed) tables use one peer. With one
peer it holds every layer's experts it has room for. With two or more, each peer holds a share of every layer's experts, the
bytes it would hold in a block of layers, so a layer's work runs on all the peers at once. `--gpu-mode split` divides the
blocks of layers between two and six cards: card 0 keeps the embedding, head, MTP drafter and vision tower, each card holds
its layers' weights, KV and DeltaProduct state and its own expert tier, and decode and batch windows cross between cards
through mapped page-locked memory, while a prompt chunk copies each card's stream rows to the next card at every layer through
a verified device copy when peer access is available, or through mapped page-locked host memory otherwise, and a split prompt
pass reads one chunk per pass, with no tail rider. A start that asks for a seventh card is refused. Split uses the same
weight formats, per-card kernels and FP32 residual hand-offs as one card, though end-to-end rounding can differ where
placement, prompt chunk sizes or the window cutoff differ (see [precision](../precision/mistral5.md)). Split is opt-in and favors short-prompt prefill: on six cards at 176 W a 16K-token prompt read about 24% faster
than peer while decoding 17-27% slower, and 65K/524K reads were about 15%/9% slower; two-card split read about 17% faster at
16K and decoded 3-9% slower. Per-card decode graph capture and long-prompt staging are follow-ups. A peer trades activations
with the main card over PCIe on every token, so its link sets what it adds: the [Speed](mistral5.md#speed) tables have both cards on PCIe 5.0 x8,
where the peer adds about 7% to conversation decode, and a [community run](../community.md) with the peer on PCIe 4.0 x4 (6.8
GB/s) decoded 17% slower than the main card alone.

`--gpu 0,1 --gpu-mode tensor` splits every layer between two cards ([tensor mode](../configuration/gpus.md#tensor-mode)):
half the DeltaProduct heads and half the sparse attention's query heads on each (the KV and indexer rows whole on both), half
the MLP and shared-expert rows, the latent up-projection by its inner dimension, and the output head in 128-row stripes. The
draft head is split the same way, its spare context rows on the second card. Each routed expert lives whole on one card or the
other (the hot ones, half the drafter's layer on each), every expert stays in pinned RAM, and the first card's CPU pool
computes the ones neither card holds. Both cards read every token; the sums cross over P2P, or pinned host memory when CUDA
reports no peer access (`--diag-tensor-link host|p2p` picks one). It runs one slot (`--max-running 1`), no batch windows, and
no `--kv-pool`; `--vision` stages the image encoder in page-locked RAM (the 2-layer ring when RAM is tight), which the memory
plan counts in host RAM, and a picture borrows its work buffers on GPU 0 from the expert copies; with the drafter it needs the
subset draft vocabulary (not `--draft-vocab none`). `mistral5_tp2_parity <pack>` checks it against one card (it skips without
two GPUs).

On Windows the RAM experts are pinned through host VMM, and the shared mapping's limit follows the cards' free memory
(`(free - 512 MiB) x 24`). A peer filled to its reserve leaves room for only part of the RAM tier, and the layers left
pageable are copied to the main card at about half the rate in every prompt chunk and keep their experts on the CPU in
decode. So with one peer and the default `--peer-reserve-mib`, the start leaves the peer enough extra headroom for the
limit to cover the RAM tier, or as much of it as the host budget allows (the log line `peer headroom for prompt copies:
N MiB extra`). On two 16 GB cards that is about 550 MiB, 174 fewer experts on the peer. An explicit
`--peer-reserve-mib` is used as given.

With ample RAM the main card holds copies only, made from RAM. Beside a peer, RAM also holds the hottest experts the peer
homes, as many a layer as the main card has copy slots and the free RAM at the start has room for, so every copy slot fills
and the main card serves more lookups itself. That takes more RAM (the start line "RAM expert tier" gives it); a start with
less free RAM holds fewer, and says so.
