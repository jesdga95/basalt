# Qwen4 looped adapter precision

The adapter is opt-in; [configuration](../configuration/index.md#looped-adapter) describes the flags.
It repeats the trained core, not arbitrary layers, and does not change the physical pack geometry.

## Checkpoint contract

Supported checkpoint: `ckpt_best_alesha_v3` from
[Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B), revision
`7b08957d6bf36562a825e3c248285c37f6c361b6`.
Tensor-file SHA256: `cd1328a223cf9e8b30da5f44c8b051d909de5a1e7e6abf6f1cc3fb963c968494`.

The loader validates nested configuration, tensor shapes, finite values and the trained pass limit.
Legacy checkpoint schemas, nonzero LoRA B matrices and nonzero LoopCD guidance are refused rather than approximated.
The released file has 202 LoRA pairs whose B matrices are exactly zero; their updates are skipped.
Tensors named `dflash_bridges.*` are read and discarded: they are zero-initialised low-rank taps for a
block-diffusion draft model, and in the published implementations their output goes only to captured draft
features, never to the layer state the loop carries; no path here consumes them yet.

## Arithmetic

Weights and intermediate adapter values are FP32. Gates are folded in FP64 and rounded once.
Grouped normalization and RMS matching use epsilon 1e-6 independently for each of the four residual streams.

- Entry normalizes the preceding core exit and the saved prelude anchor with learned multiplicative norms.
  Its state term matches the normalized exit's RMS to the anchor, not merely to a scalar anchor RMS.
  Its low-rank delta is also RMS-matched to the anchor.
- Entry state and delta gates use `tanh(base + pass + remaining)`.
- Mixers at physical layers 15, 19, 23 and 27 normalize the preceding core exit. Their low-rank deltas match
  the current residual's RMS, with tanh gates on both delta and residual terms.
- Decode and prompt processing use the same fixed-order FP32 row products, so a token's bits do not depend on the
  prompt chunk's width. Inside a prompt chunk the residual is kept in BF16 (as without the adapter); the entry and
  mixer read and write it widened to FP32, and the kept anchor and core exit are FP32 copies of it.
- Prompt processing applies LoRAs to the FP32 product rows: the GDN qkv, z, out and alpha/beta (when a LoRA sits
  on one of the first three the prompt keeps that product and the norm's output in FP32, adds the delta after
  its projection, and narrows the out rows back to BF16 once), the router, the shared expert's gate/up/down,
  and the QSA q/k/v, in the BF16 layout too (the products are staged in FP32 and narrowed once). A checkpoint
  with a LoRA on `self_attn.o_proj` is still refused there.
- The QSA out projection (loop target `o`, staged route `qsa.cpp:321`) is not that refusal: for the
  210 rank-16 LoRA pairs `tests/models/qwen4exp/prefill/prefill_qsa_lora_parity_test.cpp` proves it
  bit-for-bit against the FP32 reference (q, v and the bo delta, deltas included) at chunk 256 and 128,
  and `hooks.cpp` now sets `nonzero_lora = true` so the prompt route applies it.
- One pass dispatches the original path, with no bridge operations or extra state.

## Validation

The schedule, the checkpoint reader and the row kernels are shared (`src/model/loop`); a model supplies only its
targets, core bounds and state slots. Their tests run in `ctest`:

- `loop_schedule_test` and `loop_checkpoint_test` (CPU): visits, extra state slots and gate and LoRA folds per pass;
  a synthetic checkpoint read in F32, BF16, F16 and as a directory bundle, and malformed ones refused.
- `loop_kernels_parity` (GPU): every row kernel against an FP64 reference; every launch shape of the products (a warp
  per output, a decode window's block per chunk and 8 outputs, 64 x 64 tiles, and tiles with a block per 256-wide chunk
  of the inner dimension) gives the same bits, so a row's result does not depend on how many rows run with it, up to
  70000 rows in one launch.
- `shared_expert_parity` (GPU) also pins the shared-expert LoRAs: with all three pairs live, chunk widths 2, 7, 320
  and 321 tokens against the one-token call, bitwise on the down product's rows and the scalar gate, and the
  prompt path's chain on top (the FP32 rows narrowed to BF16, then the combine over them) bitwise per width.

`tools/greedy_identity.py` on the real pack (conv, struct and prose fixtures, 512 tokens each, default drafting):

- the build without an adapter, and the adapter at one pass, against the build before the adapter: all tokens identical;
- three passes with `--spec 0` against `--spec 8`: all tokens identical;
- three passes against no adapter: they differ, so the passes reach the output.

`tools/batch_identity.py` on the real pack at two and three passes: every slot's tokens, alone and together at 2 and 8
slots, equal a one-slot engine's.

A layer split is checked on the CPU, where `loop_schedule_test` holds every cut against the core and
`qwen4exp_loop_session_test` checks that the stage holding the core uses its own carve's state slots and gets the
adapter's tables on its card, and, at two cards, the results are #1439's and are not re-measured here: with the cut before the
core (the core on the second card), after it, and with `--gpu-mode peer`, `--spec 0` against `--spec 8` is identical;
after the cut and in peer mode the batch check holds at 2 and 8 slots; a cut inside the core is refused at start; one
pass under a split equals no adapter. With the core on the second card the batch check differs at 2 and 8 slots, and it
does without the adapter too: that card's expert cache sizes itself by the slot count, so some of its experts move to
the CPU.

Speed with every expert on the card, at the rig's power limit: one pass costs what the build without the adapter costs.
At three passes a decode window takes 1.63 to 1.72 times one pass's (conv, struct and prose fixtures) and a prompt read
1.71 times at 16K tokens and 1.93 times at 64K, against 1.80 times the visits. (Measured on the rig the baseline numbers were taken on, not re-measured here.) With half the experts in RAM a decode
window takes about the same ratio and a 16K prompt read 1.55 times.

The author-reported quality gains are not established for this NVFP4 pack: greedy AIME 2024/25 and BBH runs and a
community HMMT run show gains inside their run-to-run noise. Full-length inference and parity against a BF16 looped
reference need separate validation.

## State and memory

The physical model remains 40 layers. One/two/three passes execute 40/56/72 visits, with 30/42/54 GDN states
and 10/14/18 QSA caches. Weights and expert residency are shared across visits.
Extra state and prompt/verifier buffers displace expert-cache capacity; they do not silently reduce context. The KV
grows 1.39 and 1.78 times at two and three passes: at 1M tokens and three passes a full context's KV (21.2 GiB with
`--kv int8`) is more than a single card's expert cache (16.9 GiB), which elastic KV gives up as the context fills.
Every slot of the batch windows holds its own extra states; their caches back from the KV pool beside the slot's other
caches, and snapshots, checkpoints and parked conversations carry them.

Pass counts are immutable for a running engine. Persisted conversations are keyed by the adapter's complete
contents, metadata and effective pass count. DFlash uses the final core visit's taps; taps outside the core
are taken once. The checkpoint supplies no trained DFlash bridges; at three passes the drafter's acceptance on the conv,
struct and prose fixtures is within a point of one pass's.
