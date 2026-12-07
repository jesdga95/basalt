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
- Prompt processing applies LoRAs only to FP32 product rows (the GDN alpha/beta, the router, and the QSA q/k/v
  when the layout keeps them in FP32); a checkpoint with a LoRA on a BF16 product row is refused there.
- One pass dispatches the original path, with no bridge operations or extra state.

## Validation

The schedule, the checkpoint reader and the row kernels are shared (`src/model/loop`); a model supplies only its
targets, core bounds and state slots. Their tests run in `ctest`:

- `loop_schedule_test` and `loop_checkpoint_test` (CPU): visits, extra state slots and gate and LoRA folds per pass;
  a synthetic checkpoint read in F32, BF16, F16 and as a directory bundle, and malformed ones refused.
- `loop_kernels_parity` (GPU): every row kernel against an FP64 reference; the warp and tile gemm shapes, and the
  tiles that sum each 256-wide chunk of the inner dimension in a block of their own (a low-rank down projection: few
  tiles over a long inner dimension), are bit identical, so a row's result does not depend on how many rows run with
  it, up to 70000 rows in one launch.

`tools/greedy_identity.py` on the real pack (conv, struct and prose fixtures, 512 tokens each, default drafting):

- the build without an adapter, and the adapter at one pass, against the build before the adapter: all tokens identical;
- three passes with `--spec 0` against `--spec 8`: all tokens identical;
- three passes against no adapter: they differ, so the passes reach the output.

`tools/batch_identity.py` on the real pack at two and three passes: every slot's tokens, alone and together at 2 and 8
slots, equal a one-slot engine's. A layer split is checked on the CPU only: `loop_schedule_test` holds every cut against
the core and `qwen4exp_loop_session_test` checks that a split stage holding the core uses its own carve's state slots; it
has not run on two cards.

These are identity and smoke checks. Speed, memory at long context and the author-reported quality gains are not
established here for this NVFP4 pack; full-length inference and parity against a BF16 looped reference need
separate validation.

## State and memory

The physical model remains 40 layers. One/two/three passes execute 40/56/72 visits, with 30/42/54 GDN states
and 10/14/18 QSA caches. Weights and expert residency are shared across visits.
Extra state and prompt/verifier buffers displace expert-cache capacity; they do not silently reduce context.
Every slot of the batch windows holds its own extra states; their caches back from the KV pool beside the slot's other
caches, and snapshots, checkpoints and parked conversations carry them.

Pass counts are immutable for a running engine. Persisted conversations are keyed by the adapter's complete
contents, metadata and effective pass count. DFlash uses the final core visit's taps; taps outside the core
are taken once. The checkpoint supplies no trained DFlash bridges, so drafting acceptance must be measured.
