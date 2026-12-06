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

CUDA parity checks cover 2048-wide, four-stream rows and the older 2560-wide geometry against FP64 CPU references.
The largest observed loop error across these tests was 2.75e-5 absolute and 6.49e-5 relative.
Decode row bits were invariant across row positions in windows of 1..8.

RTX 5090 at a 400 W power limit, adapter microbenchmark:
entry/mixer 25.06/21.95 microseconds for one row and 55.36/42.27 microseconds for eight rows.
These are kernel measurements, not cold engine throughput or time-to-answer.

Real-pack serving checks at 2048 context, INT8 KV and 64-token prompt chunks cover one/two/three passes.
One pass matches the original binary's greedy tokens on arithmetic and code prompts. Parking another conversation
and restoring the first preserves those tokens at every pass count. Three-pass speculation on/off also matches,
including a rejected draft followed by rollback. These are smoke checks, not quality-suite results.

RTX 5090, 400 W, cold `basalt-bench -t conv --seed 123`, speculation off, 2048 context, 5500 GPU expert slots,
resident RAM experts and adaptation off:

| Path | ms/decode window | windows/s |
| --- | ---: | ---: |
| Original, ABBA arms A/A | 3.885 / 3.867 | 257.4 / 258.6 |
| One pass, ABBA arms B/B | 3.873 / 3.884 | 258.2 / 257.5 |
| Two passes | 5.663 | 176.6 |
| Three passes | 7.611 | 131.4 |

Each run generates 1200 tokens. The one-pass difference is within the observed run spread.
Two/three-pass numbers are single runs, not paired performance claims. The structural fixture also completes
7230 generated tokens at three passes and 9216 context. Fixture speeds exceed the short smoke prompts because
routing and request length differ; they are not expected interactive throughput.

`tools/greedy_identity.py` against the previous build, expert tier pinned (5500 slots, resident RAM experts):
without an adapter and with the adapter at one pass, all 900 greedy tokens of the conv, struct and prose fixtures
are identical.

A 16261-token prompt reads through the batched prompt path at 14751/10494/8297 tokens/s for one/two/three passes
(RTX 5090, 400 W, 5500 GPU expert slots, the second of two runs in each engine). The ratios 0.71 and 0.56 follow the
40/56/72 layer visits.

A 10415-token conversation written to the disk conversation cache at three passes is not offered to a two-pass
engine on the same directory; a later three-pass engine restores it and answers with the same tokens.

Author-reported quality gains are not independently established for this NVFP4 pack.
Full-length 512K inference and parity against a BF16 looped reference require separate validation.

## State and memory

The physical model remains 40 layers. One/two/three passes execute 40/56/72 visits, with 30/42/54 GDN states
and 10/14/18 QSA caches. Weights and expert residency are shared across visits.
Extra state and prompt/verifier buffers displace expert-cache capacity; they do not silently reduce context.

Pass counts are immutable for a running engine. Persisted conversations are keyed by the adapter's complete
contents, metadata and effective pass count. DFlash uses the final core visit's taps; taps outside the core
are taken once. The checkpoint supplies no trained DFlash bridges, so drafting acceptance must be measured.
