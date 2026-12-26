# GLM-5.3-Flash parity and speed

Back to [GLM-5.3-Flash](../glm-5-3-flash.md).

## Parity

- Against the original checkpoint, tensor by tensor: every F32 tensor of all 46 blocks (norms, conv taps,
  biases, `A_log`, `dt_bias`, router and indexer weights, mHC bases and scales) at 0.0000% relative rms, none
  unmapped - the checkpoint's tensors read over HTTP, each against the pack's stored row.
  `tools/convert/verify_pack.py` reports
  1412 of 1412 tensors equal to the source GGUF for IQ2_XXS. Outside the routed experts the pack is
  byte-identical to the GGUF it came from.
- The routed experts carry the loss: against the checkpoint's FP8 weights times `weight_scale_inv`, the gate/up
  rows of the IQ1_S pack differ by 48.8% relative rms (correlation 0.891) and the IQ2_XXS pack by 34.5%
  (0.943); the shared expert, IQ3_XXS down, 18.8% (0.983).
- Every kernel against a double-precision CPU reference on the model's own geometry, in
  [`tests/models/glm5next/kernels/`](../../../tests/models/glm5next/kernels): the KDA recurrence and its front and
  output norm, the key pooling, the indexer's scores and selection, the sparse-MLA read, the cell expansion. The
  engine against the checkpoint's own forward pass over the tiny pack, teacher-forced on the ids the reference
  itself fed: the prefill row's logits at cosine 0.9998 with the same top-5, so KDA, the indexer, the MoE, mHC and
  the head are right across a window
  ([`tests/models/glm5next/forward_test.cpp`](../../../tests/models/glm5next/forward_test.cpp)).
- Engine against **llama.cpp over the same IQ1_S bytes** - two engines, one set of weights, so this measures
  Basalt's decode path and not the quantisation. `tools/ppl_gate.py`, 20 chunks of wikitext-2, 255 scored rows
  each, the tier pinned (`--diag-tier-vram 8`), the drafter off the scored rows:

  | | PPL | KLD mean (median, p99) | top-1 vs the base |
  | --- | --- | --- | --- |
  | llama.cpp's own rows (the base file) | 5.5144 ± 0.1813 | - | - |
  | Basalt, IQ1_S pack | **5.5217 ± 0.1821** | 0.0447 (0.0179, 0.378) | 91.84% |
  | Basalt, IQ1_S pack, peer on an RTX 4070 Ti SUPER | 5.5328 ± 0.1827 | 0.0464 (0.0198, 0.3688) | 91.57% |

  A perplexity 0.13% off llama.cpp's, and per chunk between ×0.94 and ×1.04 with no trend: the decode path
  reproduces the other engine's distribution over the same weights. The 91.84% is agreement between two
  engines, not accuracy - llama.cpp's own top-1 against the corpus token is 60.06% on these rows. How far the
  pack sits from the original model is a separate measurement against a BF16 base: [against the BF16
  reference](#against-the-bf16-reference).

  The peer row is the gate's control for *where* an expert gets computed: the second card took 51.6% of the main
  tier's 2.69M lookups ([two cards](../glm-5-3-flash.md#two-cards)) and perplexity stayed inside the noise of the tier itself. Two
  one-card runs of these rows - a fresh process, same arguments - agree on 92.55% of chunk 0's picks and differ by
  0.137 nats a row on average; the peer arm against the one-card arm agrees on 94.90% and differs by 0.110. A row
  the peer computed is a grouped card kernel over a q8_1 activation where the pool's is fp32 CPU arithmetic, so a
  small per-row difference is the expected result; a row wired to the wrong expert or summed without the SwiGLU clamp
  is what would move perplexity by a multiple, and it does not.
  Reproduce it with
  `python3 tools/ppl_gate.py --model GLM5.3-Flash-UD-IQ1_S.basalt --base <llama.cpp's .kld> --out <dir> --architecture other --chunks 20`
  and the engine's own flags after it, which the gate hands to the engine: `--gpu 0 --vram-reserve-mib 512
  --diag-tier-vram 8` for the run above. Name the card even when one is enough: the gate puts the model on
  `--gpu 0,1 --gpu-mode peer` by itself when it sees two cards. The rows above give the gate the main card on its own
  for the first Basalt arm, and that card first with `--gpu-mode peer` for the peer arm, both with
  `--vram-reserve-mib 512`.

## Against the BF16 reference

The reference is the model in BF16: unsloth's BF16 GGUF (14 shards, 597.6 GiB) scored by `llama-perplexity` over 100
chunks of wikitext-2, `glm5-bf16-base.kld` ([Hugging Face](https://huggingface.co/yomgui1/GLM-5.3-Flash-Basalt),
sha256 `374d93d6e2719f2de50cfb0076d2c040f9039f1ad6fb0e029cf8bc073f98de48`). Its perplexity is 3.2276, and 3.2260 over
the 25,500 rows the gate scores: `tools/ppl_gate.py --base-stats` reading the file on its own, which is the figure the
engine's own base column reproduces.

| Pack | PPL | KLD mean | KLD median | KLD p99 | Top-1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| UD-IQ1_S (100 chunks, base 3.2260) | 6.3141 ± 0.0958 | 0.75052 | 0.26630 | 6.0599 | 69.35% |
| UD-IQ3_XXS (20 chunks, base 2.2714, peer, `--diag-tier-frozen`) | 2.9342 ± 0.0821 | 0.34626 | 0.05611 | 3.9366 | 83.10% |
| Q4_K_M (20 chunks, base 2.2714) | 2.3693 ± 0.0609 | 0.08056 | 0.00806 | 1.1767 | 92.75% |
| NVFP4 (`nvidia/GLM-5.3-Flash-NVFP4`, 20 chunks, base 2.2714) | 2.4069 ± 0.0618 | 0.10742 | 0.01206 | 1.4997 | 91.49% |

An NVFP4 pack (170.1 GiB, 159.5 GiB routed experts) can be built from `nvidia/GLM-5.3-Flash-NVFP4` against any existing
`glm5next` base pack with:

```sh
python3 tools/convert/convert.py --sections-from BASE.basalt --checkpoint NVFP4_DIR --out GLM-5.3-Flash-NVFP4.basalt
```

T 1, 100 chunks, the tier pinned (`--diag-tier-vram 8`: a token's worth of slots on the card, 8 of the 288 experts a
layer in 2.17 GiB, the whole 78.0 GiB pool in RAM), 18.5 tokens/s on an RTX 5080 at `--gpu 0 --vram-reserve-mib 512`,
`TIER final` reading 20.5% VRAM, 12.1% bus copy and 67.4% CPU. It is the largest gap of any pack in the
[gate](../../precision/quality.md): 0.671 nats a row over the base, where the published packs sit at 0.003 (Inkling 2 Mini's
NVFP4), 0.020 (Flash-Next's Q8_0), 0.209 (Hy4-flash) and 0.278 (DeepSeek-V4.1-Flash). IQ1_S is the most aggressive
quantisation on that table, and the number agrees with the tensor audit above, where the gate/up rows of the same pack's
experts sit 48.8% relative rms from the FP8 source at correlation 0.891.

The gap is quantisation, not state carried between requests, and these rows separate the two signatures. Excess nll over
the base is flat across the scored window: +0.639 at positions 256-287, +0.724 at 288-319, +0.668 at 480-511. Carried
state is worst at the first scored row and decays, and it does not appear. Per-chunk KL runs against the base's own
confidence instead of against the chunk index, r = -0.72 against the base's nll: ×1.15 on chunk 43, where the base itself
sits at nll 1.765, and ×4.93 on chunk 8, where the base sits at 0.617. KL weights the base's high-probability region, so
a lossy expert layer shows up largest exactly where the base is sure.

Reproduce it with
`python3 tools/ppl_gate.py --model GLM5.3-Flash-UD-IQ1_S.basalt --base glm5-bf16-base.kld --out <dir> --architecture other --chunks 100`
and the engine's own flags after it, `--gpu 0 --vram-reserve-mib 512 --diag-tier-vram 8`. Over the first 20 chunks these
same rows give PPL 5.5217, the perplexity the pack scores against the llama.cpp IQ1_S base above: a pack's own nll does
not depend on which base it is read against, so the two runs reproduce to the last digit.

## Speed

`basalt-bench` on `GLM5.3-Flash-UD-IQ3_XXS.basalt`, RTX 5090 at 400 W with an RTX 5060 Ti at 180 W as `--gpu-mode peer`,
`--max-context 32768 -p 16384 -t conv,prose --seed 7`, one run, the routed experts 52.6% main card, 24.6% second card,
8.5% bus copy and 14.3% CPU over the decode fixtures:

| test | t/s |
| --- | ---: |
| pp16384 | 1275 |
| tg conv | 35.2 |
| tg prose | 40.2 |

`GLM-5.3-Flash-NVFP4.basalt` on an RTX 5090 alone at 475 W, `-t conv,struct,prose -r 1 --seed 7`, decode only (its
prompt speed on the prompt path above is not measured here):

| test | t/s | ms a window |
| --- | ---: | ---: |
| tg conv | 16.6 | 60.2 |
| tg struct | 16.8 | 59.5 |
| tg prose | 19.0 | 52.6 |

Decode is bound by the experts that live in RAM, not by the card. On the NVFP4 pack a token is 58.1 ms of wall time,
17.9 ms of it kernels and most of the rest the host waiting behind expert copies: a token promotes 1.53 GiB over a bus
that sustains 18.6 GB/s, so collapsing the waits would not shorten a transfer, and capping the merged copy at 4 MB moved
placement toward the CPU and cost 0.7 ms a token, so a 12.58 MB expert goes in one transfer. What moves is host memory:
2.96 GB a token on that pack (1.36 GB read by the CPU pool, 1.6 GB over the link) at about 51 GB/s, and on the IQ3_XXS
pack with a peer about 700 MB of RAM-resident experts a token whichever path computes them, against about 55 GB/s of host
reads at the CPU's 88 W cap. That shared ceiling is why re-splitting the pool and the bus is flat (two thirds to the pool
is 9% slower), and why landing a promotion only at the lookup that reads it, starting promotions before the sum's gap or
a per-token claim cap of 256 all measured slower. Skipping the wait whenever a copy happened to have landed was faster,
but its placement, and so its sampled tokens, moved from run to run.

The CPU pool's share is the tier's second link, not a leak: `bus_count` hands half of the card's misses to the link and
half to the pool, and the copies the per-token claim cap refuses fall to the pool too. Its 108 experts a token on the
NVFP4 pack are about 3.4 ms of wall at the 15 workers the start picks; 4 workers cost 9.3 ms a token and 23 do not help.

Fusing the RMS norm with the q8_1 quantization behind it is exact and still not worth it: the barrier and the re-read of
the row inside the norm cost 0.9 ms a token more than the separate quantization launch they removed. `row_norm_parity`
keeps the check that the device LayerNorm is the host loop's bits.

A layer's projections of one input share one q8_1 quantization, and every reader of it runs before any product that
quantizes its own input into the same block; a product in between would hand the next reader another activation's
blocks.

## Not measured

The model has no `gpu-mode split`, idle sleep, `--kv`, pictures or prompt skip. `--logprobs` with
`K` is refused: the session reads a window's rows for the perplexity gate (`copy_logits`) but does not
implement `row_logprobs`, so a request asking for `K` gets "this model keeps no logits".
