# How quality is measured

Basalt scores a model against a stored full-precision reference, through the decode path that generates tokens.

## The quality suite

Quality is measured with the [quality suite](quality-suite.md): stored BF16 top-K log-probabilities on chat conversations the BF16
model wrote itself, scored through the engine's teacher-forced serve path (or llama.cpp for a GGUF). It reports mean KLD with
percentiles, top-1 agreement, the change in the top token's probability and the PPL ratio, each with a conversation-bootstrap
error bar, and compares two builds on the same rows in a paired mode.

Numerics changes: report these next to the previous build's, with the paired error bar. Bitwise-neutral changes: show
[greedy identity](#greedy-identity).

## Lossy routing flags

Opt-in flags on the mixture-of-experts models trade accuracy for fewer experts that no GPU holds. Each one given is named in
the start's one lossy warning, `--serve` reports it (`INFO lossy=`), `basalt-bench` marks the run LOSSY and `--community`
refuses it.

- `--route-tail-skip [R]`: in a decode window, an expert no GPU holds is neither copied nor computed when every entry of the window
  that names it ranks R or lower by router weight (0-based of the model's k routed experts). Its entries get weight 0; the other
  weights stay as the router gave them (no renormalisation). R is 1 to k-1, lower drops more; the flag alone is k-1. When all
  off-GPU experts fit in RAM (`file_frac == 0`), this rule is exact. When off-GPU experts spill to disk (`file_frac > 0`), it
  progressively shifts a per-token linear and L2 energy budget (single constant `0.5`, bounded against `w_R` and `sum_{r>=R} w_r^2`)
  from RAM misses (`rank >= R`) to weaker disk misses (`rank > 0`, lightest first), always keeping rank 0 and backing off RAM drops
  in tokens that already dropped disk misses.
- `--route-prior [LAMBDA]`: a decode window picks its top k as if every expert a GPU holds had LAMBDA added to the score the
  router ranks by: the log probability for a softmax router (Flash-Next), the biased score `s + bias` for a sqrt-softplus or
  sigmoid one (DeepSeek, Hy4, ERNIE-5.5). The weights stay the router's own scores of the picked experts, normalised over the picks as the
  model normalises them. LAMBDA is in (0, 16]; the flag alone is each model's own default (0.5 on Flash-Next, 0.1 on
  DeepSeek, 0.01 on Hy4, 0.05 on ERNIE-5.5), since the scores' scales differ.
- `--route-tail-skip-share SHARE` (Mistral 5 Nano only): in a decode window, a token's experts no GPU holds are
  taken lightest first while their summed share of its router weight stays at or below SHARE. Such an expert is neither copied
  nor computed (weight 0) unless another entry of the window still runs it on the CPU; the other weights stay. SHARE is in (0, 1).
- `--route-substitution-gap GAP` (Mistral 5 Nano only): in a decode window, for an expert no GPU holds, substitutes the held
  expert its token did not pick with the highest biased router score (`s + bias`) when their biased scores differ by at most
  GAP of the token's summed gate score. The substitute expert's weight is `min(s_new, s_old)` over the token's original sum, scaled
  as the router's are; the other weights stay. GAP is in (0, 1).

The last two are designed to work together. For any chosen KLD budget you are willing to trade, setting only one of the
two flags is not justified: the highest decode throughput at that KLD comes from a joint pair of values for both flags,
tuned experimentally and listed per model on its precision page. With these two flags, the tier rates its experts by the
share of router weight the router's own picks carried, not by what ran in their place; Mistral 5 Nano's tensor mode
leaves them off.

"Held" means a main-card slot or a second card's. The flags are off for prompts and for the drafters' own routing, and off when
every expert is held by a GPU (nothing to skip). DeepSeek, Hy4 and Mistral 5 Nano read which experts are held at the start of
each decode window, so a copy that lands during a window counts from the next one. Routing then follows placement, and placement
follows history, so the same prompt can give different text on different runs. Their final `TIER` lines count what `--route-tail-skip` and
`--route-tail-skip-share` dropped and what `--route-substitution-gap` substituted.
Each model's page has the measured cost and speed: [Flash-Next](qwen38-flash-next.md#lossy-routing-flags),
[DeepSeek](deepseek41.md#lossy-routing-flags), [Hy4-flash](hy4-flash.md#lossy-routing-flags),
[Mistral 5 Nano](mistral5.md#lossy-routing-flags).

## Greedy identity

Pin the placement first, or experts moving between the CPU pool and the GPUs will round differently: `--adapt-swaps 0 --peer-adapt-swaps 0`,
a fixed `--expert-cache N`, and a fixed peer tier. On Flash-Next the pinned setting also returns the prompt's expert-cache loan
before the next decode window.

Forced-window identity (the same window width must give the same rows):

```sh
python3 tools/ppl_gate.py --model PACK.basalt --architecture qwen4exp --engine-bin bin/basalt --base flashnext-bf16-base.kld \
    --chunks 20 --t {1|3|7} --out DIR --expert-cache N --kv int8 --resident-experts --peer-exclusive --prefill auto
python3 tools/ppl_gate.py --diff DIR1/rows.tsv DIR7/rows.tsv
```

MTP on and off, token by token: one engine session per configuration over `--serve`:

```sh
bin/basalt --serve --model MODEL.basalt {--spec 0 | --spec 7} --expert-cache N --prefill auto --kv int8 \
    --vram-reserve-mib 700 --resident-experts --peer-exclusive --gpu 0,1 --gpu-mode peer --max-context 8192 \
    --adapt-swaps 0 --peer-adapt-swaps 0 --exp concur9_logit_hash=1
```

After `READY`, `GEN 256 temperature=0 ID,ID,...` on stdin returns `T ID` lines and ends with `DONE`; `QUIT` ends the session. `LH` hash lines on stderr. Compare per position, matching rows by position.

Batch slots against solo requests, one build: each fixture prompt solo, alone in every slot, and all prompts together
with the prompt-to-slot order rotated, token by token against the solo run (drafting off):

```sh
python3 tools/greedy_identity.py --slots bin/basalt --model PACK.basalt -- --expert-cache N --kv int8
```

A row's bits do not depend on its slot, its place in the window or the window's width, solo or batched. What can differ
is the prompt read: a solo request reads a part of up to `--short-read` tokens through decode windows, a slot reads it
batched, and the two are different computations ([prefill](qwen38-flash-next.md#prefill)). The check therefore runs
with `--short-read 0`.

`--prompt-cache-every` adds stops inside a long message, and where a read is cut decides how it rounds. A read resumed at a stop
gives the same rows as a fresh read with the same stops, not always the rows of one read whole; which stops a read gets depends on
what was cached before it. Its measured cost: [Qwen4-35B-A3B](qwen4-35b-a3b.md#checkpoints-inside-a-message---prompt-cache-every).

## Wikitext KLD

The KLD and PPL numbers in the model precision pages come from wikitext KLD: wikitext-2 against a llama.cpp KL-divergence base.
The [quality suite](quality-suite.md) is the preferred method for measuring a model's quality, while wikitext KLD remains valid
for quick checks and reproducing those numbers.

### The gate

`basalt-bench --kld --kld-base FILE` runs the gate. `tools/ppl_gate.py` runs it offline against a built engine ([commands](#reproduce-the-reference)).

- **Text:** wikitext-2 in 512-token chunks. The first 256 tokens of each chunk are prefilled.
- **Scored rows:** 256 to 510, through the decode path in verify windows of `--kld-t` tokens (default 3). The window tokens are the
  reference text, so the drafter's output is not used.
- **Reference:** a llama.cpp KL-divergence base file (`--kl-divergence-base`).
- **KLD** is KL(base || test) over the full vocabulary, from the fp32 log-softmax, summed in double. Base terms at log-probability -16 or
  below are skipped, a tiny underestimate.
- **Reported:** PPL, mean KLD (the tables also give median and p99) and top-1 agreement.
- **Length:** 20 chunks for a quick check. A change to numerics needs 100.
- **Coverage:** the 256-token prefill halves run each model's prompt path for that length: MMQ for Flash-Next, whose FP4 prompt path
  (used from 1,024-token chunks) and split prompt across cards the gate does not reach; those are measured separately
  ([Flash-Next prefill](qwen38-flash-next.md#prefill)). Inkling 2 Mini's halves run its FP4 experts.
- **Determinism:** two runs of one build match row for row, with the tiers pinned (see [greedy identity](#greedy-identity)).
- **Batch slots:** `tools/ppl_gate.py --parallel N` scores the chunks N at a time in batch slots (waves of `BGEN` requests with
  `--max-running N`). Requests that get `BWAIT` retry in submission order after the admitted slots finish. An entire round
  waiting, five minutes without an admission or slot completion, or missing or duplicate scores fails the run. Each chunk
  must cover the same positions in `rows.tsv` as in a solo run, once per pass. Only `ppl=K` rows identify their chunk.
  Use a solo `GEN` for `score=N`. A batch slot rejects it before writing any text or binary rows.
- **Paired report:** `tools/concurrent_kld.py suite OUT.json` writes the fixed-window manifest (the bench fixtures plus
  degenerate controls, deterministic by seed), and `concurrent_kld.py report --base DIR --arm NAME=DIR` summarises each arm's
  `rows.tsv` paired against the base run on their common rows (the paired row count, the mean paired |ΔKLD| and the identical-row
  percentage beside each arm's own summary). Repeated passes pair in order. The report and `ppl_gate.py --diff` stop when a
  pair has another target token or another reference.

### The BF16 reference

Every score is against the original model in BF16:

| Model | Base | Base PPL |
| --- | --- | --- |
| Qwen3.8-Flash-Next | unsloth's BF16 GGUF through `llama-perplexity` (llama.cpp commit 436f6f89e), 100 chunks of 512, `-b 8192 -ub 8192` | 3.2749 (3.2733 on the scored rows) |
| DeepSeek-V4.1-Flash | a BF16 GGUF made with `convert_hf_to_gguf --outtype bf16` (llama.cpp 330f0189), wikitext-2, 100 chunks of 512 | 2.7394 (2.7314 from the stored rows) |
| Qwen3.8-27B | unsloth's BF16 GGUF through `llama-perplexity` (llama.cpp 5676dfbe), wikitext-2, 100 chunks of 512, `-b 8192 -ub 8192` | 6.7437 (6.7411 on the scored rows) |
| Hy4-flash | Tencent's BF16 checkpoint converted to a BF16 GGUF (llama.cpp 0a054d0b0), through `llama-perplexity` with the llama.cpp port's Engram gate norm epsilon set to FP32's and `add_bos_token=true`, wikitext-2, 100 chunks of 512; `hy4flash-bf16-base.kld` | 18.416 (over the 25,500 scored rows) |
| Inkling 2 Mini | the official release with its experts dequantized to BF16 (no BF16 checkpoint exists; the release ships NVFP4 and MXFP8 experts): a BF16 GGUF from `convert_hf_to_gguf --outtype bf16` (llama.cpp 29b52d398), through `llama-perplexity`, wikitext-2, 100 chunks of 512, `-b 8192 -ub 8192`; `inkling2-bf16-base.kld`. Not comparable with the other models' true-BF16 bases | 7.0714 |
| GLM-5.3-Flash | unsloth's BF16 GGUF (14 shards, 597.6 GiB) through `llama-perplexity`, wikitext-2, 100 chunks of 512, `-c 512 -b 2048 -ub 2048 -ngl 2 --n-cpu-moe 99`: the 597.6 GiB of weights fit neither the 16 GB card nor the 128 GB of host RAM, so they page from NVMe at 3.2 tok/s and the run takes 4 h 31 m; `glm5-bf16-base.kld` ([yomgui1/GLM-5.3-Flash-Basalt](https://huggingface.co/yomgui1/GLM-5.3-Flash-Basalt)), sha256 `374d93d6e2719f2de50cfb0076d2c040f9039f1ad6fb0e029cf8bc073f98de48` | 3.2276 (3.2260 on the scored rows) |
| ERNIE-5.5-Flash | Baidu publishes an official BF16 checkpoint (`baidu/ERNIE-5.5-Flash-Preview-BF16`, ~560 GB); a wikitext-2 100-chunk BF16 KLD base needs a machine that fits the checkpoint | none |

The official Flash-Next packs are scored against the Flash-Next base on their
[Hugging Face card](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt#quality). That gate is 100 chunks, T 3, int8 KV, resident
experts and tiers pinned, on an RTX 5090 at 400 W with an RTX 5060 Ti at 180 W.

The bases are published as the [basalt-kld-bases](https://huggingface.co/datasets/jesdga/basalt-kld-bases) dataset on Hugging Face,
with checksums: pass one to `basalt-bench --kld --kld-base FILE` to score a build or a self-converted pack.

A quantized base is not a reference. llama.cpp's Q8_0 GGUF adds its own rounding, so every pack reads 0.003 to 0.010 KLD higher against a
Q8_0 base than against BF16 (see [Flash-Next](qwen38-flash-next.md#summary)).

### Reproduce the reference

Flash-Next base (the model does not fit in RAM and VRAM, so the experts stream from disk):

```sh
llama-perplexity -m Qwen3.8-Flash-Next-BF16-00001-of-00008.gguf -f wikitext-2-raw/wiki.test.raw \
    --kl-divergence-base flashnext-bf16-base.kld -c 512 -b 8192 -ub 8192 --chunks 100 -ngl 99 --n-cpu-moe 99 -t 16
```

Score a pack against it with the same command and `-m PACK.gguf --kl-divergence` added.
