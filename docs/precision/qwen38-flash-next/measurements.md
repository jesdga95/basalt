# Flash-Next quality measurements

Back to [Qwen3.8-Flash-Next precision](../qwen38-flash-next.md).

## Measured costs

Gate: 100 chunks, 400 W + 180 W, tiers pinned. Paired against the default (Q6_K dense, int8 KV),
the mean over chunks with a 95% interval. **Lossless** means the interval contains 0 or the output is bitwise equal. **Measurable**
means it excludes 0.

| Switch | Paired dKLD [95% CI] | Top-1 points | Verdict |
|---|---|---|---|
| Q6_K dense projections, against BF16 dense | -0.0072 [-0.0086, -0.0058] | +0.82 | measurable |
| Q6_K dense, against Q8_0 dense | -0.0059 [-0.0074, -0.0043] | +0.55 | measurable |
| Q8_0 dense, against BF16 dense | -0.0014 [-0.0025, -0.0003] | +0.27 | measurable |
| int8 hc copy (`hc8`) in decode | -0.0002 [-0.0014, +0.0011] | +0.02 | lossless |
| int8 activations into GDN and QSA projections | -0.0004 [-0.0014, +0.0006] | -0.04 | lossless |
| int8 activations into the shared expert | +0.0005 [-0.0004, +0.0014] | -0.02 | lossless |
| int8 activations into the head | -0.00009 [-0.00012, -0.00005] | 0.00 | measurable, 0.1% of KLD |
| int8 activations into routed experts (W4A8) | +0.0002 [-0.0008, +0.0012] | -0.15 | lossless |
| fast math and approximate intrinsics | -0.0003 [-0.0012, +0.0006] | +0.11 | lossless |
| int8 KV against fp16 KV | +0.0000 [-0.0010, +0.0010] | +0.15 | lossless |
| fp16 KV prompt attention, one fp16 mma against hi + lo parts | -0.0003 [-0.0012, +0.0006] | -0.09 | lossless |
| k8v4 KV | +0.0056 [+0.0038, +0.0073] | -0.20 | measurable |
| CPU tier against GPU tiers (98.8% of rows on the CPU) | -0.0005 [-0.0015, +0.0005] | +0.28 | lossless |
| prompt path against decode | -0.0000 [-0.0010, +0.0009] | +0.13 | lossless |
| verify window width, T 1 against T 3 | 0 | 0 | lossless, 5,100 of 5,100 rows bitwise equal |
| fp16 against fp32 indexer keys (below 2,048 tokens) | 0 | 0 | no effect, 25,500 of 25,500 rows equal |
| Q5_0 down layers on MMQ prefill and the device-planned decode tail, against the dequant GEMM and the host-planned tail: UD-Q3_K_XL (20 such layers) | -0.0005 [-0.0014, +0.0005] | +0.17 | lossless |
| the same on UD-Q2_K_XL (one such layer) | +0.0004 [-0.0006, +0.0013] | -0.03 | lossless |

All roundings off at once (BF16 dense, fp32 activations everywhere, fp16 KV, exact math): PPL 3.2866 against 3.2975 default,
KLD 0.05308 against 0.06213, top-1 92.55% against 91.59%. Removing every rounding lowers KLD by about 0.009 (15%). The Q8_0-dense
pack alone gives -0.0059 of that. The Q8_0-dense pack is about 7% slower on prose and 3% on struct than the default.

### K8V5 experiment (single RTX 5090, 475 W)

`--kv k8v5` is rotated Q8_0 K plus rotated Q5_1 V (928 bytes per cell). Measured on `Qwen3.8-FN-NVFP4.v2`, 100 wikitext
chunks of 512 tokens, T 3 verify windows, `--spec 5`, adaptation off, and `--expert-cache 9000` pinned: without a fixed slot
count the automatic tier sizes itself from free VRAM, placement moves between processes, and rows stop being comparable.

| Format | KLD mean | KLD p99.9 | Top-1 | PPL | KV pool |
|---|---:|---:|---:|---:|---:|
| fp16 | 0.06231 | 1.888 | 91.74% | 3.3008 | 2,048 B/cell |
| int8 | 0.06198 | 1.767 | 91.76% | 3.3050 | 1,056 B/cell |
| k8v5 | 0.06267 | 1.955 | 91.64% | 3.3068 | 928 B/cell |
| k8v4 | 0.06775 | 1.813 | 91.33% | 3.3173 | 816 B/cell |

Paired over the 100 chunks, 95% chunk-bootstrap interval:

- k8v5 against int8: dKLD +0.0007 [-0.0009, +0.0021], top-1 -0.12 [-0.37, +0.15] points: lossless.
- k8v5 against fp16: dKLD +0.0004 [-0.0011, +0.0017], top-1 -0.09 [-0.34, +0.17] points: lossless.
- k8v5 against k8v4: dKLD -0.0051 [-0.0068, -0.0035], top-1 +0.31 [+0.04, +0.60] points: k8v5 is better.

The allocation deltas match the format exactly: at 4,096 cells the QSA layers take 5,505,024 B more than k8v4's pools and
6,291,456 B less than int8's, i.e. 112 B and 128 B a cell over 12 layers and 4,096 cells. The p99.9 is 10.7% above int8's
while the mean is indistinguishable, and the maximum is below int8's (19.86 against 20.06). Verify-window width does not
change the output: T 1 and T 5 against T 3 are 5,100 of 5,100 rows bitwise equal, and two runs of one format with the
tiers pinned are row-for-row identical.

Throughput at the same settings (16K prefill, then the decode fixtures): prefill 7,202 tok/s against k8v4's 7,181 and int8's
7,837; struct decode 457 tok/s against 444 and 484. The 5.6% gap to int8 on struct is the fused verify-window kernel
(`qsa_dec_attn`, used for int8; k8v5 uses the batched decode reader like k8v4); the bytes
moved are 12% below int8's.

UD-IQ1_S, converted as shipped (layer 18: IQ2_S gate, IQ2_XXS up; each half on its own format's kernels, the same bits as
a uniform layer's rows): PPL 3.4049, KLD 0.2676, top-1 82.76% (100 chunks, T 3, int8 KV, resident experts).

The Q5_0 rows: KLD 0.0943 against 0.0948 on UD-Q3_K_XL, 0.1520 against 0.1517 on UD-Q2_K_XL, tiers auto-sized. The
device-planned tail runs only when every layer's expert formats are in it, so on these packs the decode rounding moves as well as
the prompt's.

IQ2_S, IQ3_XXS and IQ3_S gate/up with Q5_1 down can use the device-planned tail. On the mixed IQ3_S-Q4 pack, enabling
these pairs changes the decode path. With tiers pinned, the BF16 gate (100 chunks, T 3, INT8 KV) measured PPL 3.23857 to
3.24341, mean KLD 0.0954673 to 0.0954654, and top-1 agreement 89.8314% to 89.8471%.
