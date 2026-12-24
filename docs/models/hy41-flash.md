# Hy4.1-flash

[Convert Tencent's BF16 weights](hy4-flash.md#hy41-flash-from-bf16) to
`Hy4.1-flash-Q6_K.basalt`. The pack includes the DFly2.1 drafter. See the
[precision comparison](../precision/hy4-flash.md#hy41-flash) for the KV cache choices.

## Chat

The released Hy4.1 template supports `high` (the default) and `none`. Requests for
`low` and `medium` render as `high`. The template rejects `max`, including the
`xhigh` alias. Read the supported tiers from `/v1/models` when switching between
Hy4 releases. The original Hy4-flash template also supports `max`.

## Standard benchmark

Run the [community preset](../community.md) on two cards with the larger card first.
Replace `NAME` with your submitter name.

```sh
bin/basalt-bench --community --submitter NAME --model models/Hy4.1-flash-Q6_K.basalt \
    --gpu 0,1 --gpu-mode peer
```

The registry identifies Hy4.1-flash from the logit correction rank of 128 in the embedded
Hugging Face configuration. The pack filename does not select the model. Hy4-flash and
Hy4.1-flash share the `hy4flash` fixtures. Their community rows use separate directories.

The preset selects INT8 KV and leaves DFly2.1 on. For a separate comparison with the
default FP16 cache, run all three decode fixtures together in their standard order.
Draft state carries over between requests. The [two-fixture tuning runs](hy4-flash.md#dfly21-verification-time)
omit structured output, so their prose scores can differ.

```sh
bin/basalt-bench --model models/Hy4.1-flash-Q6_K.basalt --gpu 0,1 --gpu-mode peer \
    -t conv,struct,prose -p 16k,64k --spec 8 --seed 1 --logs hy41-fp16 -o json -- \
    --suffix-draft 0 --pool-workers 15 --peer-reserve-mib 768 --vram-reserve-mib 768 --kv fp16
```
