# Sharing Nano projections between unequal GPUs

Mistral 5 Nano can give the peer GPU part of a projection while the main GPU computes the rest. The
request still runs in [peer mode](../configuration/gpus.md#peer-mode). The engine keeps expert
routing intact. It does not divide model layers or require direct CUDA peer access.

## When it runs

Use one primary and one peer, one or two serving slots, and a model with the supported MXFP8
projection shapes. The first card in the GPU list remains the primary. To evaluate the opposite
order on your system, reverse the list and reload. The feature applies to one active decoder,
at widths of one to four rows. Larger windows and segmented batches keep their ordinary products.

Direct access in either direction, adapters, reproducible execution or insufficient space
leave projection sharing off. The helper needs cooperative launch and a kernel image included in
the build. A direct peer can already be polling on the second card while the cooperative
projection needs a resident grid.

The primary must run the full Nano model in this build. For an older helper use the
[existing peer build options](../configuration/gpus.md#an-older-peer-card). `PEER_ADA`
adds sm_89 to the helper products and `PEER_AMPERE` adds sm_86 and sm_80. The cluster
kernel that publishes the residual runs only on the primary. Enabling these options does
not extend the set of supported primary cards.

The engine limits the copied rows by both the configured peer reserve and the free space it sees
after expert placement. The default 600 MiB reserve leaves sharing off. At least 945 MiB makes
the first size eligible. From 1,192 MiB all sizes are eligible if there is that much room.
A larger reserve can displace experts and slow down the rest of the model. Check the expert count
and spill before comparing runs.

## Reading the plan

At load time the engine uses real projection weights and synthetic activations. It times a local
product and each eligible suffix including mapped transfers, rotating the weights and taking the
median of three samples. A shared product must beat the local reference by more than 3%.
For routed blocks it prefers a smaller suffix within 3% of the fastest candidate so the peer has
room to run experts too. Dense MLPs are timed separately. Their reduction tree fixes which
quarter can move to the helper. Before enabling a winning cut, the loader repeats the sample
and compares the last product byte for byte with the local result. A mismatch keeps that cut
local. This is a startup check on one input, not a guarantee about a whole conversation.

The log prints one `peer plan` line for each width tested. The `plain` and `routed` values
are counts of the 18,432 DeltaProduct output rows computed by the peer. Zero keeps that product
on the primary. The `dense` field is one when the peer takes a subtree of the dense MLP. `cap` is the maximum suffix that fits.
The loader also checks a lighter routed cut if one is available. Reloading repeats calibration.

## Adjusting during generation

For each width the engine times full replays with the experts running. The profiles are
the startup plan, a smaller routed share and local projections. A local projection still
allows experts on the peer. Each profile has its own graph key. An already captured graph
never changes the dimensions of its work.

After warmup, sample seven replays per eligible profile, reversing the order every round.
Changing the context bucket, residency or head path discards a partial sweep. Wait eight eligible
windows before trying again. Apply the margin to each candidate before choosing the fastest one.
A switch needs at least five wins and a median time improvement over 2% (5% for all local).
Normally only two profiles are timed. Include the third on the next sweep when the lighter
cut wins by over 5% or the local plan is already in use. The normal interval is 240 eligible
windows per width, shortened to 48 under pressure. No direct or capture call is timed.
If an event is still pending, the engine keeps running without waiting for it. If capture
runs out of memory the controller stops exploring that width.

The `peer window` log shows median milliseconds for each profile and the new allocation.
An unmeasured third profile initially reads zero. On later two-profile sweeps its entry
retains the last measured value. The selected share applies to subsequent full verification
windows. It does not change model weights, context size, expert count or the sampler.

These probes measure parts of the forward pass. Check full throughput with
`basalt-bench` on your own link. Compare the same pack, cache format,
speculation settings and expert placement. Measure each order separately and include startup time
for workloads that reload often.
