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
leave projection sharing off. The peer must support cooperative launch and have compute
capability 12.0. In particular a direct peer can already be
polling on the second card while the cooperative projection needs a resident grid.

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
The choices stay fixed through graph capture and inference. Reloading repeats calibration.

These probes measure parts of the forward pass. Check full throughput with
`basalt-bench` on your own link. Compare the same pack, cache format,
speculation settings and expert placement. Measure each order separately and include startup time
for workloads that reload often.
