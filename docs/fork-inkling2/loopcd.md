# LoopCD state hand-off in Inkling-2-Mini

LoopCD contrasts an early core state (`h_b`) with the final core state (`h_R`). The core's
layers 6..17 run three times (`Geometry::loop_passes = 3`, read from `loop.count` in
`src/models/inkling2/pack.cpp:81` and turned into visits in `src/models/inkling2/pack.cpp:101`),
between prelude layers 0..5 and coda layers 18..23. This document numbers the three
executions **loop 1, loop 2, loop 3**; the code's `Visit::pass` field is zero-based and equals
0, 1, 2 for them respectively.

## Where each loop's result goes

The walk routes a core layer's output by what the next visit is
(`src/models/inkling2/walk.cpp:36-39`): to `BankOut` when the next visit is the loop's first
layer again, to `I18` when the next visit is layer 18.

| Loop | Code's `Visit::pass` | Last core visit | Destination of that visit's rows |
| --- | --- | --- | --- |
| 1 | 0 | layer 17 | `Buf::BankOut` |
| 2 | 1 | layer 17 | `Buf::BankOut` (overwrites loop 1's rows) |
| 3 | 2 | layer 17 | `Buf::I18` |

So when the coda's first step runs, `BankOut` holds **loop 2's** output, not loop 1's. The
loop controllers read `BankOut` as `s.bank[1]` on the two later iterations
(`src/models/inkling2/walk.cpp:31-34`); they blend the attention inputs, not the residual row,
so the table is the whole story for the residual. `I18` holds loop 3's output and is both the
coda's first input (`src/models/inkling2/walk.cpp:39`) and a finished block the head mixes
(`src/models/inkling2/walk.cpp:42-43,50-52`; `src/models/inkling2/session.cpp:2226-2234`).

## What LoopCD uses

`--loopcd-reference 1` (the default) is the paper's first-iteration reference: at the end of
loop 1, the session copies the layer-17 output rows into a dedicated row buffer
(`Scratch::lc_hb_`) before loop 2 overwrites `BankOut`
(`src/models/inkling2/session.cpp:2217-2219`). The prompt path keeps the same rows in
`Bufs::lc_hb` (`src/models/inkling2/prompt.cpp:67,655-656`). Both LoopCD variants use that
buffer as `h_b`.

`--loopcd-reference 2` selects today's `BankOut` behaviour: the state at the coda hand-off is
loop 2's output. It exists for an A/B against the first-loop reference; the paper expects it to
give much less guidance because later iterations have largely converged.

`h_R` is `Buf::I18` in both settings. For LoopCD-Hidden the axpy runs on `I18` at the coda
hand-off. For LoopCD-Logits the coda and head are replayed with the selected `h_b` in place of
`I18`, both as the coda's input and as the core block, and the two logits are combined.

## Paths

`visits_and_head` walks the visits in order (`src/models/inkling2/session.cpp:2164-2219`), so
the loop-1 copy, the loop-2 overwrite, the loop-3 hand-off and the coda all happen in one
captured window graph, for solo and batch windows. The layer split copies the kept loop-1 rows
to every card before the coda. The prompt path uses the same walk and role buffers
(`src/models/inkling2/prompt.cpp:443,621-657`) and guides only the final chunk's last row, the
row the first generated token follows.

## Gate checklist

- `off`: no kept-row copy, no reference pass, no cache copy, no device switch in the window.
- `hidden` without debug: the `I18` axpy only; no reference pass and no cache copy.
- `logits`, or any mode with debug: the reference coda layers run, each with one save before
  and one restore after it; the call's positions are put back when the pass ends.

## Cache copy semantics

`run_layer` saves and restores cells only when its caller passes the running lane's
`Scratch::ref_cache_` with the save flag set. The main pass passes null, so a window with the
switch off or hidden without debug issues no copy launch at all. One save covers every KV
head's row of a cell: all `kKvHeads` rows for K and for V, at 128 B per head for an FP8 ring
visit and 80 B for an NVFP4 full visit, plus that visit's K/V and attention/expert rings.
Scratch is allocated for the widest cell of the visits; the kernel takes the row width of the
visit it is copying. A visit without a ring leaves its ring scratch untouched. The reference
pass joins the drafter's side stream before shifting positions and restores them afterwards.
Device switches belong to the layer split's hand-offs, not to the one-card captured window.
