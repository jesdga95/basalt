# Expert batch completion and cancellation

The expert execution scope separates a batch's completion from the model's GPU dispatch and weighted reduction.
GLM uses it for bounded decode windows and the small-window fallback. Wide prompt MMQ keeps its existing lifecycle.
No remote transport or distributed inference endpoint is installed by this boundary.

`ExpertCompletion` holds one active batch. `begin()` returns a nonzero, monotonically increasing ticket or zero
when another batch is active or the ticket space is exhausted. A ticket uses 61 bits and never wraps or repeats.
The ticket and status share one atomic word, preventing a stale completion from retiring a later batch. Acquire
reads of a terminal status observe the row writes published before its release operation.

The states are:

| State | Meaning |
| --- | --- |
| Idle | No batch has been accepted |
| Pending | Work may still use the borrowed buffers |
| CancelRequested | Cancellation won the race; work still needs draining |
| Succeeded | Backend writers have joined; outputs may be consumed in stream order |
| Failed | Backend reported an error after attempting to drain every participant |
| Cancelled | Writers and queued consumers have drained; outputs are discarded |

Success and cancellation compete atomically. Success is refused once cancellation has been requested. If a
request arrives after the normal writer join but before success publication, the execution scope performs the
consumer drain before publishing cancellation. Once success wins, cancellation for that ticket is refused.
Duplicate, stale, invalid and out-of-range completions leave the existing result intact.

`ExpertExecutionBackend::drain(cancel, error)` is the backend's lifetime boundary. It joins every writer, including
when another participant fails, and preserves the first error. When cancelled or failed it also quiesces queued
consumers before borrowed storage is reused. The call is idempotent because a publication race can require a
second call with cancellation requested. It does not forcibly interrupt CPU jobs or CUDA kernels.

`ExpertExecution` owns the accepted scope, not its buffers. Declare the batch, lookup, input/output storage and
backend before the scope so they outlive its destructor. After acceptance, the driver may submit work and call
`finish()`, `cancel()` or `fail(error)`. A failed submission retains its original error and publishes Failed after
draining; destruction cancels and drains an unfinished scope. The driver serializes submission,
finish and cancellation; another thread may request cancellation on the shared completion. A failed cleanup is
logged. CUDA context failures can prevent successful quiescence and remain fatal to that session.

The local backend joins the CPU's ready rows, outstanding file reads and their CPU rows, then the peer's rows and
activation readers. An empty peer plan still needs to stop borrowing its input. The main stream's completion word
is raised only after those joins, including on an error. Cancellation then drains peer streams, tier copy streams
and the main stream; raising the word first lets copies that depend on the sum make progress.

The successful path keeps the model's launch order, native activation quantization, routed-row mapping and
weighted reduction. It does not synchronize the main GPU consumer merely to publish success: that consumer
remains ordered on the model's stream. Cancellation does synchronize it before returning. Promotion still occurs
only after successful completion. The scope changes no expert precision or arithmetic.
