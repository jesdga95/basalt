# Mistral5 Split-Mode Optimizations Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.


**Goal:** Implement all eight split-mode advisor optimization workstreams with GPU prototypes, bitwise parity, quality evidence, and ABBA-gated integration.

**Architecture:** Use one graph cache per card/stage and per-hop transport rings without capturing cross-card synchronization. Reuse the generic stage0/stage1 driver for two-card micro-batching, with stage-scoped scratch and card-0 head state. Keep every optimization behind automatic capability and memory-plan guards; required model state is planned before optional buffers.

**Tech Stack:** C++/CUDA on Blackwell sm_120, CMake/Ninja, CTest, CUDA compute sanitizer, Nsight Systems, `basalt-bench`, and the Mistral5 quality suite.

**Spec:** `docs/superpowers/specs/2026-12-24-split-optimizations-design.md` (base revision `31d9088acc4bf08c4c5a1c3fe3fc5ed4aa0d9cf9`).


## Global Constraints

- Blackwell CUDA only; reuse existing model and core primitives where possible.
- One automatic fast path per topology/capability. P2P versus mapped-host selection is topology-driven, not a user setting.
- Cross-device work is never captured into one CUDA graph. Cross-card waits and records remain outside per-card graphs.
- `--diag-gpu-same` remains synchronous and serial.
- Automatic expert promotion remains disabled for reproducible requests.
- Exact-logit fallback and PDL ordering must remain intact. `pdl_state` and `pdl_count` are `thread_local`; use the generic worker-thread stage0/stage1 path, not an internal scheduler fallback.
- Every new or changed kernel needs parity and microbench evidence. Bitwise-neutral paths need greedy identity against the previous build.
- Performance comparisons use ABBA runs in one session, pinned expert placement, the same enforced power limit, and raw output or durable artifacts.
- Optional speedup buffers never cause automatic context, slot, KV-cache, prompt-chunk, or expert-residency shrink. Required state never shrinks. Shed in this exact order: **batch pipeline → prefill pipeline → optional transport buffers → optional fast paths**.
- All eight recommendations remain implementation scope. A change that fails parity or ABBA is not merged into the default path; report and defer a neutral or regressed recommendation.
- Each default-path commit builds. Scratch prototype commits are not performance claims and are not in the default path.
- Documentation stays within the repository’s 300-line limit.
- Keep `Session::batch_captured()` exactly `false`; split batch graphs are owned internally by `Session::batch_forward` and its stage hooks. Do not modify `include/basalt/model/batch_driver.hpp`.
- Defer split prefill `live` and `progress` callbacks to pass boundaries after the drain; check `stop` only between passes.
- Select P2P versus mapped-host independently for every adjacent hop and the return hop.
- Sector packing retains the single-slot, drafter-present, and all-resident gates.
- Two-card micro-batching only; more than two cards retain serial execution.
- No new backend, user flag, environment variable, or user-selected alternative kernel. Test-only C++ hooks do not change `data/flags.toml` or the public serving protocol.
- No push or PR publication without separate user approval. Do not amend commits.
- Raw benchmark, profile, quality, and review artifacts stay outside the repository unless they are durable reviewed artifacts.
- **Enforcement:** every direct Basalt executable, every `basalt-bench` invocation, and every indirect launcher (`ctest`, `nsys`, `compute-sanitizer`, or a quality script that starts Basalt) must use the exact D/B wrappers below. No bare Basalt, test-executable, or benchmark command is allowed.

### Verification setup and command conventions

All commands are Bash. D and B are **subshell** functions so the EXIT trap restarts llama-swap after each foreground command, including each ABBA arm.

```bash
BUILD=build-mistral5
OUT=/tmp/basalt-split-opt-evidence
TINY_PACK="$OUT/mistral5_tiny.basalt"
PACK=/absolute/path/to/real/Mistral5.basalt
FIXTURES=/absolute/path/to/data/bench/mistral5
QUALITY_REF=/absolute/path/to/ref.safetensors
BASE_BENCH=/absolute/base/bin/basalt-bench
CAND_BENCH=/absolute/candidate/bin/basalt-bench
BASE_BIN=/absolute/base/bin/basalt
CAND_BIN=/absolute/candidate/bin/basalt
EXPERT_CACHE=<proven-identical-placement>

mkdir -p "$OUT"
python3 tools/convert/mistral5_tiny_pack.py "$TINY_PACK"
export BASALT_MISTRAL5_PACK="$TINY_PACK"

D() (
  sudo systemctl stop llama-swap && trap 'sudo systemctl start llama-swap' EXIT && "$@"
)
B() (
  sudo -n systemctl stop llama-swap && trap 'sudo -n systemctl start llama-swap' EXIT && "$@"
)
T() { D ctest --test-dir "$BUILD" --output-on-failure "$@"; }
exe() { find "$BUILD" -type f -name "$1" -print -quit; }

BASE_TARGETS=(model_mistral5 mistral5_split_gpu_test mistral5_tp2_parity
  mistral5_kernels_parity elementwise_parity mx_vhead_parity
  batch_check_test split_pipe_teardown_order_test)
FINAL_TARGETS=("${BASE_TARGETS[@]}" mistral5_split_test mistral5_memory_plan_test
  mistral5_pass_plan_test mistral5_residency_test mistral5_experts_learn_test
  mistral5_session_helpers_test expert_tier_test program_header_tests basalt-bench)
CPU_RE='^(mistral5_split_test|mistral5_memory_plan_test|mistral5_pass_plan_test|mistral5_residency_test|mistral5_experts_learn_test|mistral5_session_helpers_test|batch_check_test|program_header_tests|split_pipe_teardown_order_test|model_layering)$'
GPU_RE='^(mistral5_split_gpu_test|mistral5_kernels_parity|elementwise_parity|mx_vhead_2048_parity|mx_vhead_3072_parity|mx_vhead_4096_parity|expert_tier_test)$'

```

`D`/`B`/`T`/`exe` are notation only. Expand each to the literal stop/trap/command chain and replace `$(exe ...)` with the resolved absolute path before execution; do not rely on custom shell functions or command substitution under the runtime enforcement.

```sh
sudo systemctl stop llama-swap && trap 'sudo systemctl start llama-swap' EXIT && <basalt-command>
```

The benchmark form is exactly:

```sh
sudo -n systemctl stop llama-swap && trap 'sudo -n systemctl start llama-swap' EXIT && <benchmark-command>
```

`abba_case` defaults its tag to the case name and optionally selects `frozen` or `auto` placement handling:

```bash
abba_case() {
    local name=$1
    local tag="${2:-$name}"
    local placement=${3:-frozen}
    local select=(-t conv,struct,prose) slots=1 spec=0
    case "$name" in
        single) ;;
        spec) spec=4 ;;
        multi) slots=2 ;;
        prefill) select=(-p 16384,65536) ;;
        *) return 2 ;;
    esac
    local engine=(--kv int8 --max-context 65536 --max-running "$slots" --spec "$spec")
    if [[ $placement == frozen ]]; then
        engine+=(--diag-tier-frozen --expert-cache "$EXPERT_CACHE")
    elif [[ $placement != auto ]]; then
        return 2
    fi
    mkdir -p "$OUT/$tag"
    local arm bin
    for arm in A1 B1 B2 A2; do
        if [[ $arm == A* ]]; then bin=$BASE_BENCH; else bin=$CAND_BENCH; fi
        B "$bin" --model "$PACK" --fixtures "$FIXTURES" --gpu 0,1 --gpu-mode split \
            --power-label 176 -o json --logs "$OUT/$tag/$arm" \
            "${select[@]}" -- "${engine[@]}" >"$OUT/$tag/$arm.json" || return 1
    done
}
```

Frozen ABBA requires a proven identical `EXPERT_CACHE`. `auto` mode is reserved for automatic-copies testing and requires identical startup placement records in all four arms. In either mode, inspect the four JSON/log artifacts for A,B,B,A order, actual 176 W enforced power, identical placement, and llama-swap restart after every arm. A zero exit status alone is not evidence.

Every `test_*` function named below is a **new** function in the named existing custom test executable. CTest runs the registered executable/test name shown in the command, not the function name.

## Review Focus

- **Partial P2P mesh and return-hop fallback:** Task 4 `test_split_hop_policy_partial_mesh` and `test_split_mixed_hop_gpu_parity` must prove independent forward/return policy and bitwise output.
- **Graph-key omissions, cache ownership, and accidental cross-device capture:** Task 6 `test_graph_prototype_per_card_capture`, Task 7 `test_split_decode_graph_key_fields`/`test_split_graph_cache_ownership`, Task 8 `test_split_decode_graph_replay`, and Task 9 `test_split_batch_internal_graph_gate` must cover every scalar key field, per-card/per-stage ownership, stale-bucket eviction, and capture boundaries.
- **Optional buffers causing VRAM-driven shrink or priority inversion:** Task 2 `test_optional_plan_preserves_required_state` and `test_optional_plan_sheds_in_priority_order` must compare required state and prove the exact shedding order at individual and cumulative thresholds.
- **Stop/error with several prefill chunks in flight:** Task 16 `test_split_pass_callbacks_stop_drain` must prove pass-boundary callbacks, no partial-pass commit, and complete error draining.
- **Two-thread batch scratch/head/transport/PDL races:** Task 17 `test_microbatch_prototype_stage_isolation` and `test_microbatch_stage_isolation_and_eligibility` must cover two disjoint overlapping groups, stage scratch, segment tables, logits, picks, row tables, transport/events, card-0 head Work/stream, graph caches, and thread-local PDL state.
## Assumptions

1. The advisor report itself is not in the repository. The eight workstreams below are the spec’s R1–R8 recommendations; the Coverage Map preserves every atomic item.
2. `$PACK`, `$FIXTURES`, `$QUALITY_REF`, `$BASE_BENCH`, `$CAND_BENCH`, and a proven identical `EXPERT_CACHE` are external inputs. Missing inputs make the affected evidence **unverified**, never passing. `tools/convert/mistral5_tiny_pack.py` can generate a synthetic pack for mechanics tests, but it does not prove release-geometry fast paths or model quality.
3. The optional-plan rule starts with every optional group enabled and sheds groups in the exact order batch pipeline → prefill pipeline → optional transport buffers → optional fast paths until the plan fits. Required state is never reduced; groups are not admitted out of shed order.
4. “Cross-device work is never captured into one CUDA graph” means no graph spans cards. A source-stream P2P node is captured only if the Task 6 prototype proves that CUDA accepts it as that card’s sole copy-out node; otherwise use the direct/nocapture path. Cross-card waits and records always remain outside capture.
5. Every declaration marked **proposed** below is new, not an existing interface. Tasks 6, 15, and 17 must prove the risky graph, prefill, and microbatch interfaces before production integration; otherwise retain the serial path and report the affected recommendation deferred or unverified.
6. Use the documented basalt-bench --quality path directly for both quality arms; no temporary engine wrappers or quality-tool changes are needed. Quality remains forced and never drafts.
7. The quality/score path is forced and never drafts (`src/program/serve/session_request.cpp:200`). Do not add `--fixtures`, `--spec`, `-t`, or `-p` to quality commands.
8. Docker verification is unavailable. Configurations that cannot be runtime-tested are reported as unverified. The 176 W benchmark label is not proof of the enforced power limit; verify it through NVML or mark ABBA unverified.


### File Responsibilities

- `src/models/mistral5/split_graph.hpp`: shared transport and graph key/cache/set declarations. It must not include `split_run.hpp` or `session_internal.hpp`; those files may include it.
- `src/models/mistral5/split_run.hpp/.cpp`: serial/prefill transport rings, per-chunk events, allocation/destruction, and serial `sync_all()`.
- `src/models/mistral5/session_internal.hpp`, `session_forward.cpp`, `session_batch.cpp`, `session.cpp`, `session_state.cpp`: graph ownership, exact logits, batch stages, context lifetime, and drained-state boundaries.
- `src/models/mistral5/split_plan.hpp/.cpp`, `model.hpp/.cpp`, `model_tier.cpp`: required/optional memory planning and fast-path allocation.
- `src/models/mistral5/prompt.hpp/.cpp`, `pass_plan.hpp`, `session_prompt.cpp`: prefill pass planning, buffers, scheduling, and callbacks.
- `src/models/mistral5/experts.hpp/.cpp`, `decode_copies.hpp`, `residency.hpp`, `include/basalt/core/expert_tier.hpp`, `src/core/expert_tier_ram.cpp`: expert finalization, per-card copies, and sector packing.
- `include/basalt/kernels/elementwise.hpp`, `src/kernels/cuda/elementwise.cu`, `tests/kernels/elementwise_parity.cpp`: capturable peer copy and its parity/microbench.
- `src/models/mistral5/mistral5.cmake` and the test files named in the tasks: existing targets plus the temporary prototype target.

### Shared Interfaces

#### Verified existing interfaces used by this plan

- `kRows = 16`, `kBatchCap = 128`, `kStreams = 3`, `kSoloRows = 32`, and `kPassChunks = 3`.
- `Session::forward(..., int vhead = 0)` already exists. `Session::split_forward` currently has no `vhead` parameter; Task 10 appends it.
- Existing `Session::body_range` ends with `int vhead = 0, int64_t prompt_end = 0, const std::function<void(size_t)>& progress = {}`. Task 17 appends a defaulted context parameter without breaking existing callers.
- `basalt::kernels::copy_from_mapped(float* dst, const float* src, int64_t n, void* stream)` requires `n % 4 == 0` and 16-byte-aligned pointers.
- `core::CapturedGraph` is move-only and provides `begin(void*, std::string&)`, `end(void*, std::string&, Priority)`, and `launch(void*, std::string&) const`. It does not expose graph-node types; the prototype needs a capture observer for boundary tests.
- Existing `DecodePlan::build(bytes, pad, room, locate)`, `DecodeCopies::enable(bytes)`, and `ExpertTier::init_mxfp4_sectors(int, std::string&)` remain compatibility entry points.
- Existing `TierExperts::issue_copies()`, `end_window(int, cudaStream_t)`, `abort_window(cudaStream_t)`, and `settle_rows(int, int)` remain compatibility entry points.
- Existing stage hooks have exactly the signatures listed in Task 17; they are virtual defaults, not Mistral5 implementations today.

#### Proposed transport and graph declarations

All declarations in this block are in `basalt::models::mistral5` except `copy_peer`, which is in `basalt::kernels`.

```cpp
enum class SplitHopTransport { kLegacyMapped, kAsyncMapped, kPeer };

struct SplitHop {
    SplitHopTransport transport = SplitHopTransport::kLegacyMapped;
    float* src_dev[2] = {};
    float* dst_dev[2] = {};
    float* pinned[2] = {};
    cudaEvent_t ready[2] = {};
    cudaEvent_t consumed[2] = {};
    int slot = 0;
    uint64_t bytes = 0;
};

SplitHopTransport split_hop_transport(int src_dev, int dst_dev, bool same,
                                      bool src_peer, bool dst_peer);
uint64_t split_hop_bytes(int rows, int n_embd, SplitHopTransport transport);

namespace basalt::kernels {
void copy_peer(float* dst, const float* src, int64_t n, void* stream);
}

struct SplitGraphKey {
    std::vector<uint64_t> fields;
    std::vector<int64_t> bucket;
    bool operator<(const SplitGraphKey& other) const;
    bool operator==(const SplitGraphKey& other) const;
};

struct SplitGraphSet {
    core::CapturedGraph body;
    std::optional<core::CapturedGraph> finish_head; // card 0 only
};

class SplitGraphCache {
public:
    SplitGraphSet* find(const SplitGraphKey& key);
    SplitGraphSet& insert(SplitGraphKey key, SplitGraphSet&& graphs);
    bool direct(const SplitGraphKey& key) const;
    bool nocapture(const SplitGraphKey& key) const;
    void mark_direct(const SplitGraphKey& key);
    void mark_nocapture(const SplitGraphKey& key);
    size_t evict_bucket(const std::vector<int64_t>& keep_bucket);
    void clear();
    size_t size() const;
};

SplitGraphKey split_decode_graph_key(
    int card, int64_t keys, bool all_on_card, bool off_card,
    int head, int rows, int vhead, bool adapted,
    SplitHopTransport copy_out);

struct SplitBatchGraphInput {
    int card = 0;
    std::vector<uint64_t> session_ids;
    std::vector<int> row0, rows, heads, adapters;
    std::vector<int64_t> positions, keys;
    bool all_on_card = false, off_card = false;
    int total_rows = 0;
    SplitHopTransport copy_out = SplitHopTransport::kLegacyMapped;
};
SplitGraphKey split_batch_graph_key(const SplitBatchGraphInput& input);
```

`split_decode_graph_key` has no whole-ring residency or hop vectors and no `finish_head` field: a card-0 set owns both its body and optional finish-head graph. Decode `bucket` is `{keys}`; batch `bucket` is the ordered segment-key list. The scalar `copy_out` policy is required because capture behavior differs by transport mode.

Ownership is exact:

- `Session::split_decode_graphs_` and `Session::split_serial_batch_graphs_` are `std::vector<std::unique_ptr<SplitGraphCache>>`, one cache per card.
- Each microbatch `BatchStageContext::graphs` is the same per-card container, owned by that stage context. No cache is shared between decode, serial batch, stage 0, and stage 1.
- A nonzero card’s `finish_head` is empty. For a stage-1 card-0 head-only entry, store the `body_range(..., finish_head=true)` graph in `body` and leave `finish_head` empty; never capture an empty graph.
- Reuse the existing `kSlotWindowGraphBytes` reservation for graph objects; do not count it twice in the optional planner.

For a hop of `B = rows * kStreams * n_embd * sizeof(float)` bytes, `kPeer` and `kAsyncMapped` use `4*B` device bytes per hop; `kAsyncMapped` additionally uses `2*B` pinned host bytes. `kLegacyMapped` retains the existing mapped-pinned storage. `split_hop_bytes` returns the additional device bytes (`4*B` for peer/async, zero for legacy). Serial `window_hops`/`prompt_hops` have one entry per card, with index `cards-1` as the return hop. Microbatch stage contexts own their own `hops` and `done` events instead of sharing serial ring state.

A slot is reused only after its `consumed` event. The destination waits on `ready`; the source waits on `consumed` before reusing that slot. `copy_peer` is a `float4` kernel launched on the source card’s stream with the same alignment/count preconditions as `copy_from_mapped`.

#### Proposed optional planner

```cpp
struct SplitOptionalCardPlan {
    uint64_t vhead_proxy = 0, vhead_scratch = 0;
    uint64_t window_transport = 0, prompt_transport = 0;
    uint64_t batch_scratch = 0, prefill_pass_bytes = 0;
};

struct SplitOptionalPlan {
    std::vector<SplitOptionalCardPlan> cards;
    int prompt_rows = 0;
    int prefill_pass_count = 1;
    bool batch_pipeline = false;
    bool prefill_pipeline = false;
    bool sector_packing = false;
    bool automatic_copies = false;
};

SplitPlan split_spec_required_of(
    const Pack& pack, const Geometry& g, const model::LoadRequest& flags, KvFmt kv, int64_t ctx,
    int slots, int batch_rows, bool mtp, const std::vector<uint64_t>& free_per_card,
    const std::vector<model::GpuCards::Card>& cards, bool diag_same, int reserve_mib,
    uint64_t adapter_dense = 0);

SplitOptionalPlan split_optional_plan_of(
    const SplitPlan& required,
    const Pack& pack, const Geometry& g, const model::LoadRequest& flags, KvFmt kv, int64_t ctx,
    int slots, int batch_rows, bool mtp, const std::vector<uint64_t>& free_per_card,
    const std::vector<model::GpuCards::Card>& cards, bool diag_same, int reserve_mib,
    uint64_t adapter_dense = 0);
```

`split_spec_required_of` has exactly the parameter list of the existing `split_spec_of` in `split_plan.hpp`; the existing `split_spec_of` remains a compatibility wrapper. `Mistral5Model` stores the returned plan in `split_optional_` and never mutates the required `SplitPlan`.

The optional groups are atomic resource bundles. Start with all groups enabled and shed in this exact order until the plan fits:
1. Batch pipeline: stage-1 scratch, card-0 head Work/stream, and batch transport/events/caches.
2. Prefill pipeline: pass buffers/events and prompt transport.
3. Remaining optional window transport buffers.
4. Optional fast paths in order: `mx_vhead`, MXFP4 sector packing, automatic copies.

#### Proposed microbatch stage context

Hoist the existing four-field `Session::Seg` to namespace-level `BatchStageSeg` with the same fields and alias `using Seg = BatchStageSeg` inside `Session`; this preserves layout and existing source references. Define the following namespace-level context:

```cpp
struct BatchStageContext {
    BatchScratch* scratch = nullptr;             // stage 0: existing m_.batch()
    std::unique_ptr<BatchScratch> owned_scratch; // stage 1 only
    std::vector<BatchStageSeg> segs;
    bool any_head = false, adapted = false;
    PromptPath* prompt = nullptr;
    int layer = -1, adapt_card = -1;
    cudaStream_t stream = nullptr, side = nullptr;
    cudaEvent_t fork_ev = nullptr, join_ev = nullptr;
    void* vhead_scratch = nullptr;
    std::vector<SplitHop> hops;                  // [card], return at cards-1
    std::vector<cudaEvent_t> done;               // [card]
    cudaStream_t head = nullptr;                 // stage-1 card-0 head only
    cudaEvent_t head_done = nullptr;
    std::vector<std::unique_ptr<SplitGraphCache>> graphs; // [card]
    bool sync_all() const;
};
```

`Session` owns `std::array<std::unique_ptr<BatchStageContext>, 2> batch_stage_ctx_` and `static thread_local BatchStageContext* tls_batch_ctx`. `body_range` gains a final `BatchStageContext* ctx = nullptr` after `progress`. A RAII scope installs the context only for that thread. `batch_shared()` remains bound to the original `m_.batch().shared` for driver identity/readiness; stage scratch’s own `BatchShared` is not used for driver identity. Do not add scalar `SplitShared::Card::head`/`head_done`: they would be shared across stages. The stage context owns its head stream/event and transport state.

### Coverage Map

| Spec scope | Owning tasks |
|---|---|
| R1: decode and speculative-verify per-card graphs | 6, 7, 8 |
| R2: internal split batch graphs with `batch_captured()==false` | 6, 7, 9 |
| R3: per-hop P2P and return-hop selection | 3, 4 |
| R4: asynchronous non-P2P prefill staging | 3, 5 |
| R5a: split `mx_vhead` and exact-logit fallback | 10 |
| R5b: MXFP4 sector packing | 11 |
| R5c: automatic decode copies and split lendable accounting | 12 |
| R6a: eligible GDP+MoE `moe_finish` overlap | 13 |
| R6b: nonblocking expert finalization | 14 |
| R7: multi-chunk prefill pipeline and deferred callbacks | 15, 16 |
| R8: two-card generic micro-batch pipeline | 17 |
| Baseline and risky-path prototypes | 1, 2, 3, 6, 15, 17 |
| Final parity, quality, ABBA, profiles, and review | 18 |

### Tasks

**Landing rule for every task:** after its verification and any required ABBA gate, commit only the files listed for that task with the stated message. Do not amend. Prototype commits are scratch-only and do not enable the default path.

### Task 1: Record the unmodified GPU baseline

**Files:**
- Modify: `tests/models/mistral5/split_gpu_test.cpp`

**Targets:** `BASE_TARGETS`

- [ ] **1.1 Add baseline capture**

  Add `test_split_baseline_matrix` and test-only `--greedy-dump FILE` handling to `main`/`resolve_pack` in `tests/models/mistral5/split_gpu_test.cpp`. The parser must not treat the flag as a pack path. For decode, speculative-verify, two-slot batch, and 352-row chunked-prompt cases, run twice and assert identical greedy picks, logits hashes, and running-state hashes. Include `--diag-gpu-same` and assert serial behavior. The dump contains picks, logits hashes, and running-state hashes for all four cases.

- [ ] **1.2 Build and run the baseline**

  Configure and build the baseline with `cmake -S . -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=mistral5 -DBUILD_TESTING=ON` followed by `cmake --build "$BUILD" --target "${BASE_TARGETS[@]}"`. With `BASALT_MISTRAL5_PACK="$PACK"`, run `T -R '^mistral5_split_gpu_test$'`; expected exit 0 and no required case skipped. Then run:

  ```bash
  D "$(exe mistral5_split_gpu_test)" "$PACK" --greedy-dump "$OUT/baseline/greedy.txt"
  D nsys profile --output="$OUT/baseline/split" "$(exe mistral5_split_gpu_test)" "$PACK"
  ```

  Expected: nonempty dump and `$OUT/baseline/split.nsys-rep`. If `$PACK` is unavailable, mark the real-model baseline unverified; the tiny pack is only a mechanics fallback.

- [ ] **1.3 Commit the baseline harness**

  Commit `tests/models/mistral5/split_gpu_test.cpp` with `test: record mistral5 split baseline`.

### Task 2: Plan optional storage without shrinking required state

**Files:**
- Modify: `src/models/mistral5/split_plan.hpp`, `src/models/mistral5/split_plan.cpp`, `src/models/mistral5/model.hpp`, `src/models/mistral5/model.cpp`
- Test: `src/models/mistral5/split_test.cpp`, `tests/models/mistral5/memory_plan_test.cpp`

**Targets:** `mistral5_split_test mistral5_memory_plan_test`

- [ ] **2.1 Write required-state and priority tests**

  Add `test_optional_plan_preserves_required_state` and `test_optional_plan_sheds_in_priority_order` to `src/models/mistral5/split_test.cpp`, and `test_prefill_reserve_matches_existing` to `tests/models/mistral5/memory_plan_test.cpp`.

  At free-VRAM values above, at, and below each individual and cumulative optional threshold, assert identical `required.spec.fixed`, `required.spec.layer`, `required.room`, context, slots, `state_slots`, `verify_rows`, prompt rows, KV bytes, and expert residency with optional features on and off. Assert `B(rows) = rows * 3 * n_embd * sizeof(float)` and prompt storage uses actual planned rows. Assert the exact shed order: start with all groups enabled and disable batch, then prefill, then transport, then fast paths until the plan fits; required state remains identical. Assert `reserve_bytes_for_rows(..., pass_count=1)` equals the existing one-chunk reservation and larger counts equal the existing single-card multi-chunk reservation; do not assume the old unverified `buffer_bytes + kMargin` formula.

- [ ] **2.2 Verify the tests fail**

  Run `cmake --build "$BUILD" --target mistral5_split_test mistral5_memory_plan_test`, then `T -R '^(mistral5_split_test|mistral5_memory_plan_test)$'`. Expected: FAIL because `split_spec_required_of`/`split_optional_plan_of` is undefined.

- [ ] **2.3 Implement the shed-until-fit planner**

  Extract the required calculations from `split_spec_of` into `split_spec_required_of` without changing existing callers. In `Mistral5Model::shared_init`, compute the required plan first, then start with all optional groups enabled and shed in the exact order batch pipeline → prefill pipeline → optional transport buffers → optional fast paths until the plan fits. Each group’s byte bundle includes all dependent scratch, head, transport, event, and Work-subset storage. Never reduce required rows, context, slots, KV, or resident experts. Store the result in `split_optional_`.

- [ ] **2.4 Verify and commit**

  Rebuild and rerun the two targets; expected PASS. Commit the listed files with `plan: preserve mistral5 required state and optional priority`.

### Task 3: Prototype transport rings and async staging

**Files:**
- Create: `src/models/mistral5/split_graph.hpp`, `src/models/mistral5/split_prototype.hpp`, `src/models/mistral5/split_prototype.cpp`, `tests/models/mistral5/split_prototype_gpu_test.cpp`
- Modify: `src/models/mistral5/split_run.hpp`, `src/models/mistral5/split_run.cpp`, `src/models/mistral5/mistral5.cmake`, `include/basalt/kernels/elementwise.hpp`, `src/kernels/cuda/elementwise.cu`, `tests/kernels/elementwise_parity.cpp`

**Targets:** new `mistral5_split_prototype_gpu_test`, existing `elementwise_parity`

**Proposed interface:**

```cpp
bool split_prototype::transport_ring_probe(
    int src_dev, int dst_dev, int rows, int n_embd, bool peer, std::string& err);
```

- [ ] **3.1 Write prototype tests**

  Add `test_transport_ring_probe` to the prototype GPU test and `test_copy_peer_parity_and_bench` to `tests/kernels/elementwise_parity.cpp`. For rows 16 and 352 in peer and mapped modes, assert bitwise equality with a synchronous reference and event order `source copy → ready → destination wait → consumed → slot reuse`. Use a test-only CUDA-call observer to assert zero `cudaStreamSynchronize` calls inside the slice loop. Add `--bench` to the elementwise parser; its current parser accepts only `--selftest`.

  In `src/models/mistral5/mistral5.cmake`, add and register `mistral5_split_prototype_gpu_test` with the same model/runtime link libraries and tiny-pack source definition as `mistral5_split_gpu_test`, including `SKIP_RETURN_CODE 77`.

- [ ] **3.2 Verify the prototype fails**

  Build `mistral5_split_prototype_gpu_test elementwise_parity`, then run `T -R '^(mistral5_split_prototype_gpu_test|elementwise_parity)$'`. Expected: FAIL because `transport_ring_probe`/`copy_peer` is undefined.

- [ ] **3.3 Implement the prototype**

  Create `split_graph.hpp` with the transport declarations above; include it from `split_run.hpp` without creating an include cycle. Implement `basalt::kernels::copy_peer` as the capturable `float4` kernel and `transport_ring_probe` with two source/destination slots, per-slot events, and pinned double buffers for mapped mode. Use source-stream P2P or D2H, destination-stream wait/H2D, and `consumed` backpressure. Do not call `cudaStreamSynchronize` per slice.

- [ ] **3.4 Verify and commit the prototype**

  Run `T -R '^(mistral5_split_prototype_gpu_test|elementwise_parity)$'` and `D "$(exe elementwise_parity)" --selftest --bench`. Expected: PASS, bitwise output, and a microbench line with µs/call and GB/s. Commit the prototype files with `prototype: mistral5 split transport rings`.

### Task 4: Integrate per-hop P2P transport (R3)

**Files:**
- Modify: `src/models/mistral5/split_run.hpp`, `src/models/mistral5/split_run.cpp`, `src/models/mistral5/session_forward.cpp`, `src/models/mistral5/session_batch.cpp`, `src/models/mistral5/session_prompt.cpp`, `src/models/mistral5/split_plan.cpp`
- Test: `src/models/mistral5/split_test.cpp`, `tests/models/mistral5/split_gpu_test.cpp`, `tests/kernels/elementwise_parity.cpp`

**Targets:** `mistral5_split_test mistral5_split_gpu_test elementwise_parity`

- [ ] **4.1 Write partial-mesh tests**

  Add `test_split_hop_policy_partial_mesh` to `src/models/mistral5/split_test.cpp` and `test_split_mixed_hop_gpu_parity` to `tests/models/mistral5/split_gpu_test.cpp`. Use a three-card matrix where 0→1 and 1→0 are verified, 1→2 is not verified, 2→1 is verified, and return 2→0 is not verified. Assert independent policy for forward hops and return `hops[cards-1]`; mapped fallback occurs only where an ordered probe fails. Assert actual-row byte accounting for prompt hops rather than `window_rows()` accounting.

- [ ] **4.2 Verify failure**

  Build and run `T -R '^mistral5_split_test$'`. Expected: FAIL because per-hop policy is not implemented.

- [ ] **4.3 Integrate per-hop selection**

  In `SplitShared::init`, call `core::can_access_peer(src,dst)` and `core::can_access_peer(dst,src)` once per ordered pair. Use `kPeer` only when both probes succeed and optional storage fits; otherwise use `kAsyncMapped` or the existing `kLegacyMapped` fallback according to Task 2. Replace decode/batch `copy_from_mapped` hand-offs and the `copy_streams` lambda in `Session::prefill_step_split` with source-stream `copy_peer` plus `ready`/`consumed` events. Keep cross-card waits and records outside graph capture and keep `--diag-gpu-same` serial.

- [ ] **4.4 Verify, run ABBA, and commit**

  Build and run `T -R '^(mistral5_split_test|mistral5_split_gpu_test|elementwise_parity)$'`; expected PASS for forced peer, forced mapped, mixed three-card where available, decode, speculative verify, batch, and chunked prompt. Run `abba_case single`, `abba_case spec`, and `abba_case multi`. Commit only on parity and improvement with `perf: use per-hop mistral5 P2P transport`; otherwise defer.

### Task 5: Integrate asynchronous non-P2P prefill staging (R4)

**Files:**
- Modify: `src/models/mistral5/split_run.hpp`, `src/models/mistral5/split_run.cpp`, `src/models/mistral5/session_prompt.cpp`, `src/models/mistral5/split_plan.cpp`
- Test: `tests/models/mistral5/split_gpu_test.cpp`, `src/models/mistral5/split_test.cpp`

**Targets:** `mistral5_split_gpu_test`

**Proposed interface:**

```cpp
bool SplitShared::copy_host_async(
    SplitHop& hop, float* dst, int dst_dev, const float* src, int src_dev,
    cudaStream_t src_stream, int rows, int slice,
    cudaStream_t dst_stream, std::string& err);
```

- [ ] **5.1 Write the no-host-sync test**

  Add `test_split_async_host_bounce_events` to `tests/models/mistral5/split_gpu_test.cpp`. Use a 352-row prompt for parity and a separate 4096-row prompt with 16-row slices for the 256-slice case; do not claim that 352 rows produces 256 slices. Assert bitwise parity, zero `cudaStreamSynchronize` calls in `copy_host_async` using the prototype observer, and complete source/destination draining after an injected event/copy failure.

- [ ] **5.2 Verify failure**

  Build and run `T -R '^mistral5_split_gpu_test$'`. Expected: FAIL because `copy_host_async` is undefined.

- [ ] **5.3 Implement async D2H/H2D staging**

  Replace the `host_bounce` lambda in `Session::prefill_step_split` with `copy_host_async`. For each slice, enqueue source D2H into `pinned[slot]`, record `ready[slot]` on `src_stream`, wait on `dst_stream`, enqueue H2D into `dst_dev[slot]` and then destination Work, and record `consumed[slot]`. Before reusing a slot, wait for its prior `consumed` event on `src_stream`. On error, drain every enqueued source and destination stream and preserve the first error.

- [ ] **5.4 Verify, run ABBA, and commit**

  Run `T -R '^mistral5_split_gpu_test$'` and `D nsys profile --output="$OUT/async-prefill" "$(exe mistral5_split_gpu_test)" "$TINY_PACK"`. Expected: PASS and no per-slice host synchronize in the profile. Run `abba_case prefill`; commit only on improvement with `perf: async mistral5 non-P2P prefill staging`, otherwise defer.

### Task 6: Prototype per-card graph capture

**Files:**
- Modify: `src/models/mistral5/split_graph.hpp`, `src/models/mistral5/split_prototype.hpp`, `src/models/mistral5/split_prototype.cpp`, `src/models/mistral5/session_internal.hpp`, `src/models/mistral5/session_forward.cpp`, `src/models/mistral5/session_batch.cpp`, `src/models/mistral5/split_run.hpp`, `src/models/mistral5/split_run.cpp`
- Test: `tests/models/mistral5/split_prototype_gpu_test.cpp`

**Targets:** `mistral5_split_prototype_gpu_test`

**Proposed interfaces:**

```cpp
bool Session::split_forward_prototype(
    const int32_t* tokens, int rows, int64_t pos0, int head,
    const float* embeds, std::string& err);
bool Session::batch_forward_prototype(const model::BatchView& v, std::string& err);
void SplitShared::set_prototype_mode(bool);
bool SplitShared::prototype_mode() const;
```

Add `Session::split_decode_graphs_` and `Session::split_serial_batch_graphs_` as the per-card `std::vector<std::unique_ptr<SplitGraphCache>>` declared above.

- [ ] **6.1 Write the graph prototype test**

  Add `test_graph_prototype_per_card_capture` to `tests/models/mistral5/split_prototype_gpu_test.cpp`. Enable prototype mode and run decode, speculative verify, and batch twice. Assert bitwise equality with direct execution, one valid body graph per card, a card-0 `finish_head` only where the two card-0 calls require it, and empty `finish_head` on other cards. Use a new capture observer in `split_prototype.cpp` to record waits/records during `CapturedGraph::begin`/`end`; assert no destination wait or cross-card event record is captured. Do not claim that `CapturedGraph` itself exposes node types.

- [ ] **6.2 Verify failure**

  Build and run `T -R '^mistral5_split_prototype_gpu_test$'`. Expected: FAIL because the prototype forward methods are undefined.

- [ ] **6.3 Implement per-card capture**

  Implement the prototype methods using `core::CapturedGraph::begin`, `end(..., Priority::Captured)`, and `launch`. Capture only work launched on that card’s stream: optional in-card input copy, `body_range`, and local copy-out. Use a separate card-0 body and finish-head graph in the same `SplitGraphSet`. Keep P2P copy-out outside capture unless the observer proves the source-stream peer node is capturable as that card’s sole copy-out node. Never capture another card’s wait/record. Match the existing single-card direct/nocapture policy on capture failure or `cudaErrorMemoryAllocation`.

- [ ] **6.4 Verify and commit the prototype**

  Run `T -R '^mistral5_split_prototype_gpu_test$'` and `D nsys profile --output="$OUT/graph-prototype" "$(exe mistral5_split_prototype_gpu_test)" "$TINY_PACK"`. Expected: PASS and per-card replay in the profile. Commit the prototype with `prototype: per-card mistral5 split graphs`.

### Task 7: Define complete split graph keys and cache eviction

**Files:**
- Modify: `src/models/mistral5/split_graph.hpp`, `src/models/mistral5/session_internal.hpp`, `src/models/mistral5/session_state.cpp`, `src/models/mistral5/split_run.hpp`, `src/models/mistral5/split_run.cpp`
- Test: `src/models/mistral5/residency_test.cpp`

**Targets:** `mistral5_residency_test`

- [ ] **7.1 Write key and ownership tests**

  Add `test_split_decode_graph_key_fields`, `test_split_batch_graph_key_fields`, and `test_split_graph_cache_ownership` to `src/models/mistral5/residency_test.cpp`.

  Starting from one decode key, mutate `card`, `keys`, `all_on_card`, `off_card`, `head`, `rows`, `vhead`, `adapted`, and scalar `copy_out`; assert inequality for every mutation and equality for identical input. Assert `bucket == {keys}`. For batch, mutate card, session IDs, row ranges, positions, keys, heads, adapters, total rows, that card’s residency booleans, and `copy_out`; assert the ordered segment-key bucket. Assert caches for different cards/stages are distinct and card 0 alone may hold `finish_head`.

- [ ] **7.2 Verify failure**

  Build and run `T -R '^mistral5_residency_test$'`. Expected: FAIL because the key helpers/ownership are undefined.

- [ ] **7.3 Implement keys, caches, and eviction**

  Implement the exact proposed key functions and `SplitGraphCache` map/direct/nocapture behavior. `evict_bucket` removes entries whose bucket differs from the retained bucket. Initialize the per-card decode and serial-batch cache vectors in place; do not copy move-only graphs. Add `bool SplitShared::sync_all() const` as the all-card/head/transport equivalent of existing `bool sync() const`, retaining `sync()` as a wrapper. `Session::evict_graphs` clears the per-card decode and serial-batch caches only after `sync_all()` and trims graph memory on each affected device.

- [ ] **7.4 Verify and commit**

  Rebuild and rerun `T -R '^mistral5_residency_test$'`; expected PASS for every field mutation, bucket assertion, and ownership assertion. Commit with `graph: key mistral5 split captures per card and stage`.

### Task 8: Integrate decode and speculative-verify graphs (R1)

**Files:**
- Modify: `src/models/mistral5/session_forward.cpp`, `src/models/mistral5/session_internal.hpp`, `src/models/mistral5/session_state.cpp`, `src/models/mistral5/split_run.cpp`
- Test: `tests/models/mistral5/split_gpu_test.cpp`

**Targets:** `mistral5_split_gpu_test`; conditional `mistral5_tp2_parity`

- [ ] **8.1 Write replay and boundary tests**

  Add `test_split_decode_graph_replay` to `tests/models/mistral5/split_gpu_test.cpp`. Run the first window direct and repeated windows through `split_decode_graphs_[card]` for decode and speculative verify. Assert bitwise greedy/logits equality, independent per-card cache hits, one card-0 set containing body plus optional finish-head, and no cross-card wait/record in a graph. Change each card’s `all_on_card`, `off_card`, or `copy_out` and assert a miss only in that card’s cache. Include a null/zero-layer tier case and require the conservative direct path rather than dereferencing a null expert tier.

- [ ] **8.2 Verify failure**

  Build and run `T -R '^mistral5_split_gpu_test$'`. Expected: FAIL because split decode always takes the direct path.

- [ ] **8.3 Integrate per-card decode/verify capture**

  In `Session::split_forward`, build each key from that card’s scalar residency/shape/head/adapted/`copy_out` state and use `split_decode_graphs_[card]`. On a miss, run direct once and capture each card independently; on a hit, replay only that card’s set. Keep outer `cudaStreamWaitEvent` and `cudaEventRecord(done)` outside capture. On stale bucket, call `sync_all()` before eviction and trim each affected device. Preserve direct/nocapture behavior and leave split MTP drafting on its existing card-0 direct path.

- [ ] **8.4 Verify, profile, run ABBA, and commit**

  Run `T -R '^mistral5_split_gpu_test$'` and `D nsys profile --output="$OUT/decode-graphs" "$(exe mistral5_split_gpu_test)" "$TINY_PACK"`. Expected: PASS, bitwise identity, and fewer host launches/waits in the profile. Run `mistral5_tp2_parity` only if its hardcoded `<install_root>/data/bench/mistral5/{conv,struct,prose,prefill}.ids` files exist; otherwise mark it unverified. Run `abba_case single` and `abba_case spec`; commit only on improvement with `perf: capture mistral5 split decode per card`.

### Task 9: Integrate internal split batch graphs (R2)

**Files:**
- Modify: `src/models/mistral5/session_batch.cpp`, `src/models/mistral5/session_internal.hpp`, `src/models/mistral5/session_state.cpp`, `src/models/mistral5/split_graph.hpp`
- Test: `tests/models/mistral5/split_gpu_test.cpp`, `tests/model/batch_check_test.cpp`

**Targets:** `mistral5_split_gpu_test batch_check_test split_pipe_teardown_order_test`

- [ ] **9.1 Write the driver-gate and composition-key test**

  Add `test_split_batch_internal_graph_gate` to `tests/models/mistral5/split_gpu_test.cpp`. Assert `batch_captured() == false` before and after two batch windows and that the driver still calls `batch_forward` directly. Assert a second identical composition hits `split_serial_batch_graphs_[card]` independently for each card, with card-0 body/optional finish-head and no head on other cards. Change session identity, row range, keys, head, adapter, that card’s residency, or `copy_out` and assert a miss.

- [ ] **9.2 Verify failure**

  Build and run `T -R '^(mistral5_split_gpu_test|batch_check_test|split_pipe_teardown_order_test)$'`. Expected: FAIL because no internal per-card batch graph cache exists.

- [ ] **9.3 Implement internal batch capture**

  Build `SplitBatchGraphInput` in `Session::batch_stage` from the `BatchView`, per-card residency, and scalar `copy_out`. In `Session::batch_forward`, capture/replay per-card body graphs and the card-0 finish-head graph using `split_serial_batch_graphs_[card]`. Keep cross-card P2P writes, waits, and records outside capture. Implement first-direct, stale-bucket, direct, and nocapture handling equivalent to Task 8. Do not modify `include/basalt/model/batch_driver.hpp` or `Session::batch_captured()`.

- [ ] **9.4 Verify, run ABBA, and commit**

  Run `T -R '^(mistral5_split_gpu_test|batch_check_test|split_pipe_teardown_order_test)$'`; expected PASS with `batch_captured()==false` and bitwise batch identity. Run `abba_case multi`; commit only on improvement with `perf: manage mistral5 split batch graphs internally`.

### Task 10: Enable split `mx_vhead` and exact-logit fallback (R5a)

**Files:**
- Modify: `src/models/mistral5/model.hpp`, `src/models/mistral5/model.cpp`, `src/models/mistral5/session_internal.hpp`, `src/models/mistral5/session_forward.cpp`
- Test: `src/models/mistral5/split_test.cpp`, `tests/models/mistral5/split_gpu_test.cpp`; existing `tests/kernels/mx_vhead_parity.cpp` is a regression target, not a file to rewrite

**Targets:** `mistral5_split_test mistral5_split_gpu_test mx_vhead_parity`

**Proposed interface:**

```cpp
bool Session::ensure_exact_logits_split(
    Work& w, const float* hn, int rows, int head_rows,
    cudaStream_t stream, std::string& err);
```

- [ ] **10.1 Write budget and exact-logit tests**

  Add `test_split_vhead_budget_and_exact_logits` to `src/models/mistral5/split_test.cpp` and `test_split_vhead_gpu_exact_logits` to `tests/models/mistral5/split_gpu_test.cpp`. Assert eligible planning charges `mx_vproxy_bytes(g.n_embd, g.n_vocab) + mx_vhead_scratch_bytes()` once, plus the stage-1 scratch only when Task 17 plans it. Assert zero charge and unchanged required state when `mx_vhead_supported(g.n_embd, g.n_vocab, head_rows)` is false or free VRAM is one byte short. Compare split vhead logits and exact fallback against the `mx8` reference after `copy_logits` and `row_logprobs`.

- [ ] **10.2 Verify failure**

  Build and run `T -R '^(mistral5_split_test|mistral5_split_gpu_test|mx_vhead_3072_parity)$'`. Expected: FAIL because split has no vhead allocation/path.

- [ ] **10.3 Allocate and execute split vhead**

  Append `int vhead = 0` to `Session::split_forward` and pass the existing `vhead` from `Session::forward`. In the split branch of `Mistral5Model::attach`/`shared_init`, allocate `vproxy_[0]` and the planned card-0 scratch only when Task 2 admitted vhead and support is true. Pack with the existing `mx_vproxy_pack` on card 0. Pass `vhead` to the card-0 `body_range(..., finish_head=true)` call and set `head_exact_ = head == 0 || !vhead`.

- [ ] **10.4 Fix exact-logit buffers and verify**

  Implement `ensure_exact_logits_split` using card 0’s actual `Work` and hidden-state pointer: `tap_` for decode and the active stage’s `BatchCard::w.hn` for batch. Run `mx8` with that Work’s `xq` scratch and the actual card-0/head stream under an RAII stream scope, then synchronize that same stream. `ensure_exact_logits` dispatches to this helper only for split; single-card and TP2 behavior is unchanged. The buffer-alias choice must be proven by the GPU test; if it cannot be proven, retain the direct exact-logit fallback and do not enable vhead.

  Run `T -R '^(mistral5_split_test|mistral5_split_gpu_test|mx_vhead_2048_parity|mx_vhead_3072_parity|mx_vhead_4096_parity)$'`. Run `abba_case single` and `abba_case spec`; commit only on improvement with `perf: enable mistral5 split verify head`.

### Task 11: Generalize MXFP4 sector packing to split layer slices (R5b)

**Files:**
- Modify: `src/models/mistral5/split_plan.hpp`, `src/models/mistral5/split_plan.cpp`, `src/models/mistral5/model_tier.cpp`, `include/basalt/core/expert_tier.hpp`, `src/core/expert_tier_ram.cpp`
- Test: `src/models/mistral5/split_test.cpp`, `tests/core/expert_tier_test.cpp`, `tests/models/mistral5/split_gpu_test.cpp`

**Targets:** `mistral5_split_test expert_tier_test mistral5_split_gpu_test`; conditional `mistral5_kernels_parity`

**Proposed interfaces:**

```cpp
std::optional<std::vector<int>> split_mxfp4_sector_layer_ids(
    const Geometry& g, const TierLayerSlice& slice, int card,
    bool mtp, int slots, const model::LoadRequest& flags);

bool ExpertTier::init_mxfp4_sectors(
    const std::vector<int>& target_layers, std::string& err);
```

The vector contains **card-local tier indices**, not global MoE IDs. Keep the existing integer field and private integer entry point as wrappers.

- [ ] **11.1 Write slice and gate tests**

  Add `test_split_sector_layer_slice_gates` to `src/models/mistral5/split_test.cpp` and `test_sector_shared_pool_guard` to `tests/core/expert_tier_test.cpp`. For the release geometry, assert card 0’s local target IDs include its local MoE slice but exclude the final MTP/drafter layer; card 1 includes its local MoE slice. Assert empty IDs for two slots, no drafter, non-release geometry, and non-frozen expert-cache cases. Exercise the vector overload through the existing public `open()` initialization path in `expert_tier_test.cpp`; use public `fmt(local)` to prove all-resident targets proceed while any off-card target returns success without changing `fmt_`. Assert the integer wrapper’s final-layer behavior is unchanged.

- [ ] **11.2 Verify failure**

  Build and run `T -R '^(mistral5_split_test|expert_tier_test)$'`. Expected: FAIL because split currently returns no sector layers.

- [ ] **11.3 Implement per-card sector targets**

  Add `std::optional<std::vector<int>> ExpertTierSpec::mxfp4_sector_layer_ids` alongside the existing integer field. Implement `split_mxfp4_sector_layer_ids` by mapping `TierLayerSlice::layers` positions to local indices and excluding `g.n_moe` (the MTP layer). In `Mistral5Model::tier_spec`, set the optional vector only for `slots == 1`, `mtp == true`, the existing release geometry/cache gates, and a valid split slice. The vector overload iterates exactly those local indices, removes the blanket `s_.shared_pool` no-op and the integer `target_layers < n_layers_` assumption, and retains every other hardware, file-home, peer, diagnostic, pool-worker, AVX512, layout, and exactly-one-private-home/all-resident guard. Keep both functions private and the integer wrapper’s existing behavior.

- [ ] **11.4 Verify, run ABBA, and commit**

  Run `T -R '^(mistral5_split_test|expert_tier_test|mistral5_split_gpu_test)$'`. Expected: PASS for all-resident split single-slot+drafter, with the drafter unpacked and multi-slot/non-drafter layouts unchanged. If a kernel changed, run `D "$(exe mistral5_kernels_parity)" --bench` and the quality gate in Verification. Run `abba_case single` and `abba_case spec`; commit only on improvement with `perf: pack mistral5 split MXFP4 sectors`.

### Task 12: Enable per-card automatic decode copies (R5c)

**Files:**
- Modify: `src/models/mistral5/model.cpp`, `src/models/mistral5/model.hpp`, `src/models/mistral5/split_plan.hpp`, `src/models/mistral5/split_plan.cpp`, `src/models/mistral5/experts.cpp`, `src/models/mistral5/decode_copies.hpp`, `src/models/mistral5/residency.hpp`
- Test: `src/models/mistral5/residency_test.cpp`, `src/models/mistral5/split_test.cpp`, `tests/models/mistral5/split_gpu_test.cpp`

**Targets:** `mistral5_residency_test mistral5_split_test mistral5_split_gpu_test`

**Proposed interfaces:**

```cpp
template<class Locate>
void DecodePlan::build(uint64_t bytes, uint64_t pad, uint64_t room,
                       const std::vector<int>& layer_order, Locate locate);

void DecodeCopies::enable(uint64_t bytes, std::vector<int> layer_order);
std::vector<int> Mistral5Model::split_decode_layer_order(int card) const;
```

The existing `build(...)` and `enable(bytes)` remain wrappers with original single-card order `{28,1,2,4,0}`.

- [ ] **12.1 Write per-card copy-plan tests**

  Add `test_split_decode_copy_layer_order` to `src/models/mistral5/residency_test.cpp` and `test_split_decode_copy_lendable` to `src/models/mistral5/split_test.cpp`. Assert the single-card order is unchanged. For each split card, derive `split_tier_slice` local indices: local drafter first where present, global-priority `{1,2,4,0}` mapped through the slice, then remaining local decode layers in ascending global order, with no duplicates or out-of-range mask bits. Assert `context <= 32768` gives zero lendable and larger contexts use only that card’s `cell_bytes_for_card * (context - 32768)`. Assert reproducible requests disable automatic copies.

- [ ] **12.2 Verify failure**

  Build and run `T -R '^(mistral5_residency_test|mistral5_split_test)$'`. Expected: FAIL because split tiers do not reach `DecodeCopies::enable`.

- [ ] **12.3 Generalize copy planning and accounting**

  Add the overloads above while preserving old wrappers. Implement `split_decode_layer_order(card)` using `split_tier_slice`, `mtp_tier_layer`, and local indices. Allow `automatic_copies(req)` for `GpuMode::Split` under the existing flag exclusions and preserve `!req.reproducible` at `Mistral5Model::attach`. In `TierExperts::make`, retain single-slot, MTP, no-peer, no-spill, non-integrated, and release-geometry gates, but use the card’s local `tier_block_layers`/`tier_layers` counts and the new order. In split planning, subtract only the per-card lendable amount from that card’s copy reserve; never reduce required KV, context, slots, or resident experts.

- [ ] **12.4 Verify and run the placement-gated ABBA**

  Run `T -R '^(mistral5_residency_test|mistral5_split_test|mistral5_split_gpu_test)$'`; expected PASS for local-layer copies, dynamic promotion, reproducible fallback, and pinned-placement greedy/logits identity. Run:

  ```bash
  abba_case single task12-single auto
  abba_case spec task12-spec auto
  ```

  Require identical startup placement records in all four arms for each case. If placement cannot be proven identical, report automatic-copies ABBA as unverified and do not commit the default-path change. On success, commit with `perf: enable mistral5 split automatic copies`.

### Task 13: Overlap eligible GDP+MoE `moe_finish` (R6a)

**Files:**
- Modify: `src/models/mistral5/session_forward.cpp`, `src/models/mistral5/session_internal.hpp`
- Test: `tests/models/mistral5/split_gpu_test.cpp`; `src/models/mistral5/kernels/kernels_parity.cpp` only if a kernel test is changed

**Targets:** `mistral5_split_gpu_test`; conditional `mistral5_kernels_parity`

**Proposed interface:**

```cpp
bool Session::moe_finish_overlap_ok(
    const BlockWeights& b, const Work& w, int rows, const TierExperts* ex) const;
```

- [ ] **13.1 Write the overlap-gate test**

  Add `test_gdp_moe_overlap_gate` to `tests/models/mistral5/split_gpu_test.cpp`. Assert true only for a forked `Kind::Gdp` block with `b.moe.layer >= 0`, `ex && ex->all_on_card()`, `rows <= kRows`, and disjoint `moe_finish`/`ffn` aliases. Assert false for `rows == kRows + 1`, off-card experts, prompt rows, non-GDP blocks, and every alias collision. Compare GDP+MoE output bitwise against the direct path. The alias list is a prototype deliverable, not an existing predicate; include `w.ex_rows`, `w.rw`, `w.latn`, `w.lat_up`, `w.xf`, `w.xq`, `w.upd`, `w.ffh`, and the GDP pointers used by the block.

- [ ] **13.2 Verify failure**

  Build and run `T -R '^mistral5_split_gpu_test$'`. Expected: FAIL because GDP+MoE always takes the non-overlap path.

- [ ] **13.3 Extend the existing overlap condition**

  In `Session::body_range`, compute `gdp_moe_overlap = fork && b.moe.layer >= 0 && moe_finish_overlap_ok(...)` and use `overlap = fork && b.moe.layer >= 0 && (existing_sdsa_condition || gdp_moe_overlap)`. Preserve `warm.rows /= 4`, existing prefetch throttling, side-stream ordering, and `bk::pdl_state().plain = 1` after the join wait. If alias disjointness is not proven, return false and defer R6a rather than enabling an unsafe path.

- [ ] **13.4 Verify, sanitize, run ABBA, and commit**

  Run `T -R '^(mistral5_split_gpu_test|mistral5_kernels_parity)$'` and `D compute-sanitizer --tool memcheck --error-exitcode 99 "$(exe mistral5_split_gpu_test)" "$TINY_PACK"`. Expected: PASS with no sanitizer findings. Run `abba_case single` and `abba_case multi`; commit only on improvement with `perf: overlap mistral5 GDP MoE finish`.

### Task 14: Split expert finalization into enqueue and drain phases (R6b)

**Files:**
- Modify: `src/models/mistral5/experts.hpp`, `src/models/mistral5/experts.cpp`, `src/models/mistral5/session_forward.cpp`, `src/models/mistral5/session_batch.cpp`, `src/models/mistral5/session_state.cpp`
- Test: `src/models/mistral5/experts_learn_test.cpp`, `tests/models/mistral5/split_gpu_test.cpp`, `tests/model/batch_check_test.cpp`

**Targets:** `mistral5_experts_learn_test mistral5_split_gpu_test batch_check_test`

**Proposed interfaces:**

```cpp
void TierExperts::enqueue_window_end(int rows, cudaStream_t stream);
bool TierExperts::drain_window(std::string& err);
void TierExperts::submit_window_copies();
```

- [ ] **14.1 Write ring, abort, and ordering tests**

  Add `test_expert_log_ring_abort_and_order` to `src/models/mistral5/experts_learn_test.cpp`. Enqueue two windows before draining; assert distinct device and pinned host log slots and distinct events, oldest-first event drains, correct kept/before updates, and no overwrite of the log being learned. Call `abort_window` for a begun-but-unlaunched window and assert no log is closed or learned. Inject a failure after one enqueue and assert all enqueued streams/events drain and no partial rows are learned.

- [ ] **14.2 Verify failure**

  Build and run `T -R '^mistral5_experts_learn_test$'`. Expected: FAIL because the ring and phase methods are undefined.

- [ ] **14.3 Implement the complete two-slot ring**

  Port the two-slot pattern from `tp_experts_impl.hpp` only after the test proves every per-window dependency is ringed. Include `d_log[2]`, `h_log[2]`, `log_ev[2]`, `done_ev[2]`, `log_rows[2]`, `log_closed[2]`, `log_seq[2]`, `log_next`, `log_last`, `row_kept[2]`, `before[2]`, `log_copies[2]`, and the required copy state; a host-log-only ring is insufficient. `enqueue_window_end` selects a free or oldest slot and enqueues D2H without host synchronization. `begin_window` closes prior logs before `ready`; `settle_rows` updates the current slot; `drain_window` learns closed logs oldest first; `submit_window_copies` only enqueues copies. `abort_window` never closes or learns a pending log. Preserve existing `issue_copies()`/`end_window(int, cudaStream_t)` wrappers and error propagation, with no blocking `learn(wait_merge=true)` in the launch path.

- [ ] **14.4 Move call sites only after the ring passes**

  For cards other than card 0, call `enqueue_window_end` after that card’s body and before its `done` record. For card 0, call it only after the finish-head `body_range`. After all card work and card-0 head work are enqueued, call `drain_window` then `submit_window_copies` for each card. In the microbatch path, perform card-1 enqueue after its body, card-0 enqueue after stage-1 head, and drain/submit in `batch_take` after head enqueue. Error paths call `abort_window` for unlaunched windows and drain every already-enqueued window before learning valid closed logs.

  Run `T -R '^(mistral5_experts_learn_test|mistral5_split_gpu_test|batch_check_test)$'`; expected PASS for dynamic experts, reproducible requests, decode, batch, abort, and two-stage finalization. Run `abba_case single`, `abba_case spec`, and `abba_case multi`; commit only on improvement with `perf: de-serialize mistral5 expert finalization`. If the complete ring cannot preserve abort/settle semantics, retain the existing serial finalization and mark R6b deferred.

### Task 15: Prototype multi-chunk prefill scheduling

**Files:**
- Modify: `src/models/mistral5/pass_plan.hpp`, `src/models/mistral5/pass_plan_test.cpp`, `src/models/mistral5/split_prototype.hpp`, `src/models/mistral5/split_prototype.cpp`, `src/models/mistral5/session_internal.hpp`
- Test: `tests/models/mistral5/split_prototype_gpu_test.cpp`

**Targets:** `mistral5_pass_plan_test mistral5_split_prototype_gpu_test`

**Proposed interfaces:**

```cpp
struct PromptPassChunk {
    int rows;
    int64_t pos0;
    int slot;
};
std::vector<PromptPassChunk> prompt_pass_plan(
    int rows, int64_t pos0, int chunk, int cap, int tail_rows,
    int window_rows, int ride_rows);

bool Session::prefill_step_split_prototype(
    const int32_t* tokens, const float* embeds, int& rows, int64_t pos0,
    bool& windows, std::string& err,
    const model::PrefillCallbacks& callbacks, int base);
```

The added `window_rows` and `ride_rows` arguments are required: the existing `pass_chunks` also takes `window_rows`, and the single-card path has a separate ride case.

- [ ] **15.1 Write boundary and scheduler tests**

  Add `test_prompt_pass_plan_boundaries` to `src/models/mistral5/pass_plan_test.cpp` and `test_prefill_prototype_chunk_order` to `tests/models/mistral5/split_prototype_gpu_test.cpp`. For cap 1, 2, and 3, short tails, and the existing seven-chunk/three-pass example, assert exactly the rows, positions, and slots produced by the current `Session::prefill_step` reference. Include the 352-row split case and assert no row-boundary change when `pass_count` falls from 3 to 1. In the GPU prototype, assert per-card event order, strict card-0 finish-head/MTP chunk order, bitwise equality with serial execution, and complete drain on stop/error.

- [ ] **15.2 Verify failure**

  Build and run `T -R '^(mistral5_pass_plan_test|mistral5_split_prototype_gpu_test)$'`. Expected: FAIL because the shared plan and prototype scheduler are undefined.

- [ ] **15.3 Implement and verify the prototype**

  Implement `prompt_pass_plan` without changing the production single-card caller yet. Implement the prototype chunk-major scheduler with per-chunk `chunk_done[k]` events and source-stream transport. Use each chunk’s existing `PromptPath` pass buffer and `PromptPath::use(slot)`/`hold` semantics; do not allocate another full `Work.streams` unless the prototype proves that necessary for correctness or measured latency hiding. Keep card-0 head/MTP in strict chunk order and drain once at pass completion.

  Rebuild and rerun both targets plus `D nsys profile --output="$OUT/prefill-prototype" "$(exe mistral5_split_prototype_gpu_test)" "$TINY_PACK"`. Expected: PASS for boundary equivalence, ordering, parity, stop, and error drain. Commit the prototype only if all pass; otherwise leave the serial path and mark the R7 prototype unverified.

### Task 16: Integrate prefill pipelining and pass-boundary callbacks (R7)

**Files:**
- Modify: `src/models/mistral5/session_prompt.cpp`, `src/models/mistral5/prompt.cpp`, `src/models/mistral5/prompt.hpp`, `src/models/mistral5/split_run.hpp`, `src/models/mistral5/split_run.cpp`, `src/models/mistral5/session_state.cpp`
- Test: `src/models/mistral5/pass_plan_test.cpp`, `tests/models/mistral5/split_gpu_test.cpp`, `src/models/mistral5/session_helpers_test.cpp`

**Targets:** `mistral5_pass_plan_test mistral5_split_gpu_test mistral5_session_helpers_test`

**Proposed interfaces:**

```cpp
bool SplitShared::prefill_pipeline_capable() const;

bool PromptPath::begin_split(
    cudaStream_t st, int rows, int& pass_count, bool& windows, std::string& err);
uint64_t PromptPath::reserve_bytes_for_rows(
    const Geometry& g, int64_t context, int rows, int pass_count) const;
```

`pass_count` is in/out: the caller supplies the desired count and the function returns the actual count, falling back to 1 on optional-allocation failure.

- [ ] **16.1 Write callback, stop, checkpoint, and error tests**

  Add `test_split_pass_callbacks_stop_drain` to `tests/models/mistral5/split_gpu_test.cpp`. For a multi-chunk pass, assert exactly one `live(base + rows)` and one `progress(base + rows)` after the full drain and none per block. Set `stop` during the pass; assert no rows from that pass enter `hist_`, `done` does not advance, `stale_` remains true, and every enqueued chunk drains. Assert checkpoint and `running_state` see only fully drained state. Repeat with an injected CUDA error and require the first error plus complete drain. Assert `--diag-gpu-same` retains its existing synchronous serial behavior.

- [ ] **16.2 Verify failure**

  Build and run `T -R '^(mistral5_split_gpu_test|mistral5_session_helpers_test)$'`. Expected: FAIL because split still drains per chunk and emits per-block callbacks.

- [ ] **16.3 Integrate the chunk-major scheduler**

  Change `PromptPath::pass_limit()` to return `kPassChunks` only when `SplitShared::prefill_pipeline_capable()` is true and `!m_.split_same()`; otherwise return 1. Implement `begin_split` to allocate exactly the Task 2-proven reservation for actual rows/pass count and fall back to one chunk on optional-allocation failure without reducing rows.

  In `Session::prefill_step_split`, use `prompt_pass_plan` and `begin_split` to execute all chunks in a pass. For each chunk and card, wait on the preceding hop’s `ready` event, issue source-stream transport, run `body_range` with that chunk’s `PromptPath` state, and record that chunk/card’s `chunk_done` event. Keep card-0 finish-head and MTP history in strict chunk order. Use `consumed` backpressure for the two transport slots. Do not duplicate full `Work.streams`.

- [ ] **16.4 Defer drain and callbacks, verify, and commit**

  Replace the per-chunk all-card `TickDrain` with one drain after every chunk in the pass is enqueued. Drain again before checkpoint, running-state export, and every error exit. Do not call `callbacks.stop`, `live`, or `progress` during the pass. After the drain, check `callbacks.stop` once; if true, set `rows = 0`, leave `stale_` set, close/abort the prompt consistently, and commit no rows from that pass. Otherwise invoke `live(base + rows)` and `progress(base + rows)` once, update `win_pos_`, and return the full pass. In `prefill_chunk`, skip the old split `r.progress` call to avoid a duplicate; make the vision caller break cleanly on a stopped zero-row pass.

  Run `T -R '^(mistral5_pass_plan_test|mistral5_session_helpers_test|mistral5_split_gpu_test)$'` and `D compute-sanitizer --tool memcheck --error-exitcode 99 "$(exe mistral5_split_gpu_test)" "$TINY_PACK"`. Expected: PASS for 352-row, long, two/three-chunk, three-card where available, stop, checkpoint, running-state, error, and `--diag-gpu-same` cases. Profile with `D nsys profile --output="$OUT/prefill-final" "$(exe mistral5_split_gpu_test)" "$TINY_PACK"` and confirm reduced cross-card idle/host waits. Run `abba_case prefill`; commit only on improvement with `perf: pipeline mistral5 split prefill chunks`. If the Task 15 prototype was not proven, retain serial execution and mark R7 deferred.

### Task 17: Prototype and integrate two-card micro-batching (R8)

**Files:**
- Modify: `src/models/mistral5/session_internal.hpp`, `src/models/mistral5/session_batch.cpp`, `src/models/mistral5/session_forward.cpp`, `src/models/mistral5/session.cpp`, `src/models/mistral5/session_state.cpp`, `src/models/mistral5/split_prototype.hpp`, `src/models/mistral5/split_prototype.cpp`
- Test: `tests/models/mistral5/split_prototype_gpu_test.cpp`, `tests/models/mistral5/split_gpu_test.cpp`, `tests/program/batch_plan_test.cpp`, `tests/model/batch_check_test.cpp`, `tests/concurrency/split_pipe_teardown_order_test.cpp`

**Targets:** `mistral5_split_prototype_gpu_test mistral5_split_gpu_test program_header_tests batch_check_test split_pipe_teardown_order_test`

**Existing hook signatures to implement exactly:**

```cpp
bool batch_stage0_capable() const override;
cudaStream_t batch_stream_stage0() const override;
cudaStream_t batch_stream_stage1() const override;
bool batch_reserve_stage0(const model::DecodeRequest&, std::string&) override;
bool batch_reserve_stage1(const model::DecodeRequest&, std::string&) override;
bool batch_forward_stage0(const model::BatchView&, std::string&) override;
bool batch_forward_stage1(const model::BatchView&, std::string&) override;
```

Add test-only `Session::batch_stage_context_for_test(int stage)` returning `BatchStageContext*` for the prototype tests.

- [ ] **17.1 Write isolation and eligibility tests**

  Add `test_microbatch_prototype_stage_isolation` to `tests/models/mistral5/split_prototype_gpu_test.cpp` and `test_microbatch_stage_isolation_and_eligibility` to `tests/program/batch_plan_test.cpp` and `tests/models/mistral5/split_gpu_test.cpp`.

  Run two disjoint overlapping groups with stage 0 on the main thread and stage 1 on a worker thread. Assert distinct stage contexts, stage-1 owned scratch, segment tables, logits, picks, row tables, transport hops/events, head streams, and per-card/per-stage graph caches. Assert `pdl_state`/`pdl_count` sentinels remain thread-local and PDL ordering is preserved in the overlap case. Assert stage-1 card-0 head uses stage-1 card-0 Work and the context’s `head`/`head_done`, while the next stage 0 uses its existing card-0 Work/body stream. Compare output bitwise with serial execution.

  Assert `rows == 2*kRows - 1` (31) retains serial execution. `rows == 2*kRows` (32) is eligible only for two cards, multiple slots, VRAM-resident expert tiers, planned second scratch/head/transport storage, and disjoint overlapping session groups. More than two cards, off-card tiers, `--diag-gpu-same`, and missing optional storage retain serial execution. Assert `batch_captured()` remains false and `split_pipeline_capable()` becomes true only for the eligible case. Run 100 alternating serial/pipelined runs and require bitwise identical greedy picks and logits.

- [ ] **17.2 Verify prototype failure**

  Build and run `T -R '^mistral5_split_prototype_gpu_test$'`. Expected: FAIL because Mistral5 does not implement stage0/stage1.

- [ ] **17.3 Implement the prototype stage hooks**

  Use the existing `Runtime::SplitPipe`/`decode_batch_stage0`/`decode_batch_stage1` contract; do not add another serving loop. Stage 0 runs card-0 body and the forward hop using the existing `m_.batch()` scratch. Stage 1 waits for that hop, stages card 1, runs card-1 body, issues the return hop, and runs card-0 finish-head on the stage context’s `head` with its owned stage-1 card-0 Work. `batch_stream_stage0()` returns card 0’s body stream; `batch_stream_stage1()` returns the stage context’s card-0 head stream, which waits for the card-1 return event so synchronizing it covers the card-1 body dependency. `batch_reserve_stage1` returns true without repeating stage-0 reserve/settle.

  Use the `BatchStageContext` declared above: per-context `hops`, `done`, `head`, and per-card `graphs`; `body_range`’s final `ctx` plus the thread-local RAII scope; and the original `batch_shared()` for driver identity. Do not add `Mistral5Model::batch_for_stage` or scalar `SplitShared::Card::head`/`head_done`.

  Prove that stage-1 `owned_scratch` can be initialized without touching its unused `BatchShared`. If the existing `batch_init(BatchScratch&, const Mistral5Model&, ...)` overload cannot do that, add a scratch-only `batch_init_stage` in `session.cpp` with the same buffer arguments; do not change driver identity. Prove the stage-1 head-only graph representation (head graph in `body`, empty `finish_head`) before integration. If either cannot be proven, retain serial execution and mark R8 unverified.

- [ ] **17.4 Integrate production hooks and verify**

  Move the prototype hooks into `Session::batch_forward_stage0` and `Session::batch_forward_stage1`. Use the active context for every body-path mutable field, including `BatchCard::w`, segment tables, logits, picks, row tables, transport, and head Work in `batch_take`, `batch_draw`, `batch_draw_together`, `batch_draw_all`, `batch_draw_rows`, and `batch_end`. Select the context from the thread-local stage/RAII scope, not from a shared whole-ring cache. Finalize experts only after stage-1 head enqueue.

  Add `split_pipeline_active_`; `batch_stage0_capable()` returns false while it is true, and `Session::evict_graphs` refuses to clear stage caches until the existing pipeline drain/teardown completes. Use each context’s `sync_all()` before stage-cache destruction.

  Run `T -R '^(mistral5_split_gpu_test|program_header_tests|batch_check_test|split_pipe_teardown_order_test)$'` and `D compute-sanitizer --tool memcheck --error-exitcode 99 "$(exe mistral5_split_gpu_test)" "$TINY_PACK"`. Expected: PASS for rows 31/32, two cards, more than two cards, off-card tiers, `--diag-gpu-same`, repeated overlapping groups, exact logits, and teardown. Profile with `D nsys profile --output="$OUT/microbatch-final" "$(exe mistral5_split_gpu_test)" "$TINY_PACK"` and confirm actual stage overlap. Run `abba_case multi`; commit only on improvement with `perf: pipeline two-card mistral5 micro-batches`.

### Task 18: Retire prototypes and run final verification and review

**Files:**
- Remove: `src/models/mistral5/split_prototype.hpp`, `src/models/mistral5/split_prototype.cpp`, `tests/models/mistral5/split_prototype_gpu_test.cpp`
- Modify: `src/models/mistral5/mistral5.cmake`; review findings as required
- If numerics changed: `docs/precision/mistral5.md`, keeping it at or below 300 lines

**Targets:** `FINAL_TARGETS`

- [ ] **18.1 Port permanent tests and remove scratch prototypes**

  Confirm every prototype assertion exists in the permanent test files, including `tests/core/expert_tier_test.cpp` for the sector overload. Remove the three prototype files and the `mistral5_split_prototype_gpu_test` target/registration from `src/models/mistral5/mistral5.cmake`. Build `FINAL_TARGETS`; expected successful build and no prototype file remains. Commit cleanup with `cleanup: retire mistral5 split prototypes`.

- [ ] **18.2 Run the complete affected matrix**

  Execute the commands in Verification below. Expected: all available required tests pass, generated files are current, and no required case is silently skipped. Any unavailable hardware, pack, fixture, or reference is listed as unverified rather than passed.

- [ ] **18.3 Run paired quality and final ABBA**

  Execute the paired quality and final ABBA commands in Verification below. Inspect the paired JSON and all four ABBA artifacts per case. Update `docs/precision/mistral5.md` with fresh paired results if numerics changed. Neutral or regressed recommendations are deferred and are not in the default path.

- [ ] **18.4 Run fresh Standards and Spec review and report**

  Run a fresh reviewer and verifier quality pass over every changed file for base `31d9088acc4bf08c4c5a1c3fe3fc5ed4aa0d9cf9` through HEAD. The reviewer audits correctness and project conventions; the verifier runs the project's own checks where execution can settle them. Inspect every global constraint and the Coverage Map, and verify raw parity, quality, profile, and ABBA artifacts. Resolve findings in new commits and rerun every affected test; do not amend. Write `/tmp/basalt-split-opt-evidence/final-report.md` listing every R1–R8 item as landed, deferred with parity/ABBA reason, or unverified with the missing hardware/input. Do not push or open a PR.

## New Files

- `src/models/mistral5/split_graph.hpp` — permanent shared transport, graph key, graph set, and per-card cache declarations; created in Task 3 and completed in Tasks 6–7.
- `src/models/mistral5/split_prototype.hpp` — temporary prototype declarations; removed in Task 18.
- `src/models/mistral5/split_prototype.cpp` — temporary graph/transport/prefill/microbatch prototypes and capture observer; removed in Task 18.
- `tests/models/mistral5/split_prototype_gpu_test.cpp` — temporary GPU prototype tests and target source; removed in Task 18.

No other new repository files are required.

## Verification

Use the setup and helpers defined above. The final gate is:

```bash
cmake --build "$BUILD" --target "${FINAL_TARGETS[@]}"
T -R "$CPU_RE"
python3 tools/flags/gen.py --check
git diff --check
T -R "$GPU_RE"
```

`mistral5_tp2_parity` is conditional because it hardcodes `<install_root>/data/bench/mistral5/{conv,struct,prose,prefill}.ids`. If those files are absent, record it unverified; do not pass `$PACK` as though it were a fixture argument.

Run final sanitizer, profiles, and the same-pack greedy comparison:

```bash
mkdir -p "$OUT/final"
D compute-sanitizer --tool memcheck --error-exitcode 99 \
  "$(exe mistral5_split_gpu_test)" "$PACK"
D nsys profile --output="$OUT/final/split" \
  "$(exe mistral5_split_gpu_test)" "$PACK"
D "$(exe mistral5_split_gpu_test)" "$PACK" \
  --greedy-dump "$OUT/final/greedy.txt"
cmp "$OUT/baseline/greedy.txt" "$OUT/final/greedy.txt"
```

Expected: no sanitizer findings, a final `.nsys-rep`, and byte-identical greedy/logits/running-state dumps with pinned placement. Compare launch counts, host waits, and cross-card idle time with `$OUT/baseline/split.nsys-rep`; do not claim improvement from CPU tests alone. Run three-card cases only when three sm_120 devices are available; otherwise mark them unverified.

Run the documented no-draft quality path directly through `basalt-bench`. There are deliberately no `--fixtures`, `--spec`, `-t`, or `-p` arguments:

```bash
B "$BASE_BENCH" --model "$PACK" --quality "$QUALITY_REF" --quality-role assistant --quality-max-context 65536 --quality-boot 2000 --gpu 0,1 --gpu-mode split -o json --logs "$OUT/quality/base" -- --kv int8
B "$CAND_BENCH" --model "$PACK" --quality "$QUALITY_REF" --quality-role assistant --quality-max-context 65536 --quality-boot 2000 --gpu 0,1 --gpu-mode split -o json --logs "$OUT/quality/candidate" -- --kv int8
python3 tools/quality_suite/score.py "$QUALITY_REF" \
  --basalt "$OUT/quality/base"/conv_*.txt \
  --basalt2 "$OUT/quality/candidate"/conv_*.txt \
  --role assistant --boot 2000 --json "$OUT/quality/paired.json"
```

Both arms use the same reference, conversations, top-K, and maximum context. Expected: `$OUT/quality/paired.json` contains single and paired results with mean KLD, top-1 agreement, PPL ratio, and paired error bars. The candidate’s mean KLD and top-1 must be the same or better within the paired error bar; report PPL ratio and the reference model/checksum. Missing reference, rows, or scorer output is an unverified quality gate, not a pass.

Run final ABBA with the default tags:

```bash
abba_case single
abba_case spec
abba_case multi
abba_case prefill
```

Expected artifacts are `$OUT/{single,spec,multi,prefill}/{A1,B1,B2,A2}.json` and matching logs. Inspect every set for A,B,B,A order, actual enforced 176 W, identical expert placement, and llama-swap restart after every arm. Include raw output or durable artifacts in the final report. Any neutral or regressed recommendation is listed as deferred and is not in the default path.

## Risks

- The proposed graph, prefill, and microbatch interfaces are not present in the base code. Failed prototypes must leave the serial path intact and produce deferred/unverified R-items rather than risky integration commits.
- The optional planner must shed in the exact approved order until the plan fits; required state remains unchanged. Do not use an admission-prefix rule that contradicts that order.
- Per-card decode/serial caches and per-stage caches multiply graph memory. The planner must account for them without double-counting `kSlotWindowGraphBytes`, and every eviction/teardown must drain the owning card/stage first.
- Stage-1 card-0 head-only graphs, stage-owned scratch initialization, transport events, and expert log rings are the highest-risk interfaces. Each has an explicit prototype gate; none is asserted to exist already.
- The synthetic tiny pack cannot prove release-geometry sector/vhead/copy behavior or quality. Real-pack, fixture, reference, and hardware inputs may remain unavailable and must be reported as unverified.
- `mistral5_tp2_parity` has a hardcoded fixture-directory dependency; it is conditional, not a universally runnable regression command.
- Quality evidence depends on the real pack, reference, and identical conversations; if the direct basalt-bench quality path or paired scorer cannot produce them, quality evidence is unverified.