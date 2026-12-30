#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "basalt/core/elastic_kv.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "models/qwen4exp/cli/kv_batch.hpp"
#include "models/qwen4exp/cli/options.hpp"
#include "context.hpp"
#include "elastic_plan.hpp"
#include "split_budget.hpp"
#include "basalt/core/alloc_granule.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/stq_dense.hpp"
#include "basalt/models/qwen4exp/kernels/kv_disk.hpp"
#include "models/qwen4exp/decode/layer_internal.hpp"
#include "models/qwen4exp/decode/tensor_index.hpp"
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/models/qwen4exp/kernels/i8p_head.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"

#include <cstdio>
#include <memory>

namespace basalt::models::qwen4exp::generate {

namespace {
// Creates the stage device's context before the host arena registers pinned memory; spin scheduling and mapped host
// memory must be set before the context exists.
bool stage_preflight(int device, std::string& err) {
    const auto fail = [&](const char* what, cudaError_t e) {
        err = "CUDA" + std::to_string(device) + ": " + what + ": " + cudaGetErrorString(e);
        return false;
    };
    int count = 0;
    if (const cudaError_t e = cudaGetDeviceCount(&count); e != cudaSuccess) return fail("cudaGetDeviceCount", e);
    if (device < 1 || device >= count) {
        err = "CUDA" + std::to_string(device) + ": CUDA device is not visible";
        return false;
    }
    cudaInitDevice(device, cudaDeviceScheduleSpin | cudaDeviceMapHost, 0);
    cudaGetLastError();
    int previous = -1;
    if (const cudaError_t e = cudaGetDevice(&previous); e != cudaSuccess) return fail("cudaGetDevice", e);
    if (const cudaError_t e = cudaSetDevice(device); e != cudaSuccess) return fail("cudaSetDevice", e);
    size_t free_bytes = 0, total_bytes = 0;
    const cudaError_t e = basalt::core::gpu_mem_info(&free_bytes, &total_bytes);
    cudaSetDevice(previous);
    return e == cudaSuccess ? true : fail("preflight free memory", e);
}
} // namespace

int64_t elastic_kv_floor(Context& context) {
    if (*context.split_same || context.g->dense() || (context.tp && context.tp->active)) return 0;
    return elastic_kv_floor_cells(*context.o, context.o->max_context, *context.multi_gpu);
}

int sessions(Context& context) {
    auto& o = *context.o;
    auto& srcs = *context.srcs;
    auto& model_file = *context.model_file;
    auto& pack_files = *context.pack_files;
    auto& split_at = *context.split_at;
    auto& split_devs = *context.split_devs;
    auto& split_same = *context.split_same;
    auto& multi_gpu = *context.multi_gpu;
    auto& err = *context.err;
    auto& g = *context.g;
    auto& K = *context.K;
    auto& skip = *context.skip;
    auto& profile = *context.profile;
    auto& skip_base = *context.skip_base;
    auto& stage_trim = *context.stage_trim;
    auto& add_foreign = context.add_foreign;
    auto& pool_bytes = *context.pool_bytes;
    auto& wt = *context.wt;
    auto& mrope_host = *context.mrope_host;
    auto& ss = *context.ss;
    auto& sbuf = *context.sbuf;
    auto& main_cs = *context.main_cs;
    auto& ple_table = *context.ple_table;

    // ---- layer split across GPUs: each later stage's own copy of the dense weights, its session and (the last) the
    // head, made on its device before the host arena is mapped (as the drafter below, for the same reason)
    std::vector<std::unique_ptr<GpuStage>> stages;
    for (size_t i = 0; multi_gpu && i < split_devs.size(); ++i) {
        stages.push_back(std::make_unique<GpuStage>());
        GpuStage& st = *stages.back();
        st.dev = split_devs[i];
        if (!stage_preflight(st.dev, err)) return fatal_start_error(err);
        const basalt::core::OnDevice on(st.dev);
        std::set<std::string> skip_s = skip_base;
        uint64_t pool_s = pool_bytes;
        struct LayerRangeGuard {
            bool active = false;
            ~LayerRangeGuard() { if (active) basalt::core::NativeDense::set_layer_range(-1, -1); }
        } layer_range_guard;
        if (stage_trim) {
            const int64_t lb = split_at[i], le = i + 1 < split_at.size() ? split_at[i + 1] : g.n_layers;
            add_foreign(lb, le, skip_s);
            basalt::core::NativeDense::set_layer_range((int) lb, (int) le);
            layer_range_guard.active = true;
            if (!basalt::core::WeightTable::pool_bytes(pack_files, pool_s, err, &skip_s)) {
                return fatal_start_error(err);
            }
            basalt::log::info("basalt generate", "layer split: CUDA%d loads the dense weights of layers %lld-%lld only",
                         st.dev, (long long) lb, (long long) le - 1);
        } else {
            skip_s = skip;
        }
        void* arena_s = nullptr;
        if (cudaMalloc(&arena_s, pool_s) != cudaSuccess ||
            !st.wt.load(pack_files, arena_s, pool_s, err, skip_s.empty() ? nullptr : &skip_s, true, context.reads)) {
            if (arena_s != nullptr) cudaFree(arena_s);
            cudaGetLastError();
            size_t free_b = 0, total_b = 0;   // what that card had free
            basalt::core::gpu_mem_info(&free_b, &total_b);
            basalt::log::error("basalt generate", "layer split, CUDA%d weights: %s (%llu MiB needed, %llu MiB of %llu "
                                 "MiB free on that card)", st.dev,
                         err.empty() ? "the weight arena does not fit" : err.c_str(),
                         (unsigned long long) (pool_s >> 20), (unsigned long long) (free_b >> 20),
                         (unsigned long long) (total_b >> 20));
            return 1;
        }
        if (basalt::core::hc_fp8_loaded()) {   // its layers' FP8 hyper-connection matrices (and the head's)
            const int64_t lb = stage_trim ? split_at[i] : 0;
            const int64_t le = stage_trim && i + 1 < split_at.size() ? split_at[i + 1] : g.n_layers;
            if (!basalt::core::hc_fp8_place(st.wt, lb, le, nullptr, *context.reads, err)) {
                basalt::log::error("basalt generate", "layer split, CUDA%d: %s", st.dev, err.c_str());
                return 1;
            }
        }
        if (!st.dense.load(o.native_shards, st.wt, err, true, 0, -1, nullptr, 0, context.reads)) {
            basalt::log::error("basalt generate", "layer split, CUDA%d native dense projections: %s", st.dev,
                         err.c_str());
            return 1;
        }
        // its layers' int8 projections, on its card, with their own decode scratch
        if (const DenseI8& i8 = *context.dense_i8; !i8.empty()) {
            const int64_t lb = split_at[i], le = i + 1 < split_at.size() ? split_at[i + 1] : g.n_layers;
            const uint64_t bytes = i8.bytes(lb, le, false);
            if ((bytes > 0 && cudaMalloc(&st.i8, bytes) != cudaSuccess) ||
                cudaMalloc(&st.i8_q8_1, basalt::kernels::native_q8_1_bytes(8192)) != cudaSuccess) {
                cudaGetLastError();
                basalt::log::error("basalt generate", "layer split, CUDA%d: no room for %.0f MiB of int8 projections", st.dev,
                                   (double) bytes / 1048576.0);
                return 1;
            }
            if (!i8.place(*context.model_file, st.wt, (uint8_t*) st.i8, lb, le, false, st.dev, st.i8_q8_1, *context.reads, err)) {
                basalt::log::error("basalt generate", "layer split, CUDA%d: %s", st.dev, err.c_str());
                return 1;
            }
            basalt::log::info("basalt generate", "layer split: CUDA%d holds %.0f MiB of int8 projections", st.dev,
                              (double) bytes / 1048576.0);
        }
        // its layers' dense STQ-Trellis projections, on its card, with their own single-token decode scratch
        if (const DenseStq& stq = *context.dense_stq; !stq.empty()) {
            const int64_t lb = split_at[i], le = i + 1 < split_at.size() ? split_at[i + 1] : g.n_layers;
            const uint64_t bytes = stq.bytes(lb, le, false);
            int64_t stq_in = 0, stq_out = 0;
            stq.max_dims(lb, le, false, stq_in, stq_out);
            // as CUDA0's (weights.cpp): two input planes for a dual gate+up call, one for a single matrix;
            // inner_u holds any call's output rows and the F-wide gate+up pair
            const int64_t max_k = std::max<int64_t>({2 * std::max<int64_t>(stq_in, g.n_embd), g.n_ff, g.shared_ff});
            const int64_t max_out = std::max<int64_t>({stq_out, g.n_embd, g.n_ff, g.shared_ff});
            const size_t sc_bytes = basalt::kernels::stq_decode_scratch_bytes(1, max_k, max_out);
            if ((bytes > 0 && cudaMalloc(&st.stq, bytes) != cudaSuccess) ||
                cudaMalloc(&st.stq_base, sc_bytes) != cudaSuccess) {
                cudaGetLastError();
                basalt::log::error("basalt generate", "layer split, CUDA%d: no room for %.0f MiB of STQ-Trellis projections",
                                   st.dev, (double) bytes / 1048576.0);
                return 1;
            }
            basalt::kernels::stq_decode_scratch_init(st.stq_sc, st.stq_base, 1, max_k, max_out);
            if (!stq.place(*context.model_file, st.wt, (uint8_t*) st.stq, lb, le, false, st.dev, &st.stq_sc,
                           *context.reads, err)) {
                basalt::log::error("basalt generate", "layer split, CUDA%d: %s", st.dev, err.c_str());
                return 1;
            }
            basalt::log::info("basalt generate", "layer split: CUDA%d holds %.1f MiB of STQ-Trellis projections (%zu tensors)",
                              st.dev, (double) bytes / 1048576.0, stq.tensors().size());
        }
        // this stage's fused hyper-connection reads need its device's copies
        if (!basalt::core::Verifier::prepare_hc8(st.wt, g, *context.reads, err)) {
            basalt::log::error("basalt generate", "layer split, CUDA%d: %s", st.dev, err.c_str());
            return 1;
        }
        // THE SESSION AND THE HEAD WAIT FOR THE SPLIT SEARCH.  `session_bytes` prices a stage's session by its LAYER
        // RANGE (the carve), so the sessions are allocated after the search below has set `st.lb`/`st.le`; the last
        // stage's head follows.
        if (cudaStreamCreateWithFlags(&st.stream, cudaStreamNonBlocking) != cudaSuccess ||
            cudaStreamCreateWithFlags(&st.adapt_stream, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&st.adapt_ev, cudaEventDisableTiming) != cudaSuccess) {
            basalt::log::error("basalt generate", "layer split, CUDA%d: its streams failed", st.dev);
            return 1;
        }
        if (context.adapters != nullptr && !context.adapters->upload(err)) {
            basalt::log::error("basalt generate", "layer split, CUDA%d: %s", st.dev, err.c_str());
            return 1;
        }
        // --vision: this device's image-position table (the identity until a picture request), read by every rope
        // kernel its stage runs - set before any of its graphs is captured
        if (o.vision) {
            if (cudaMalloc(&st.mrope, mrope_host.size() * sizeof(int32_t)) != cudaSuccess ||
                basalt::core::device_copy(st.mrope, mrope_host.data(), mrope_host.size() * sizeof(int32_t), cudaMemcpyHostToDevice) !=
                    cudaSuccess) {
                basalt::log::error("basalt generate", "layer split, CUDA%d: the image position table failed", st.dev);
                return 1;
            }
            basalt::kernels::mrope_table_set(st.mrope);
        }
        // its own PCIe share of the missed experts (the same rule as CUDA0's above: its link is probed)
        st.pcie_frac = o.pcie_frac;
        {
            std::string how;
            const double bw = link_gbps(o.reproducible, &how);
            if (bw > 0.0 && !o.diag_fixed_experts) st.pcie_frac = pcie_frac_for_gbps(bw, 0.55);
            basalt::log::info("basalt generate", "layer split: CUDA%d PCIe probe %.1f GB/s (%s) -> pcie_frac "
                                 "%.2f", st.dev, bw, how.c_str(), st.pcie_frac);
        }
        size_t fb = 0, tb = 0;
        basalt::core::gpu_mem_info(&fb, &tb);
        basalt::log::info("basalt generate", "layer split: CUDA%d holds its weights; %.2f GiB free (its session "
                             "follows the split search)", st.dev, (double) fb / 1073741824.0);
    }
    GpuStage* const last_st = stages.empty() ? nullptr : stages.back().get();

    // the stage that runs a layer (0: CUDA0's)
    auto stage_of = [&](int64_t l) -> int {
        int st = 0;
        while (st < (int) split_at.size() && l >= split_at[(size_t) st]) ++st;
        return st;
    };
    std::vector<std::pair<int32_t, int32_t>> profile_all;   // a layer split: the whole ranking (`profile` keeps CUDA0's share)
    if (multi_gpu) {
        profile_all = profile;
        std::vector<std::pair<int32_t, int32_t>> mine;
        for (const auto& pr : profile) {
            const int st = stage_of(pr.first);
            (st == 0 ? mine : stages[(size_t) st - 1]->profile).push_back(pr);
        }
        profile.swap(mine);
        for (size_t i = 0; i < stages.size(); ++i) {
            stages[i]->lb = split_at[i];
            stages[i]->le = i + 1 < stages.size() ? split_at[i + 1] : g.n_layers;
        }
        if (context.adapters != nullptr) {
            bool ok = context.adapters->upload_experts(0, split_at[0], err);
            for (const auto& st : stages) {
                const basalt::core::OnDevice on(st->dev);
                ok = ok && context.adapters->upload_experts(st->lb, st->le, err);
            }
            if (!ok) {
                basalt::log::error("basalt generate", "layer split: %s", err.c_str());
                return 1;
            }
        }
    }

    // Disable batch slots before choosing the elastic floor or carving slot sessions when this setup cannot batch
    // (e.g. a layer split whose K/V format lacks batch kernels, such as streamed FP16 or K8V4).
    if (o.batch != 0) {
        const char* off = cli::batch_slots_off_reason(o.serve, o.batch, split_same, multi_gpu, o.kv, (int) o.kv_resident);
        if (off != nullptr) {
            basalt::log::warn("basalt generate", "%d slots are off: %s", o.batch, off);
            o.batch = 0;
            cli::narrow_kv_window_to_sessions(o);   // solo windows must fit the KV sized for the slot run
        }
    }

    // A split with the elastic KV: a slot is a second session on every card.  When a card cannot hold a slot of the
    // whole context beside one conversation's whole K/V, no slots are made and the requests run on the solo session
    // (the elastic KV's sizes are whole here: the flag is 0 until qsa_set_kv_elastic below).  A long prompt is then
    // not copied into slot 0.
    std::string slot_limit;
    if (multi_gpu && o.batch > 0 && elastic_kv_floor(context) > 0) {
        basalt::core::qsa_set_kv_elastic(0);   // qsa_state_bytes drops the K/V pools from an elastic state's size
        for (size_t k = 0; k <= stages.size() && o.batch > 0; ++k) {
            const int dev = k == 0 ? 0 : stages[k - 1]->dev;
            const int64_t lo = k == 0 ? 0 : stages[k - 1]->lb;
            const int64_t hi = k == 0 ? split_at[0] : stages[k - 1]->le;
            const basalt::core::OnDevice on_k(dev);
            size_t fb = 0, tb = 0;
            if (basalt::core::gpu_mem_info(&fb, &tb) != cudaSuccess) continue;
            const uint64_t solo_b = basalt::core::session_bytes(g, o.max_context, K, lo, hi);
            const uint64_t slot_b = basalt::core::slot_state_bytes(g, o.max_context, lo, hi);
            if (solo_b + slot_b > (uint64_t) fb) {
                basalt::log::warn("basalt generate", "split: a slot of the whole context does not fit beside one "
                                     "conversation on CUDA%d (%lld > %lld MiB): serving one conversation, no batch slots",
                             dev, (long long) ((solo_b + slot_b) >> 20), (long long) (fb >> 20));
                slot_limit = slot_limit_info("whole_context_slot_does_not_fit", dev, solo_b + slot_b, fb);
                o.batch = 0;
                cli::narrow_kv_window_to_sessions(o);
            }
        }
    }

    uint64_t solo_kv_bytes = 0;   // the solo session's state on CUDA0, reported once it is known to be a session of its own
    // ---- THE ELASTIC KV.  A server backs only the first core::kElasticKvBase cells of each session's elastic arenas at
    // start (K/V pools, pooled keys and rope in whole-VRAM mode; pooled keys, rope and lazy extra slots under
    // --kv-resident and --kv-disk, whose fixed VRAM K/V pools stay whole once backed); the rest of their VRAM goes to
    // the expert cache as its tail, and a request that needs more cells takes them back from that tail (kv_fit below),
    // so a short request decodes with the larger cache.  Off under --vram-elastic (that resizes the same tail).
    // With slots a session's base is smaller: the slots' sessions are many, and an idle or short one would hold its
    // whole base out of the expert cache.
    const bool tp_on = context.tp != nullptr && context.tp->active;
    const int64_t kv_floor = elastic_kv_floor(context);
    basalt::core::qsa_set_kv_elastic(kv_floor);
    struct KvElasticGuard {
        bool active = true;
        void reset() { if (active) { basalt::core::qsa_set_kv_elastic(0); active = false; } }
        ~KvElasticGuard() { reset(); }
    } kv_elastic_guard;
    // ---- THE KV FLOOR (--kv-pool full|N).  The sessions of a card take their K/V pages from one reservoir
    // (core::KvReservoir), opened here before any of them backs a cell; the floor itself is held once the start has
    // placed everything else (serve: Engine::hold_pool_floor), the cells backed by then counting toward it.  Without
    // the elastic KV every session's K/V is allocated whole at start and never given back: any floor is held already.
    struct KvReservoirGuard {
        std::vector<int> devs;
        ~KvReservoirGuard() { for (const int d : devs) basalt::core::KvArena::set_card_reservoir(d, nullptr); }
    } kv_reservoir_guard;
    if (o.kv_floor != 0 && (kv_floor <= 0 || !basalt::core::vmm::supported())) {
        basalt::log::info("basalt kv", "qwen4exp: --kv-pool %s: every session's KV is allocated whole at start and held, so "
                             "the floor is held already", basalt::core::kv_floor_text(o.kv_floor).c_str());
    } else if (o.kv_floor != 0) {
        for (size_t k = 0; k <= stages.size(); ++k) {
            const int dev = k == 0 ? 0 : stages[k - 1]->dev;
            const basalt::core::OnDevice on_k(dev);
            auto pool = std::make_unique<basalt::core::SharedKvPool>();
            if (std::string why; !pool->open_reservoir(why))
                return fatal_start_error("--kv-pool " + basalt::core::kv_floor_text(o.kv_floor) + ", CUDA" + std::to_string(dev) + ": " + why);
            basalt::core::KvArena::set_card_reservoir(dev, &pool->reservoir);
            kv_reservoir_guard.devs.push_back(dev);
            context.kv_pools.push_back(std::move(pool));
        }
    }
    // ---- CUDA0's session, and the stages' sessions: sized to each device's own layer range (the carve).  A
    // stage that runs [lb, le) carves only those layers' GDN rows and QSA pools - before the carve every stage
    // held all 48 layers' state whatever layers it ran, which is the same disease the chunked-QSA-prefill PR
    // fixed in llama.cpp: allocation sized by the whole model instead of the device's own work.
    {
        const basalt::core::OnDevice on0(0);
        const int64_t hi0 = multi_gpu ? split_at[0] : -1;
        if (cudaMalloc(&sbuf, basalt::core::session_bytes(g, o.max_context, K, 0, hi0)) != cudaSuccess) {
            basalt::log::error("basalt generate", "session state allocation failed");
            return 1;
        }
        solo_kv_bytes = basalt::core::session_bytes(g, o.max_context, K, 0, hi0);
        if (basalt::core::session_init(g, o.max_context, K, sbuf, ss, 0, hi0) == 0) {
            basalt::log::error("basalt generate", "session_init failed");
            return 1;
        }
        if (g.n_qsa_layers() > 0 && ss.qsa_states[ss.qsa_primary()].kv_mode == 1) {
            if (ss.kv_disk != nullptr) {
                const basalt::kernels::QsaShapes sh = basalt::core::qsa_shapes(g);
                const basalt::kernels::KvDiskBytes plan = basalt::kernels::kv_disk_bytes(
                    sh, (int) ss.qsa_alloc, ss.kv_disk->max_blocks(), ss.kv_disk->staging_blocks(),
                    basalt::core::qsa_kv_int8() ? basalt::kernels::kKvInt8 : basalt::kernels::kKvF16);
                const basalt::kernels::KvDiskBytes actual = ss.kv_disk->actual_bytes();
                basalt::log::info("basalt generate", "KV streaming (disk): %lld of %lld cells per QSA layer in VRAM, "
                                  "dir=%s (direct_io=%d, %.1f MiB RAM ring+scales)",
                             (long long) (ss.qsa_states[ss.qsa_primary()].n_slots * 4),
                             (long long) o.max_context, ss.kv_disk->file_path().c_str(),
                             (int) ss.kv_disk->bypasses_cache(),
                             (double) ss.kv_disk->host_bytes() / 1048576.0);
                basalt::log::info("basalt generate", "kv_disk: planned pinned %.2f MiB / pageable %.2f MiB / VRAM %.2f MiB; "
                                  "actual pinned %.2f MiB / pageable %.2f MiB / VRAM %.2f MiB (per-layer rings %.2f MiB pinned)",
                             (double) plan.pinned / 1048576.0, (double) plan.pageable / 1048576.0,
                             (double) plan.vram / 1048576.0, (double) actual.pinned / 1048576.0,
                             (double) actual.pageable / 1048576.0, (double) actual.vram / 1048576.0,
                             (double) basalt::core::session_host_bytes(g, o.max_context, 0, hi0) / 1048576.0);
            } else {
                basalt::log::info("basalt generate", "KV streaming: %lld of %lld cells per QSA layer in VRAM, the K/V in "
                                     "%.2f GiB of pinned RAM",
                             (long long) (ss.qsa_states[ss.qsa_primary()].n_slots * 4),
                             (long long) o.max_context, (double) basalt::core::qsa_kv_host_bytes() / 1073741824.0);
            }
        }
        // the PLE block above built everything but the history, which session_init has just carved
        ss.ple.hist = ss.ple_hist;
        // generate mode starts from an empty sequence, and nothing else zeroes this state before the prompt path or
        // the verifier reads it (--serve zeroes it per request when nothing is reused)
        basalt::core::session_zero(ss, g, nullptr, main_cs);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            basalt::log::error("basalt generate", "zeroing the session state failed");
            return 1;
        }
        if (wt.find("blk.1.ple_key.weight") != nullptr) {
            if (!ss.ple.ready()) {
                basalt::log::error("basalt generate", "the PLE run is not ready after construction");
                return 1;
            }
            basalt::log::info("basalt generate", "PLE on, table %llu rows of %s",
                         (unsigned long long) ple_table.rows(), o.model.c_str());
        }
    }
    if (tp_on) {
        auto& tp = *context.tp;
        const basalt::core::OnDevice on1(tp.dev);
        const uint64_t tp_sbytes = basalt::core::session_bytes(g, o.max_context, K, 0, -1);
        if (cudaMalloc(&tp.sbuf, tp_sbytes) != cudaSuccess ||
            basalt::core::session_init(g, o.max_context, K, tp.sbuf, tp.ss, 0, -1) == 0) {
            basalt::log::error("basalt generate", "TP=2 rank 1: session state allocation failed");
            return 1;
        }
        tp.ss.ple.hist = tp.ss.ple_hist;
        basalt::core::session_zero(tp.ss, g, nullptr, tp.stream);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            basalt::log::error("basalt generate", "TP=2 rank 1: zeroing session state failed");
            return 1;
        }
        if (tp.wt.find("blk.1.ple_key.weight") != nullptr && !tp.ss.ple.ready()) {
            basalt::log::error("basalt generate", "TP=2 rank 1: PLE run is not ready");
            return 1;
        }
        basalt::log::info("basalt generate", "TP=2: sharded session state %.2f GiB/GPU (%lld tokens)",
                          (double) tp_sbytes / 1073741824.0, (long long) o.max_context);
    }
    for (size_t i = 0; i < stages.size(); ++i) {
        GpuStage& st = *stages[i];
        const basalt::core::OnDevice on(st.dev);
        void* sbuf_s = nullptr;
        if (cudaMalloc(&sbuf_s, basalt::core::session_bytes(g, o.max_context, K, st.lb, st.le)) != cudaSuccess ||
            basalt::core::session_init(g, o.max_context, K, sbuf_s, st.ss, st.lb, st.le) == 0) {
            if (sbuf_s != nullptr) cudaFree(sbuf_s);
            basalt::log::error("basalt generate", "layer split, CUDA%d: the session state failed", st.dev);
            return 1;
        }
        basalt::core::LoadProgress::kv(basalt::core::LoadProgress::cuda(st.dev),
                                       basalt::core::session_bytes(g, o.max_context, K, st.lb, st.le), o.max_context);
        const bool last = i + 1 == stages.size();
        const basalt::core::WeightRef* wo_s = st.wt.find("output.weight");
        if (wo_s == nullptr ||
            (last && !st.head.load(o.native_shards, *context.model_file, g.n_embd, wo_s->ne1, *context.reads, err))) {
            basalt::log::error("basalt generate", "layer split, CUDA%d head: %s%s", st.dev,
                         wo_s == nullptr ? "output.weight is missing" : err.c_str(),
                         wo_s == nullptr ? "" : vram_free_note().c_str());
            return 1;
        }
        if (last)
            context.after->push_back([&st](std::string& e) {
                const basalt::core::OnDevice on(st.dev);
                return st.head.finish(e);
            });
        size_t fb = 0, tb = 0;
        basalt::core::gpu_mem_info(&fb, &tb);
        basalt::log::info("basalt generate", "layer split: CUDA%d holds its weights, session [%lld, %lld)%s; "
                             "%.2f GiB free", st.dev, (long long) st.lb, (long long) st.le,
                     last ? " and the head" : "", (double) fb / 1073741824.0);
    }

    // the slots: every stage carves o.batch more sessions like its own (same layer range and context), one per
    // slot of the batch windows.  Before the expert cache is sized, so `--expert-cache auto` leaves them room.
    // Recommend, never force: a setup the engine cannot batch is said and batching left off - the
    // engine still starts and serves one request at a time.
    std::vector<std::vector<SlotSession>> bslot_ss;
    std::vector<int64_t> slot_cap;   // each batch slot's context (cells)
    uint64_t slot_kv_cuda0 = 0;      // the batch slots' sessions on CUDA0 beyond the solo one: VRAM the expert cache does not get
    bool slot0_is_solo = false;      // slot 0 is the solo session (no separate solo state)
    // slot 0's state on every card is that card's own session: one GPU's solo session, and in a layer split each stage's
    // too (a split never runs the solo windows, so a slot 0 of its own beside them would hold a second whole-context KV
    // on each card that nothing reads - #2825). slot0_is_solo keeps its one-GPU meaning for the solo windows' graphs.
    bool slot0_shared = false;
    if (o.batch > 0) {
        bslot_ss.resize(1 + stages.size());
        slot_cap.assign((size_t) o.batch, o.max_context);
        slot0_is_solo = stages.empty();   // one GPU: the solo session's state is slot 0's
        slot0_shared = true;
        const basalt::core::WeightRef* wo0 = wt.find("output.weight");
        const int64_t n_vocab0 = wo0 != nullptr ? wo0->ne1 : 0;
        const bool slot_windows = cli::kv_has_batch_kernels(o.kv, (int) o.kv_resident);
        const bool pf_borrow = *context.pf_borrow;
        const uint64_t pin_map_est = (!tp_on && o.serve && o.resident_cpu_experts && o.resident_pin)
            ? basalt::core::pin_mapping_bytes(*context.expert_total_bytes) : 0;
        int fit = o.batch;   // the slots every stage could carve
        if (tp_on) context.tp->bslot_ss.clear();
        for (size_t card = 0; card < bslot_ss.size() + (tp_on ? 1 : 0); ++card) {
            const bool rank1 = card == bslot_ss.size();
            const size_t k = rank1 ? 0 : card;
            auto& sessions_on_card = rank1 ? context.tp->bslot_ss : bslot_ss[k];
            const int dev = rank1 ? context.tp->dev : k == 0 ? 0 : stages[k - 1]->dev;
            const int64_t lo = k == 0 ? 0 : stages[k - 1]->lb;
            const int64_t hi = k == 0 ? (multi_gpu ? split_at[0] : -1) : stages[k - 1]->le;
            const basalt::core::OnDevice on_k(dev);
            const auto& stage_prof = k == 0 ? profile : stages[k - 1]->profile;
            const basalt::core::WeightTable& stage_wt = rank1 ? context.tp->wt : k == 0 ? wt : stages[k - 1]->wt;
            basalt::core::SessionState& stage_ss = rank1 ? context.tp->ss : k == 0 ? ss : stages[k - 1]->ss;
            const basalt::core::NativeHead* stage_head =
                k == 0 ? nullptr : (stages[k - 1]->head.loaded() ? &stages[k - 1]->head : nullptr);
            const basalt::core::NativeHead::Form stage_form = stage_head != nullptr ? stage_head->form() : basalt::core::NativeHead::Form{};
            const basalt::core::WeightRef* stage_wo = stage_wt.find("output.weight");   // a stage without the head has no windows' logits
            const int64_t stage_vocab = stage_wo != nullptr ? stage_wo->ne1 : 0;
            const bool last_stage = k + 1 == bslot_ss.size();
            std::vector<int64_t> stage_blobs;
            if (!tp_on && !g.dense() && !stage_prof.empty()) {
                const auto& lay = basalt::kernels::cpu::expert_layout();
                stage_blobs.reserve(stage_prof.size());
                for (const auto& pr : stage_prof) stage_blobs.push_back((int64_t) lay.blob_size(pr.first, pr.second));
            }
            uint64_t min_cache_b = 0;
            uint64_t own_pf_b = 0;
            if (!tp_on && !g.dense() && o.serve) {
                const int64_t min_chunk = o.prefill_auto ? 256 : explicit_loan_floor(o.prefill_chunk);
                const uint64_t min_pf_bytes = o.prefill_chunk > 0
                    ? basalt::prefill::Prefill::bytes_needed(g, stage_ss, min_chunk) : 0;
                if (pf_borrow && !stage_blobs.empty()) {
                    const MinCache mc = min_working_cache(stage_blobs, min_pf_bytes, o.prefill_auto, kMinLendPct);
                    min_cache_b = mc.bytes;
                    if (mc.holds_all && o.prefill_chunk > 0)
                        own_pf_b = basalt::prefill::Prefill::bytes_needed(
                            g, stage_ss, o.prefill_auto ? 1024 : o.prefill_chunk);
                } else {
                    const uint64_t blob = basalt::kernels::cpu::expert_layout().max_blob;
                    min_cache_b = (blob + 255ull) / 256ull * 256ull;
                    if (o.prefill_chunk > 0)
                        own_pf_b = basalt::prefill::Prefill::bytes_needed(g, stage_ss, o.prefill_chunk);
                }
                if (k == 0 && o.expert_cache > 0 && !stage_blobs.empty()) {
                    uint64_t cap = 0;
                    const size_t lim = std::min<size_t>((size_t) o.expert_cache, stage_blobs.size());
                    for (size_t j = 0; j < lim; ++j) cap += ((uint64_t) stage_blobs[j] + 255ull) / 256ull * 256ull;
                    min_cache_b = std::min(min_cache_b, cap);
                }
            }
            auto keep_for_slots = [&](int n_slots) -> uint64_t {
                // tensor_cards already priced the remaining weights, runtime, reserve and every
                // half. Do not add a split-stage budget or the adaptive prompt chunk on top.
                if (tp_on) return o.gpus.cards[card].tensor_keep;
                constexpr int kSmallReserveMib = basalt::models::kQwen4expSmallCardReserveMib;
                const int res_mib = (n_slots <= 1 && !o.vram_reserve_given)
                    ? std::min(o.vram_reserve_mib, kSmallReserveMib) : o.vram_reserve_mib;
                const uint64_t reserve_b = (uint64_t) std::max(res_mib, 0) << 20;
                const int want = basalt::kernels::verify_window_rows(n_slots, o.spec);
                const int rows = std::min(want, std::max({o.spec, std::min(n_slots, basalt::kernels::kVerifyHostMaxT), 2}));
                StagePostCache spc;
                if (o.serve) {
                    spc.verify_arena = stage_vocab > 0 ? basalt::core::Verifier::arena_bytes(
                        g, stage_head != nullptr ? &stage_form : nullptr, stage_vocab, stage_ss.k,
                        stage_ss.qsa_states[stage_ss.qsa_primary()].max_cells, rows) : 0;
                    spc.verify_copies = (*context.pipe_batch_want && k == 1) ? 2 : 1;
                    if (slot_windows)
                        spc.slots_arena = basalt::core::Verifier::slots_arena_bytes(
                            g, stage_ss.k, n_slots, rows,
                            basalt::core::Verifier::fold_rule(g, o.serve, o.batch, o.gpus.mode == basalt::program::GpuMode::One, slot_windows,
                                                              mtp_drafts_alone(o), o.vision, o.spec));
                    spc.start_runtime = serve::kStartRuntimeBytes;
                    if (o.prefill_chunk > 0) spc.prompt_late = serve::kPromptLateBytes;
                    spc.prompt_own = own_pf_b;
                    if (!g.dense() && !o.no_pool && !profile.empty())
                        spc.residency_table = (uint64_t) (g.n_layers * g.n_expert) * sizeof(int32_t);
                    if (last_stage && n_vocab0 > 0) {
                        spc.head_hist = serve::kHistSlots * sizeof(int32_t);
                        spc.wide_sampler = basalt::kernels::sampler_wide_bytes((int) n_vocab0);
                    }
                    if (slot_windows && n_slots >= 2 && kv_floor <= 0)
                        spc.batch_graphs = (uint64_t) (basalt::core::Verifier::batch_graph_count(rows) * kBatchGraphReservePerCount);
                    spc.pin_map = pin_map_est;
                }
                uint64_t extra = 0;
                if (k == 0) {
                    extra += context.cuda0_post_sessions_bytes + (uint64_t) n_vocab0 * sizeof(float);
                    if (o.serve) {
                        if (stages.empty()) extra += serve::kSoloGraphBytes * (slot0_is_solo ? 2ull : 1ull);
                        if (!o.mtp.empty() && o.spec >= 2) extra += serve::kDraftGraphBytes;
                        if (o.prompt_cache > 0)
                            extra += basalt::core::conversation_checkpoint_bytes(ss, g) + basalt::core::kRunningHeadBytes;
                    }
                }
                return reserve_b + stage_post_cache_bytes(spc) + extra + min_cache_b;
            };
            uint64_t total = 0;
            for (int b = 0; b < fit; ++b) {
                // a slot past the first keeps only the state a sequence has (the scratch a window runs on is the verifier's)
                const bool compact = tp_on && b > 0 && o.tensor_compact;
                const uint64_t bytes = b == 0 && slot0_shared
                                           ? basalt::core::session_bytes(g, slot_cap[(size_t) b], K, lo, hi)
                                       : compact ? basalt::core::tensor_compact_bytes(g, slot_cap[(size_t) b])
                                                 : basalt::core::slot_state_bytes(g, slot_cap[(size_t) b], lo, hi);
                if (compact && !bytes) return fatal_start_error("invalid compact tensor slot layout");
                if (b == 0 && slot0_shared) {
                    sessions_on_card.push_back(SlotSession(&stage_ss, SlotDelete{false}));
                    basalt::log::info("basalt generate", "slots: slot 0 on CUDA%d is %s session (%.2f GiB)", dev,
                                      k == 0 ? "the solo" : "the stage's", (double) bytes / 1073741824.0);
                    continue;
                }
                void* buf = nullptr;
                // with the elastic KV a slot past the first costs nothing until it holds a position: its state and its
                // first cells are ranges the first kv_back maps (and the last kv_trim gives back)
                basalt::core::KvArena* lazy = nullptr;
                if (kv_floor > 0) {
                    lazy = new basalt::core::KvArena();
                    std::string ae;
                    if (!lazy->open({bytes}, 1, slot_cap[(size_t) b], ae)) { delete lazy; lazy = nullptr; }
                    else buf = lazy->array(0);
                }
                // Non-lazy slots allocate their full K/V up front; stop before starving the reserve, runtime
                // workspaces and minimum working expert cache on this card.
                if (lazy == nullptr) {
                    size_t fb = 0, tb = 0;
                    int active = -1;
                    const bool on_card = !tp_on || (cudaGetDevice(&active) == cudaSuccess && active == dev);
                    if (tp_on && on_card && b == 1) {
                        // the prompt handle and the kernel tables land now, so the free figure already has them out
                        if (o.prefill_chunk > 0 && !basalt::prefill::Gemm::prepare_handle(err)) return fatal_start_error(err);
                        basalt::core::Verifier::prepare_device();
                    }
                    if (on_card && basalt::core::gpu_mem_info(&fb, &tb) == cudaSuccess) {
                        const uint64_t keep_b = keep_for_slots(b + 1);
                        const uint64_t allocation = tp_on ? basalt::core::cuda_malloc_bytes(bytes) : bytes;
                        if (tp_on)
                            basalt::log::info("basalt generate", "tensor slot %d CUDA%d: %llu bytes free, %llu slot, "
                                              "%llu kept after slots", b, dev, (unsigned long long) fb,
                                              (unsigned long long) allocation, (unsigned long long) keep_b);
                        if ((tp_on && !keep_b) || !slot_fits_vram((uint64_t) fb, allocation, keep_b)) {
                            basalt::log::warn("basalt generate", "%d slots: slot %d's session does not fit on CUDA%d "
                                                 "(%.2f GiB, %.2f GiB free, %.2f GiB kept for reserve, runtime buffers "
                                                 "and minimum expert cache); %d slot%s",
                                              o.batch, b, dev, (double) bytes / 1073741824.0, (double) fb / 1073741824.0,
                                              (double) keep_b / 1073741824.0, b, b == 1 ? "" : "s");
                            slot_limit = slot_limit_info("slot_budget", dev, allocation, fb, keep_b);
                            fit = b;
                            break;
                        }
                    } else {
                        (void) cudaGetLastError();
                        if (tp_on) {
                            basalt::log::warn("basalt generate", "cannot read free VRAM on CUDA%d, keeping %d slots", dev, b);
                            slot_limit = slot_limit_info("slot_memory_unknown", dev, bytes, std::nullopt);
                            fit = b;
                            break;
                        }
                    }
                }
                SlotSession u(new basalt::core::SessionState(), SlotDelete{true, dev, nullptr});
                std::unique_ptr<basalt::core::KvArena> index;
                if (tp_on && b > 0 && o.serve && !o.vram_elastic && o.kv_floor == 0 && o.kv_resident > 0 && o.kv == "nvfp4") {
                    index = std::make_unique<basalt::core::KvArena>();
                    std::string why;
                    if (!basalt::core::open_tensor_slot(g, slot_cap[(size_t) b], *index, why, compact)) {
                        basalt::log::warn("basalt generate", "tensor slot %d CUDA%d: %s", b, dev, why.c_str());
                        slot_limit = slot_limit_info("slot_allocation_failed", dev, bytes, std::nullopt);
                        fit = b;
                        break;
                    }
                    if (!index->valid()) index.reset();
                    else buf = index->array(0);
                }
                if (compact && !index) return fatal_start_error("compact tensor slot requires device paging");
                basalt::core::qsa_set_kv_lazy(lazy != nullptr);
                if ((buf == nullptr && cudaMalloc(&buf, bytes) != cudaSuccess) ||
                    basalt::core::slot_state_init(g, slot_cap[(size_t) b], K, buf, *u, stage_ss, lo, hi, index.get(), compact) == 0) {
                    cudaGetLastError();
                    basalt::core::qsa_set_kv_lazy(false);
                    if (lazy == nullptr && !index && buf != nullptr) cudaFree(buf);
                    delete lazy;
                    size_t fb = 0, tb = 0;
                    const bool measured = basalt::core::gpu_mem_info(&fb, &tb) == cudaSuccess;
                    basalt::log::warn("basalt generate", "%d slots: slot %d's session does not fit on CUDA%d "
                                         "(%.2f GiB, %.2f GiB free); %d slot%s", o.batch, b, dev,
                                 (double) bytes / 1073741824.0, (double) fb / 1073741824.0, b, b == 1 ? "" : "s");
                    slot_limit = slot_limit_info("slot_allocation_failed", dev, bytes,
                                                 measured ? std::optional<uint64_t>(fb) : std::nullopt);
                    fit = b;
                    break;
                }
                basalt::core::qsa_set_kv_lazy(false);
                if (lazy != nullptr) {
                    u.get_deleter().arena = lazy;
                    u->kv_extra.push_back(lazy);
                    u->ple_prev[0] = u->ple_prev[1] = u->ple_token = -1;
                } else {
                    if (index) u.get_deleter().arena = index.release();
                    else u.get_deleter().buf = buf;
                    basalt::core::slot_state_zero(*u, g, nullptr);
                }
                if (compact)
                    basalt::log::info("basalt generate", "tensor slot %d CUDA%d: 12-bit device index, %llu FP32 bytes in RAM",
                                      b, dev, (unsigned long long) basalt::core::tensor_host_index_bytes(g, slot_cap[(size_t) b]));
                sessions_on_card.push_back(std::move(u));
                total += bytes;
                basalt::log::info("basalt generate", "slots: slot %d on CUDA%d holds %lld tokens (%.2f GiB)", b, dev,
                             (long long) slot_cap[(size_t) b], (double) bytes / 1073741824.0);
            }
            cudaDeviceSynchronize();
            size_t fb = 0, tb = 0;
            basalt::core::gpu_mem_info(&fb, &tb);
            basalt::log::info("basalt generate", "slots: %d slot sessions on CUDA%d (%.2f GiB in all); %.2f GiB free",
                         (int) sessions_on_card.size(), dev, (double) total / 1073741824.0, (double) fb / 1073741824.0);
        }
        for (auto& v : bslot_ss) if ((int) v.size() > fit) v.resize((size_t) fit);   // the same count on every stage
        if (tp_on && fit < o.batch)
            basalt::log::warn("basalt generate", "tensor: %d of %d planned slots remain after allocation (%s)",
                              fit, o.batch, slot_limit.c_str());
        if (fit < 1) {
            basalt::log::warn("basalt generate", "slots are off: no slot session fits (a smaller "
                                 "--max-context, or KV streaming, --kv-resident, makes them smaller)");
            bslot_ss.clear();
            slot_cap.clear();
            o.batch = 0;
            slot0_is_solo = false;
            slot0_shared = false;
            cli::narrow_kv_window_to_sessions(o);   // as above: the one window left fits the KV that was sized
        } else {
            o.batch = fit;
            cli::narrow_kv_window_to_sessions(o);   // one slot left is the solo window again: it must fit too
            for (size_t k = 0; k < bslot_ss.size(); ++k)   // every slot session's state, the solo one's included
                for (int b = 0; b < o.batch; ++b)
                {
                    if (k > 0 && b == 0 && slot0_shared) continue;   // the stage's own session, reported with the stage
                    // what the slot backs now: its state, unless that is a range its first request maps, and its cells
                    const SlotSession& u = bslot_ss[k][(size_t) b];
                    const uint64_t sb = u.get_deleter().arena != nullptr ? 0
                        : basalt::core::slot_state_bytes(g, slot_cap[(size_t) b], k == 0 ? 0 : stages[k - 1]->lb,
                                                         k == 0 ? (multi_gpu ? split_at[0] : -1) : stages[k - 1]->le);
                    basalt::core::LoadProgress::kv(
                        basalt::core::LoadProgress::cuda(k == 0 ? 0 : stages[k - 1]->dev),
                        sb + basalt::core::session_kv_mapped_bytes(*u), slot_cap[(size_t) b], "slot");
                }
            slot_cap.resize((size_t) fit);
            // the sessions' VRAM is the expert cache's: say what it costs (the slots carved on CUDA0 may be fewer than
            // were first carved when a later stage ran out)
            uint64_t kept = 0;
            for (int b = slot0_shared ? 1 : 0; b < o.batch; ++b)
                if (bslot_ss[0][(size_t) b].get_deleter().arena == nullptr)
                    kept += basalt::core::slot_state_bytes(g, slot_cap[(size_t) b], 0, multi_gpu ? split_at[0] : -1);
            slot_kv_cuda0 = kept;
            const uint64_t per_slot = basalt::core::slot_state_bytes(g, slot_cap[0], 0, multi_gpu ? split_at[0] : -1);
            if (o.tensor_compact) {
                const auto extra = basalt::core::tensor_compact_bytes(g, slot_cap[0]);
                basalt::log::info("basalt generate", "%d slots: %.2f GiB for the first and %.2f GiB per extra slot "
                                  "at full length on each card", o.batch, (double) per_slot / 1073741824.0,
                                  (double) extra / 1073741824.0);
            } else basalt::log::info("basalt generate", "%d slots: %.2f GiB of KV cache and state per slot (%lld tokens), "
                                 "%.2f GiB in all; the slots beyond the solo one take %.2f GiB of VRAM on CUDA0 that "
                                 "the expert cache would otherwise hold", o.batch, (double) per_slot / 1073741824.0,
                         (long long) slot_cap[0], (double) (per_slot * (uint64_t) o.batch) / 1073741824.0,
                         (double) kept / 1073741824.0);
        }
    }

    if (o.serve && !slot_limit.empty()) std::printf("INFO %s\n", slot_limit.c_str());

    // the drafter's K/V is elastic like the sessions' (MtpDrafter::load keeps it whole with a K/V per batch slot)
    basalt::core::qsa_set_kv_elastic(kv_floor);
    if (!slot0_shared)
        basalt::core::LoadProgress::kv(basalt::core::LoadProgress::cuda(0),
                                       solo_kv_bytes + basalt::core::session_kv_mapped_bytes(ss), o.max_context);
    // Secure MTP's CUDA0 allocations before the large host arena is registered with both CUDA contexts: the driver can
    // refuse the draft weights after mapping tens of GiB of host pages.
    basalt::core::MtpDrafter mtp;
    if (!o.mtp.empty()) {
        if (o.spec < 2) o.mtp.clear();
        if (!o.mtp.empty()) mtp.set_prompt_len((int64_t) o.tokens.size());
        if (o.batch > 0) mtp.set_stores(o.batch, slot_cap, kv_floor > 0);   // a draft K/V per batch slot, backed with the slot's cells
        // the draft layer is the canonical model's MTP head (all its experts) even when the target is pruned: the model's
        // widths with the drafter's own expert count; `static` because MtpDrafter keeps a reference
        static basalt::core::ModelGeometry draft_geometry;
        const basalt::core::ModelGeometry& mtp_base_g = tp_on ? context.tp->g_full : g;
        draft_geometry = basalt::core::MtpDrafter::draft_geometry(basalt::core::MtpFiles::from(srcs), mtp_base_g);
        // say before the load that the draft layer is short of VRAM and what leaves it room: the cache is sized
        // before this, and a tight card can leave it nothing
        uint64_t mtp_load_u = 0;
        std::string perr;
        size_t free_b = 0, total_b = 0;
        if (basalt::core::MtpDrafter::plan_bytes(basalt::core::MtpFiles::from(srcs), draft_geometry, mtp_load_u, perr) &&
            mtp_load_u > 0 && basalt::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess &&
            (uint64_t) free_b < mtp_load_u)
            basalt::log::warn("basalt generate", "the draft layer's load needs %lld MiB and %lld MiB is free on this "
                                 "card; a smaller --expert-cache or a larger --vram-reserve-mib leaves it room",
                         (long long) (mtp_load_u >> 20), (long long) (free_b >> 20));
        // with a layer split across GPUs the drafter stays on CUDA0 (the fastest card) and reads the last stage's
        // residual rows through a relay
        // the drafter's rows follow the verify window: a draft carries the window's rows, so the row buffers hold the
        // window's width (spec, bounded by kVerifySegMaxT); the chain past them stays within kMtpChainMax
        if (!o.mtp.empty() && !mtp.load(basalt::core::MtpFiles::from(srcs), draft_geometry, ss, o.spec, *context.reads, err, o.mtp_window)) {
            basalt::log::error("basalt generate", "%s%s (the draft layer's load needs %lld MiB; a smaller "
                                                 "--expert-cache or a larger --vram-reserve-mib leaves it room)",
                         err.c_str(), vram_free_note().c_str(), (long long) (mtp_load_u >> 20));
            return 1;
        }
        mtp.set_ple_session(&ss);
        // a slot's draft K/V ring is backed and given back with its cells (the solo session's, with its floor)
        if (o.batch > 0 && kv_floor > 0 && mtp.main_store() > 0) {
            for (int b = 0; b < o.batch; ++b)
                if (basalt::core::KvArena* a = mtp.store_arena(b)) bslot_ss[0][(size_t) b]->kv_extra.push_back(a);
            if (basalt::core::KvArena* a = mtp.store_arena(mtp.main_store())) {
                ss.kv_extra.push_back(a);
                if (!a->map(std::min<int64_t>(kv_floor, ss.max_cells), err)) { basalt::log::error("basalt generate", "%s", err.c_str()); return 1; }
            }
        }
    }
    // the block drafter (the pack's dflash2 section) in place of the MTP: one ring set per slot
    basalt::core::Dflash2Drafter dflash2;
    if (!o.dflash2.empty() && o.spec >= 2) {
        // tensor mode: the drafter runs whole on rank 0, from rank 0's taps (the stream is replicated on both ranks)
        const basalt::core::ModelGeometry& df_g = tp_on ? context.tp->g_full : g;
        if (!dflash2.load(srcs.dflash2, srcs.mtp_draft_vocab, model_file.meta(), df_g, std::max(o.batch, 1),
                          basalt::models::qwen4exp::window_rows(o), err, multi_gpu)) {
            basalt::log::error("basalt generate", "%s%s", err.c_str(), vram_free_note().c_str());
            return 1;
        }
    }
    const bool df_on = dflash2.on();
    // the DMTP drafter (the pack's dmtp section): the MTP's T1 plus a block for T2..T7; one ring set per slot
    basalt::core::DmtpDrafter dmtp;
    const bool dm_on = !o.dmtp.empty() && o.spec >= 2;
    basalt::core::DmtpConfig dm_config;
    if (dm_on) {
        const int slots = std::max(o.batch, 1);
        const int64_t cells = std::min(o.max_context, (int64_t) 262144);
        const auto format = basalt::core::dmtp_weights_of(o.dmtp_weights);
        auto prepare = [&, slots, cells, format](std::string& why) {
            const bool loaded = dmtp.load(srcs.dmtp, srcs.mtp_draft_vocab, model_file.meta(), g, slots, cells, format, why);
            srcs.dmtp.held.reset();
            return loaded;
        };
        // Only the automatic, single-card cache can reserve the draft weights before
        // they are allocated. Its sizing still needs the head's binding geometry.
        if (!g.dense() && !multi_gpu && o.peer_device < 1 && o.expert_cache < 0 && slots == 1) {
            if (!basalt::core::DmtpConfig::from_meta(model_file.meta(), g, srcs.dmtp.bytes, dm_config, err))
                return fatal_start_error(err);
            context.dmtp_config = &dm_config;
            context.dmtp_bytes = basalt::core::DmtpDrafter::plan_bytes(dm_config, g, slots, srcs.dmtp.bytes, 0, cells, format);
            context.prepare_dmtp = prepare;
        } else {
            if (!prepare(err)) return fatal_start_error(err + vram_free_note());
            context.dmtp_config = &dmtp.config();
        }
    }
    kv_elastic_guard.reset();   // every later state: whole
    const bool mtp_on = !o.mtp.empty();
    const basalt::core::QsaState* const mtp_kv = mtp_on ? &mtp.kv_state() : nullptr;   // the draft layer's K/V, if any
    // THE HEAD BEFORE THE CACHE, AND BEFORE THE ARENA.  The expert cache takes what is free minus the reserve, so
    // everything allocated after it comes out of the reserve.  Loaded first, the cache is sized around the native
    // head, and the head is not refused after the expert arena has registered tens of GiB of host pages, like the
    // drafter above.
    const basalt::core::WeightRef* wo = wt.find("output.weight");
    if (wo == nullptr) { basalt::log::error("basalt generate", "output.weight is missing"); return 1; }
    const int64_t n_vocab = wo->ne1;
    // --grammar on: the token texts the grammar walks, read from the pack's tokenizer files
    std::optional<basalt::program::grammar::PackVocab> grammar_vocab;
    if (o.serve && o.grammar) {
        std::vector<uint8_t> vj, tj;
        std::string gerr;
        basalt::program::grammar::PackVocab pv;
        if (!basalt::core::read_range(model_file.range("tokenizer/vocab.json"), vj, gerr) ||
            !basalt::core::read_range(model_file.range("tokenizer/token_type.json"), tj, gerr))
            return fatal_start_error("--grammar on: the pack has no tokenizer files: " + gerr);
        std::vector<int32_t> ends;
        for (int64_t e : o.eos_ids) ends.push_back((int32_t) e);
        if (!basalt::program::grammar::vocab_from_pack(std::string_view((const char*) vj.data(), vj.size()),
                                                       std::string_view((const char*) tj.data(), tj.size()),
                                                       (size_t) n_vocab, ends, pv, gerr))
            return fatal_start_error("--grammar on: " + gerr);
        grammar_vocab = std::move(pv);
    }
    basalt::core::NativeHead native_head;
    basalt::core::NativeHead mtp_head;   // a layer split: the drafter's copy of the head on CUDA0
    if (multi_gpu && (mtp_on || df_on)) {
        if (!mtp_head.load(o.native_shards, *context.model_file, g.n_embd, n_vocab, *context.reads, err)) {
            basalt::log::error("basalt generate", "%s%s", err.c_str(), vram_free_note().c_str());
            return 1;
        }
        context.after->push_back([&mtp_head](std::string& e) {
            const basalt::core::OnDevice on(0);
            return mtp_head.finish(e);
        });
    }
    if (!multi_gpu) {   // a layer split's head is on its last stage
        const auto head_t0 = std::chrono::steady_clock::now();
        if (!native_head.load(o.native_shards, *context.model_file, g.n_embd, n_vocab, *context.reads, err)) {
            basalt::log::error("basalt generate", "%s%s", err.c_str(), vram_free_note().c_str());
            return 1;
        }
        context.after->push_back([&native_head](std::string& e) {
            const basalt::core::OnDevice on(0);
            return native_head.finish(e);
        });
        basalt::log::info("basalt generate", "native head: %s, %llu bytes, in %.1f s",
                     native_head.i8p() != nullptr ? "int8 rows (bit planes)" : basalt::ggml_type_name((uint32_t) native_head.type()),
                     (unsigned long long) native_head.weight_bytes(),
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - head_t0).count());
        if (tp_on) {
            auto& tp = *context.tp;
            const basalt::core::Json* rec = model_file.meta().get("head_i8");
            const basalt::core::FileRange hr = model_file.range("head_i8");
            if (native_head.i8p() == nullptr || rec == nullptr || hr.empty() || rec->get("scales_offset") == nullptr) {
                basalt::log::error("basalt generate", "TP=2 requires an int8 LM head (head_i8)");
                return 1;
            }
            // the vocab split in two halves on a 128-row boundary: rank 0 keeps the full head_i8 (for DFlash 2) and
            // computes [0, r0), rank 1 loads [r0, n_vocab)
            tp.head_r0 = (int) (((n_vocab / 2) / 128) * 128);
            tp.head_r1 = (int) n_vocab - tp.head_r0;
            const uint64_t slice_bytes = basalt::kernels::w8a8_plane_bytes(tp.head_r1, (int) g.n_embd);
            const int max_t = std::max(basalt::kernels::verify_window_rows(o.batch, o.spec), 64);
            const basalt::core::OnDevice on1(tp.dev);
            if (cudaMalloc(&tp.head_w, slice_bytes) != cudaSuccess ||
                cudaMalloc((void**) &tp.head_logits, (size_t) max_t * (size_t) tp.head_r1 * sizeof(float)) != cudaSuccess ||
                (tp.link == basalt::kernels::TpLink::Host &&
                 cudaHostAlloc((void**) &tp.head_xfer, (size_t) max_t * (size_t) tp.head_r1 * sizeof(float),
                               cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess)) {
                basalt::log::error("basalt generate", "TP=2 rank 1: no room for head_i8 slice (%.1f MiB)",
                                   (double) slice_bytes / 1048576.0);
                return 1;
            }
            const int file = context.reads->file(hr);
            const uint64_t codes_bytes = (uint64_t) tp.head_r1 * (uint64_t) g.n_embd;
            basalt::core::LoadItem c;
            c.file = file;
            c.off = hr.offset + (uint64_t) tp.head_r0 * (uint64_t) g.n_embd;
            c.bytes = codes_bytes;
            c.dev = tp.head_w;
            c.device = tp.dev;
            context.reads->add(c);
            basalt::core::LoadItem sc = c;
            sc.off = hr.offset + rec->get("scales_offset")->u64() + (uint64_t) tp.head_r0 * 4;
            sc.bytes = (uint64_t) tp.head_r1 * 4;
            sc.dev = static_cast<uint8_t*>(tp.head_w) + ((codes_bytes + 15) & ~15ull);
            context.reads->add(sc);
            context.after->push_back([&tp, n_embd = (int) g.n_embd](std::string& e) {
                const basalt::core::OnDevice on(tp.dev);
                basalt::kernels::i8p_pack(tp.head_w, n_embd, tp.head_r1, nullptr);
                if (cudaDeviceSynchronize() != cudaSuccess) {
                    e = "TP=2 rank 1: the int8 head's bit planes failed";
                    return false;
                }
                return true;
            });
            basalt::log::info("basalt generate", "TP=2 LM head split: rank 0 [0, %d), rank 1 [%d, %lld) (%.1f MiB on CUDA%d)",
                              tp.head_r0, tp.head_r0, (long long) n_vocab, (double) slice_bytes / 1048576.0, tp.dev);
        }
    }
    std::vector<float> logits((size_t) n_vocab);
    float* d_logits = nullptr;
    if (cudaMalloc(&d_logits, (size_t) n_vocab * 4) != cudaSuccess) {
        (void) cudaGetLastError();
        basalt::log::error("basalt generate", "the logits buffer failed%s", vram_free_note().c_str());
        return 1;
    }


    context.stages = &stages;
    context.last_st = &last_st;
    context.stage_of = stage_of;
    context.profile_all = &profile_all;
    context.kv_floor = &kv_floor;
    context.bslot_ss = &bslot_ss;
    context.slot_cap = &slot_cap;
    context.slot_kv_cuda0 = &slot_kv_cuda0;
    context.slot0_is_solo = &slot0_is_solo;
    context.mtp = &mtp;
    context.mtp_on = &mtp_on;
    context.mtp_kv = &mtp_kv;
    context.n_vocab = &n_vocab;
    context.grammar_vocab = &grammar_vocab;
    context.native_head = &native_head;
    context.mtp_head = &mtp_head;
    context.dflash2 = &dflash2;
    context.df_on = &df_on;
    context.dmtp = &dmtp;
    context.dm_on = &dm_on;
    context.d_logits = &d_logits;
    return sources(context);
}

}
