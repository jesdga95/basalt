#include "basalt/models/qwen4exp/loop_hooks.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/card_link.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "context.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/stq_dense.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include <cuda_runtime.h>
#include "basalt/models/qwen4exp/decode/dflash2.hpp"
#include "basalt/models/qwen4exp/decode/dmtp.hpp"

namespace basalt::models::qwen4exp::generate {


int weights(Context& context) {
    auto& o = *context.o;
    auto& srcs = *context.srcs;
    auto& pack_files = *context.pack_files;
    auto& multi_gpu = *context.multi_gpu;
    auto& err = *context.err;
    auto& g = *context.g;
    auto& K = *context.K;
    auto& skip = *context.skip;
    auto& hc8_names = *context.hc8_names;
    auto& pool_bytes = *context.pool_bytes;

    // ---- the model's bytes from the model file's tables: the dense weights, the 8-bit copies, the draft layer, the head
    // and every expert (what the RAM and VRAM checks below weigh; the start's total is what its pass places).
    uint64_t model_bytes = 0, expert_total_bytes = 0, cuda0_fixed_bytes = 0;   // the latter: all but the cache fill
    for (int64_t l = 0; l < g.n_layers; ++l)
        expert_total_bytes += basalt::kernels::cpu::expert_layout().layer_total_bytes(l);
    // The default expert mode copies every expert into RAM and keeps it there, so a machine that cannot hold them
    // would swap until it froze.  Refuse before anything is allocated.  (A shared arena may already be in RAM.)
    if (!o.mmap_experts && o.shared_expert_arena.empty()) {
        bool known = false;
        const uint64_t budget = basalt::platform::ram_budget(&known);
        if (known && expert_total_bytes > budget) {
            basalt::log::error("basalt", "the experts need %.1f GiB of RAM, %.1f GiB can be pinned; use "
                                 "--resident-experts or --mmap-experts",
                         (double) expert_total_bytes / 1073741824.0,
                         (double) budget / 1073741824.0);
            return 1;
        }
    }
    // CUDA0's int8 projections: those of its layers (a layer split: those before the first stage's) and any outside a layer
    const DenseI8& dense_i8 = *context.dense_i8;
    // CUDA0's dense STQ-Trellis projections (meta.dense_stq): the same layers' and outside-a-layer rule
    const DenseStq& dense_stq = *context.dense_stq;
    const bool tp_on = context.tp != nullptr && context.tp->active;
    const int64_t i8_hi = multi_gpu ? (*context.split_at)[0] : g.n_layers;
    uint64_t dense_bytes = 0, mtp_bytes = 0;
    basalt::core::NativeHead::Form head_form;
    std::set<std::string> index_names;
    for_each_index_name(pack_files.index, [&](const std::string& n) { index_names.insert(n); });
    const bool planned =
        basalt::core::NativeDense::plan_bytes(o.native_shards, true, 0, -1, dense_bytes, err) &&
        basalt::core::NativeHead::plan_form(o.native_shards, *context.model_file, head_form, err) &&
        (o.mtp.empty() || o.spec < 2 ||
         basalt::core::MtpDrafter::plan_bytes(basalt::core::MtpFiles::from(srcs),
                                              basalt::core::MtpDrafter::draft_geometry(basalt::core::MtpFiles::from(srcs), g),
                                              mtp_bytes, err));
    const uint64_t head_bytes = head_form.bytes();
    uint64_t df_bytes = 0;
    if (planned && !o.dflash2.empty() && o.spec >= 2) {
        basalt::core::Dflash2Config dc;
        if (!basalt::core::Dflash2Config::from_meta(context.model_file->meta(), g, srcs.dflash2.bytes, dc, err)) {
            basalt::log::error("basalt generate", "%s", err.c_str());
            return 1;
        }
        df_bytes = basalt::core::Dflash2Drafter::plan_bytes(dc, g, std::max(o.batch, 1),
                                                            basalt::models::qwen4exp::window_rows(o), srcs.dflash2.bytes,
                                                            head_bytes);
    }
    // the DMTP drafter's bytes: the full-attention rings hold the context ceiling, capped at 262144 cells (v1)
    uint64_t dm_bytes = 0;
    if (planned && !o.dmtp.empty() && o.spec >= 2) {
        basalt::core::DmtpConfig dc;
        if (!basalt::core::DmtpConfig::from_meta(context.model_file->meta(), g, srcs.dmtp.bytes, dc, err)) {
            basalt::log::error("basalt generate", "%s", err.c_str());
            return 1;
        }
        dm_bytes = basalt::core::DmtpDrafter::plan_bytes(dc, g, std::max(o.batch, 1), srcs.dmtp.bytes, head_bytes,
                                                         std::min(o.max_context, (int64_t) 262144),
                                                         basalt::core::dmtp_weights_of(o.dmtp_weights));
    }
    if (planned) {
        // a layer split loads each stage's layers (the dense bytes partition) and the drafter's own copy of the head
        const bool draft_head = multi_gpu && !o.mtp.empty() && o.spec >= 2;
        context.cuda0_post_sessions_bytes =
            mtp_bytes + (multi_gpu ? (draft_head ? head_bytes : 0) : head_bytes) + df_bytes + dm_bytes;
        cuda0_fixed_bytes = pool_bytes + dense_bytes + head_bytes + (draft_head ? head_bytes : 0) + mtp_bytes + df_bytes +
                            dm_bytes +
                            (tp_on ? dense_i8.bytes_tp2(g) : dense_i8.bytes(0, i8_hi, true)) +
                            (tp_on ? 0 : dense_stq.bytes(0, i8_hi, true)) +
                            basalt::core::Verifier::hc8_plan_bytes(
                                [&](const std::string& n) {
                                    return basalt::core::hc_fp8_loaded() ? n.rfind("blk.", 0) != 0 || std::atoll(n.c_str() + 4) < i8_hi
                                                           : index_names.count(n) > 0;
                                }, g);
        model_bytes = cuda0_fixed_bytes + expert_total_bytes;
    } else {
        basalt::log::warn("basalt generate", "the model's size not computed: %s", err.c_str());
    }
    void* arena = nullptr;
    if (const cudaError_t ce = cudaMalloc(&arena, pool_bytes); ce != cudaSuccess) {
        // the arena is the first large allocation and its size does not depend on the context, so what is
        // missing is held by something else: say how much was free
        cudaGetLastError();
        size_t free_b = 0, total_b = 0;
        basalt::core::gpu_mem_info(&free_b, &total_b);
        basalt::log::error("basalt generate", "cudaMalloc(%llu) for the weight arena failed (%s): %llu MiB of %llu "
                             "MiB VRAM free on this GPU. The arena is allocated first, before the KV and expert "
                             "caches: another program (or an engine that is still exiting) holds the rest - "
                             "nvidia-smi / rocm-smi lists them",
                     (unsigned long long) pool_bytes, cudaGetErrorString(ce), (unsigned long long) (free_b >> 20),
                     (unsigned long long) (total_b >> 20));
        return 1;
    }
    auto load_t0 = std::chrono::steady_clock::now();
    auto load_s = [&] {
        const auto t = std::chrono::steady_clock::now();
        const double s = std::chrono::duration<double>(t - load_t0).count();
        load_t0 = t;
        return s;
    };
    basalt::core::WeightTable wt;
    if (!wt.load(pack_files, arena, pool_bytes, err, skip.empty() ? nullptr : &skip, true, context.reads)) {
        return fatal_start_error(err);
    }
    // the 2048-wide shape's hyper-connection down and up matrices: the pack's FP8 copies, their only form
    if (basalt::core::hc_fp8_loaded() && !basalt::core::hc_fp8_place(wt, 0, i8_hi, nullptr, *context.reads, err))
        return fatal_start_error(err);
    // every tensor's shape and engine form against what the kernels read (skipped rows keep their metadata)
    if (!basalt::core::check_all(wt, g, err)) {
        return fatal_start_error(o.model + ": " + err);
    }
    basalt::log::info("basalt generate", "%llu MiB of weights from %s laid out in %.1f s (%zu tensors "
                         "skipped: served from the source tensors)",
                 (unsigned long long) (pool_bytes >> 20), o.model.c_str(), load_s(), skip.size());
    if (!hc8_names.empty()) {
        // the matrices held only as 8-bit copies are registered from the model file's table
        for (const std::string& n : hc8_names) {
            const basalt::core::WeightRef* r0 = wt.find(n);
            const void* q = r0 ? basalt::core::hc8_table_adopt(n, nullptr, (int) r0->ne1, (int) r0->ne0, *context.reads) : nullptr;
            if (q == nullptr || !wt.rebind(n, q)) {
                basalt::log::error("basalt generate", "hc8: no 8-bit copy of %s", n.c_str());
                return 1;
            }
        }
        for (const auto& kv : wt.all())   // the injections stay bf16 in the arena, with copies beside them
            if (kv.first.ends_with("_inject.weight") && kv.first.find(".hc_") != std::string::npos && kv.second.data &&
                basalt::core::hc8_table_adopt(kv.first, (const uint16_t*) kv.second.data, (int) kv.second.ne1,
                                              (int) kv.second.ne0, *context.reads) == nullptr) {
                basalt::log::error("basalt generate", "hc8: no 8-bit copy of %s", kv.first.c_str());
                return 1;
            }
        basalt::log::info("basalt hc8", "%zu hyper-connection matrices held only as 8-bit copies (%.0f MiB of copies) "
                             "in %.1f s",
                     hc8_names.size(), (double) basalt::kernels::hc8_bytes() / 1048576.0, load_s());
    }

    basalt::core::NativeDense native_dense;
    {
        if (!native_dense.load(o.native_shards, wt, err, true, 0, -1, nullptr, 0, context.reads)) {
            basalt::log::error("basalt generate", "native dense projections: %s", err.c_str());
            return 1;
        }
        basalt::log::info("basalt generate", "%zu native projection matrices, %.2f MiB of weights, in %.1f s",
                     native_dense.tensor_count(), (double) native_dense.weight_bytes() / (1024.0 * 1024.0), load_s());
    }

    // the projections' int8 form (meta.dense_i8): per tensor int8 codes [out][in] and FP32 row scales [out], CUDA0's
    // layers' read into one block of VRAM (or TP=2 sharded across rank 0 and rank 1)
    if (!dense_i8.empty() && !tp_on) {
        const uint64_t bytes = dense_i8.bytes(0, i8_hi, true);
        void* block = nullptr;
        if (bytes > 0 && cudaMalloc(&block, bytes) != cudaSuccess) {
            basalt::log::error("basalt generate", "dense_i8: no room for %.0f MiB of int8 projections", (double) bytes / 1048576.0);
            return 1;
        }
        // the int8-row matrices' shared activation scratch (WeightRef::native_q8_1), as wide as the widest input
        void* i8_q8_1 = nullptr;
        if (cudaMalloc(&i8_q8_1, basalt::kernels::native_q8_1_bytes(8192)) != cudaSuccess) {
            basalt::log::error("basalt generate", "dense_i8: no room for the activation scratch");
            return 1;
        }
        int dev = 0;
        cudaGetDevice(&dev);
        if (!dense_i8.place(*context.model_file, wt, (uint8_t*) block, 0, i8_hi, true, dev, i8_q8_1, *context.reads, err)) {
            basalt::log::error("basalt generate", "%s", err.c_str());
            return 1;
        }
        basalt::log::info("basalt generate", "dense_i8: %.0f MiB of int8 projections", (double) bytes / 1048576.0);
    }

    // the dense STQ-Trellis projections (meta.dense_stq): the same scheme as the int8 copies - one block of VRAM for
    // CUDA0's layers - plus the single-token decode scratch they share on that card's ordered stream
    void* stq_block = nullptr;
    void* stq_scratch_base = nullptr;
    basalt::kernels::StqDecodeScratch stq_sc;
    if (!dense_stq.empty() && !tp_on) {
        const uint64_t bytes = dense_stq.bytes(0, i8_hi, true);
        int64_t stq_in = 0, stq_out = 0;
        dense_stq.max_dims(0, i8_hi, true, stq_in, stq_out);
        // one row per call: a dual gate+up call writes two input planes (twice the widest input, the model's n_embd),
        // a single-matrix call one (the widest STQ input, the FFN's down its n_ff); inner_u holds any call's output
        // rows - the SwiGLU pair, the down's n_embd - and the F-wide gate+up pair
        const int64_t max_k = std::max<int64_t>({2 * std::max<int64_t>(stq_in, g.n_embd), g.n_ff, g.shared_ff});
        const int64_t max_out = std::max<int64_t>({stq_out, g.n_embd, g.n_ff, g.shared_ff});
        const size_t sc_bytes = basalt::kernels::stq_decode_scratch_bytes(1, max_k, max_out);
        if ((bytes > 0 && cudaMalloc(&stq_block, bytes) != cudaSuccess) ||
            cudaMalloc(&stq_scratch_base, sc_bytes) != cudaSuccess) {
            cudaGetLastError();
            basalt::log::error("basalt generate", "dense_stq: no room for %.0f MiB of STQ-Trellis projections",
                               (double) bytes / 1048576.0);
            return 1;
        }
        basalt::kernels::stq_decode_scratch_init(stq_sc, stq_scratch_base, 1, max_k, max_out);
        int dev = 0;
        cudaGetDevice(&dev);
        if (!dense_stq.place(*context.model_file, wt, (uint8_t*) stq_block, 0, i8_hi, true, dev, &stq_sc, *context.reads,
                             err)) {
            basalt::log::error("basalt generate", "%s", err.c_str());
            return 1;
        }
        basalt::log::info("basalt generate", "dense_stq: %.1f MiB of STQ-Trellis projections (%zu tensors)",
                          (double) bytes / 1048576.0, dense_stq.tensors().size());
    }

    // ---- 2-GPU Tensor Parallelism (gpu-mode tensor): pick the link (P2P or host memory), load Rank 1 weights, shard dense_i8 and
    // GDN arena weights across Rank 0 and Rank 1, and switch `g` to the per-rank sharded geometry.
    if (tp_on) {
        auto& tp = *context.tp;
        // rank 1's context spins on its waits and maps host memory, as rank 0's (an already created context keeps its
        // flags: mapped host memory is always on with unified addressing)
        const cudaError_t init = cudaInitDevice(tp.dev, cudaDeviceScheduleSpin | cudaDeviceMapHost, 0);
        (void) cudaGetLastError();
        if (init != cudaSuccess && init != cudaErrorSetOnActiveProcess) {
            basalt::log::error("basalt generate", "gpu-mode tensor: CUDA%d could not start: %s", tp.dev, cudaGetErrorString(init));
            return 1;
        }
        if (!basalt::kernels::tp_link_choose(0, tp.dev, o.tensor_link, tp.link, err)) {
            basalt::log::error("basalt generate", "%s", err.c_str());
            return 1;
        }
        // both ranks size their window products from rank 0's SM count: the same slices, so the same bits and
        // workspace on two different cards
        basalt::kernels::wgemm::plan_device(0);
        if (tp.link == basalt::kernels::TpLink::P2P) {
            for (const auto& [a, b] : {std::pair<int, int>{0, tp.dev}, std::pair<int, int>{tp.dev, 0}}) {
                if (!basalt::core::enable_peer_access_pair(a, b)) {
                    basalt::log::error("basalt generate",
                                       "gpu-mode tensor: CUDA%d could not open verified peer access to CUDA%d", a, b);
                    return 1;
                }
            }
        }
        {
            // the start line names both cards; with two different ones, the one with less memory bandwidth sets the
            // pace of every step (each waits for the other at every all-reduce)
            const auto& c0 = o.gpus.cards[0];
            const auto& c1 = o.gpus.cards[1];
            std::string pace;
            if (c0.info.name != c1.info.name && c0.info.mem_gbps > 0 && c1.info.mem_gbps > 0)
                pace = ", paced by " + (c0.info.mem_gbps < c1.info.mem_gbps ? c0 : c1).label;
            basalt::log::info("basalt generate", "gpu-mode tensor: %s and %s link over %s%s%s", c0.label.c_str(),
                              c1.label.c_str(), basalt::kernels::tp_link_name(tp.link),
                              o.tensor_link.empty() ? "" : " (--diag-tensor-link)", pace.c_str());
        }
        {
            const basalt::core::OnDevice on1(tp.dev);
            if (cudaMalloc(&tp.arena, pool_bytes) != cudaSuccess ||
                !tp.wt.load(pack_files, tp.arena, pool_bytes, err, skip.empty() ? nullptr : &skip, true, context.reads)) {
                basalt::log::error("basalt generate", "TP=2 rank 1 weight arena: %s", err.empty() ? "cudaMalloc failed" : err.c_str());
                return 1;
            }
            if (basalt::core::hc_fp8_loaded() &&
                !basalt::core::hc_fp8_place(tp.wt, 0, g.n_layers, nullptr, *context.reads, err)) {
                basalt::log::error("basalt generate", "TP=2 rank 1 hc_fp8: %s", err.c_str());
                return 1;
            }
            if (!tp.dense.load(o.native_shards, tp.wt, err, true, 0, -1, nullptr, 0, context.reads)) {
                basalt::log::error("basalt generate", "TP=2 rank 1 native dense: %s", err.c_str());
                return 1;
            }
            if (!basalt::core::Verifier::prepare_hc8(tp.wt, g, *context.reads, err)) {
                basalt::log::error("basalt generate", "TP=2 rank 1 hc8: %s", err.c_str());
                return 1;
            }
            if (cudaStreamCreateWithFlags(&tp.stream, cudaStreamNonBlocking) != cudaSuccess) {
                basalt::log::error("basalt generate", "TP=2 rank 1 stream creation failed");
                return 1;
            }
        }
        // Shard dense_i8 across Rank 0 and Rank 1
        const uint64_t bytes = dense_i8.bytes_tp2(tp.g_full);
        void* block0 = nullptr;
        void* i8_q8_1_0 = nullptr;
        if (cudaMalloc(&block0, bytes) != cudaSuccess ||
            cudaMalloc(&i8_q8_1_0, basalt::kernels::native_q8_1_bytes(8192)) != cudaSuccess) {
            basalt::log::error("basalt generate", "TP=2 rank 0 dense_i8: no room for %.0f MiB", (double) bytes / 1048576.0);
            return 1;
        }
        {
            const basalt::core::OnDevice on1(tp.dev);
            if (cudaMalloc(&tp.i8, bytes) != cudaSuccess ||
                cudaMalloc(&tp.i8_q8_1, basalt::kernels::native_q8_1_bytes(8192)) != cudaSuccess) {
                basalt::log::error("basalt generate", "TP=2 rank 1 dense_i8: no room for %.0f MiB", (double) bytes / 1048576.0);
                return 1;
            }
        }
        if (!dense_i8.place_tp2_pair(*context.model_file, wt, (uint8_t*) block0, i8_q8_1_0,
                                     tp.wt, (uint8_t*) tp.i8, tp.i8_q8_1, tp.g_full, *context.reads, err)) {
            basalt::log::error("basalt generate", "%s", err.c_str());
            return 1;
        }
        // Switch geometry to sharded per-rank TP=2 dimensions
        g = tp2_geometry(tp.g_full);
        // Once the dense arenas land in place_start, D2D-slice the small GDN arena weights on both ranks and verify shapes
        context.after->push_back([&wt, &tp, &g](std::string& e) {
            if (!tp2_shard_arena_weights(wt, tp.g_full, 0, 0, tp.shard_buf0, e)) return false;
            if (!tp2_shard_arena_weights(tp.wt, tp.g_full, 1, tp.dev, tp.shard_buf1, e)) return false;
            if (!basalt::core::check_all(wt, g, e)) { e = "TP=2 rank 0 shape check: " + e; return false; }
            if (!basalt::core::check_all(tp.wt, g, e)) { e = "TP=2 rank 1 shape check: " + e; return false; }
            return true;
        });
        basalt::log::info("basalt generate", "TP=2: sharded dense_i8 (%.0f MiB/GPU), GDN %lldK/%lldV, QSA %lldQ/%lldKV, shared_ff %lld",
                          (double) bytes / 1048576.0, (long long) g.ssm_k_heads, (long long) g.ssm_v_heads,
                          (long long) g.n_head, (long long) g.n_head_kv, (long long) g.ffn_width());
    }

    // The fused hyper-connection read needs the layout where R lags by one pending write; the per-stage measurement
    // needs the unfused layout of R.
    basalt::core::layer_set_fused_gr(!o.gpu_stages && !o.stage_timing);
    // The vision path: every rope kernel reads a cell's (t, h, w) from this table (basalt/kernels/mrope.hpp).  It is
    // the identity until an image request, and it is set here, before any CUDA graph captures a rope kernel.
    int32_t* d_mrope = nullptr;
    std::vector<int32_t> mrope_host;
    if (o.vision) {
        // one row range of the table per slot that holds an image conversation, after the identity range that every
        // other slot's rows read (a slot's rotary positions are staged as its range's offset + cell, see
        // Verifier::set_slot_rope_offset)
        const int64_t cells = o.max_context + 64;
        const int64_t ranges = 1 + std::min<int64_t>(std::max(o.batch, 1), basalt::kernels::kMropeSlots);
        mrope_host.resize((size_t) (cells * ranges) * 3);
        for (int64_t c = 0; c < cells * ranges; ++c)
            mrope_host[(size_t) c * 3] = mrope_host[(size_t) c * 3 + 1] = mrope_host[(size_t) c * 3 + 2] = (int32_t) (c % cells);
        if (cudaMalloc(&d_mrope, mrope_host.size() * sizeof(int32_t)) != cudaSuccess ||
            basalt::core::device_copy(d_mrope, mrope_host.data(), mrope_host.size() * sizeof(int32_t), cudaMemcpyHostToDevice) !=
                cudaSuccess) {
            basalt::log::error("basalt generate", "cannot allocate the image position table");
            return 1;
        }
        basalt::kernels::mrope_table_set(d_mrope);
        if (tp_on) {
            const basalt::core::OnDevice on1(context.tp->dev);
            if (cudaMalloc(&context.tp->mrope, mrope_host.size() * sizeof(int32_t)) != cudaSuccess ||
                basalt::core::device_copy(context.tp->mrope, mrope_host.data(), mrope_host.size() * sizeof(int32_t),
                                          cudaMemcpyHostToDevice) != cudaSuccess) {
                basalt::log::error("basalt generate", "TP=2 rank 1: image position table failed");
                return 1;
            }
            basalt::kernels::mrope_table_set(context.tp->mrope);
        }
    }
    if (context.adapters != nullptr) {   // a layer split's cards take their layers' experts once the cut is known (sessions)
        bool ok = *context.multi_gpu ? context.adapters->upload(err) : context.adapters->upload_experts(0, g.n_layers, err) && context.adapters->upload(err);
        for (const int d : o.peer_devices) {
            const basalt::core::OnDevice on(d);
            ok = ok && context.adapters->upload_experts(0, g.n_layers, err);
        }
        if (!ok) {
            basalt::log::error("basalt generate", "%s", err.c_str());
            return 1;
        }
    }
    // the looped adapter, also before session_init: the sessions carry its extra passes' state slots.  This frame lives
    // as long as the engine (the phases after it run inside it), so its tables stay until the model goes.
    basalt::model::loop::Adapter loop_adapter;
    if (context.loop_ck != nullptr) {
        std::string summary, le;
        // on the card whose stage runs the core: a layer split's later stage reads its tables from its own memory
        const int loop_dev = multi_gpu ? basalt::core::loop_device(context.loop_ck->cfg, *context.split_at, *context.split_devs,
                                                                   g.n_layers)
                                       : -1;
        {
            const basalt::core::OnDevice on(loop_dev);
            if (!basalt::core::loop_adapter_upload(*context.loop_ck, loop_adapter, summary, le)) {
                basalt::log::error("basalt generate", "%s", le.c_str());
                return 2;
            }
        }
        *context.loop_ck = {};   // the host tables are on the card now
        if (loop_dev >= 0) summary += ", on CUDA" + std::to_string(loop_dev) + " (the stage that runs the core)";
        basalt::log::info("basalt generate", "loop adapter %s", summary.c_str());
    }
    if (o.max_context < (int64_t) o.tokens.size() + o.max_new) {
        basalt::log::error("basalt generate", "--max-context %lld cannot hold %zu prompt + %lld new tokens",
                     (long long) o.max_context, o.tokens.size(), (long long) o.max_new);
        return 2;
    }

    basalt::core::SessionState ss;
    struct SessionReleaseGuard {
        basalt::core::SessionState& s;
        ~SessionReleaseGuard() {
            basalt::core::session_release(s);
            delete[] s.qsa_states;
            s.qsa_states = nullptr;
        }
    } ss_guard{ss};
    void* sbuf = nullptr;   // allocated after the layer-split search, sized to CUDA0's own layer range (the carve)
    // The engine runs its captured graphs and kernels on its own stream, not the legacy default stream: every
    // session call - `session_capture`, `session_replay`, `session_token` and `session_loop` - is handed that stream,
    // because a launch through stream 0 carries a large fixed per-launch cost.
    cudaStream_t main_stream = nullptr;
    if (cudaStreamCreateWithFlags(&main_stream, cudaStreamNonBlocking) != cudaSuccess) {
        basalt::log::error("basalt generate", "cannot create the main stream");
        return 1;
    }
    void* const main_cs = (void*) main_stream;

    basalt::core::Doorbell db;
    if (basalt::core::doorbell_init(g, K, db) == 0) {
        basalt::log::error("basalt generate", "doorbell_init failed");
        return 1;
    }
    ss.db = &db;


    context.model_bytes = &model_bytes;
    context.expert_total_bytes = &expert_total_bytes;
    context.cuda0_fixed_bytes = &cuda0_fixed_bytes;
    context.arena = &arena;
    context.wt = &wt;
    context.d_mrope = &d_mrope;
    context.mrope_host = &mrope_host;
    context.ss = &ss;
    context.loop = loop_adapter.on() ? &loop_adapter : nullptr;
    context.sbuf = &sbuf;
    context.main_stream = &main_stream;
    context.main_cs = &main_cs;
    context.db = &db;
    return vision(context);
}

}
