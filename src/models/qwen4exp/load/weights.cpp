#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "context.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include <cuda_runtime.h>
#include "basalt/models/qwen4exp/decode/dflash2.hpp"

namespace basalt::models::qwen4exp::generate {

namespace {
// The VRAM slab of the pack's int8 projections (meta.dense_i8) the model reads: those of its own tensors (the dense
// index's rows; the draft layer's are bound with it), codes and scales each 256-byte aligned.
uint64_t dense_i8_bytes(const basalt::core::Json* di, const std::set<std::string>& index_names) {
    const basalt::core::Json* tensors = di ? di->get("tensors") : nullptr;
    if (tensors == nullptr || !tensors->is_object()) return 0;
    uint64_t bytes = 0;
    for (const auto& [name, e] : tensors->members) {
        if (!index_names.count(name) || e.get("in") == nullptr || e.get("out") == nullptr) continue;
        const uint64_t in = e.get("in")->u64(), out = e.get("out")->u64();
        bytes += (in * out + 255) / 256 * 256 + (out * 4 + 255) / 256 * 256;
    }
    return bytes;
}
}  // namespace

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
        expert_total_bytes += (uint64_t) g.n_expert * basalt::kernels::cpu::expert_layout().blob_bytes(l);
    // The default expert mode copies every expert into RAM and keeps it there, so a machine that cannot hold them
    // would swap until it froze.  Refuse before anything is allocated.  (A shared arena may already be in RAM.)
    if (!o.mmap_experts && o.shared_expert_arena.empty()) {
        bool known = false;
        const uint64_t budget = basalt::platform::ram_budget(&known);
        if (known && expert_total_bytes > budget) {
            basalt::log::error("basalt", "the experts need %.1f GiB of RAM, %.1f GiB is available; use "
                                 "--resident-experts or --mmap-experts",
                         (double) expert_total_bytes / 1073741824.0,
                         (double) basalt::platform::available_memory() / 1073741824.0);
            return 1;
        }
    }
    uint64_t dense_bytes = 0, mtp_bytes = 0, head_bytes = 0;
    std::set<std::string> index_names;
    for_each_index_name(pack_files.index, [&](const std::string& n) { index_names.insert(n); });
    const bool planned =
        basalt::core::NativeDense::plan_bytes(o.native_shards, true, 0, -1, dense_bytes, err) &&
        basalt::core::NativeHead::plan_bytes(o.native_shards, head_bytes, err) &&
        (o.mtp.empty() || o.spec < 2 ||
         basalt::core::MtpDrafter::plan_bytes(basalt::core::MtpFiles::from(srcs),
                                              basalt::core::MtpDrafter::draft_geometry(basalt::core::MtpFiles::from(srcs), g),
                                              mtp_bytes, err));
    uint64_t df_bytes = 0;
    if (planned && !o.dflash2.empty() && o.spec >= 2) {
        basalt::core::Dflash2Config dc;
        if (!basalt::core::Dflash2Config::from_meta(context.model_file->meta(), g, dc, err)) {
            basalt::log::error("basalt generate", "%s", err.c_str());
            return 1;
        }
        df_bytes = basalt::core::Dflash2Drafter::plan_bytes(dc, g, std::max(o.batch, 1), srcs.dflash2.bytes, head_bytes);
    }
    if (planned) {
        // a layer split loads each stage's layers (the dense bytes partition) and the drafter's own copy of the head
        const bool draft_head = multi_gpu && !o.mtp.empty() && o.spec >= 2;
        cuda0_fixed_bytes = pool_bytes + dense_bytes + head_bytes + (draft_head ? head_bytes : 0) + mtp_bytes + df_bytes +
                            dense_i8_bytes(context.model_file->meta().get("dense_i8"), index_names) +
                            basalt::core::Verifier::hc8_plan_bytes(
                                [&](const std::string& n) { return index_names.count(n) > 0; }, g);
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

    // the projections' int8 form (meta.dense_i8): per tensor int8 codes [out][in] and FP32 row scales [out] at their
    // own offset, read into one block of VRAM
    void* dense_i8 = nullptr;
    if (const basalt::core::Json* di = context.model_file->meta().get("dense_i8")) {
        const basalt::core::Json* sec = di->get("section");
        const basalt::core::Json* tensors = di->get("tensors");
        const basalt::core::FileRange r = sec ? context.model_file->range(sec->s) : basalt::core::FileRange{};
        if (r.empty() || tensors == nullptr || !tensors->is_object()) {
            basalt::log::error("basalt generate", "dense_i8: the index names no section or tensors");
            return 1;
        }
        for (const auto& [name, e] : tensors->members) {
            if (!index_names.count(name)) continue;   // the draft layer's, bound with it
            const basalt::core::WeightRef* ref = wt.find(name);
            const int64_t in = e.get("in")->i64(), out = e.get("out")->i64();
            if (ref == nullptr) {
                basalt::log::error("basalt generate", "dense_i8: %s is in the dense index but not loaded", name.c_str());
                return 1;
            }
            if (ref->ne0 != in || ref->ne1 != out || in % 128 != 0 || out % 128 != 0 || e.get("scales_offset") == nullptr) {
                basalt::log::error("basalt generate", "dense_i8: %s is %lld x %lld in the index, %lld x %lld in the model",
                                   name.c_str(), (long long) out, (long long) in, (long long) ref->ne1, (long long) ref->ne0);
                return 1;
            }
        }
        const uint64_t bytes = dense_i8_bytes(di, index_names);
        if (bytes > 0 && cudaMalloc(&dense_i8, bytes) != cudaSuccess) {
            basalt::log::error("basalt generate", "dense_i8: no room for %.0f MiB of int8 projections", (double) bytes / 1048576.0);
            return 1;
        }
        // the int8-row matrices' shared activation scratch (WeightRef::native_q8_1), as wide as the widest input
        void* i8_q8_1 = nullptr;
        if (cudaMalloc(&i8_q8_1, basalt::kernels::native_q8_1_bytes(8192)) != cudaSuccess) {
            basalt::log::error("basalt generate", "dense_i8: no room for the activation scratch");
            return 1;
        }
        const int file = context.reads->file(r.path);
        int dev = 0;
        cudaGetDevice(&dev);
        uint64_t at = 0;
        for (const auto& [name, e] : tensors->members) {
            if (!index_names.count(name)) continue;
            const uint64_t in = e.get("in")->u64(), out = e.get("out")->u64();
            uint8_t* codes = (uint8_t*) dense_i8 + at;
            at += (in * out + 255) / 256 * 256;
            uint8_t* scales = (uint8_t*) dense_i8 + at;
            at += (out * 4 + 255) / 256 * 256;
            basalt::core::LoadItem c;
            c.file = file; c.off = r.offset + e.get("offset")->u64(); c.bytes = in * out; c.dev = codes; c.device = dev;
            context.reads->add(c);
            basalt::core::LoadItem sc = c;
            sc.off = r.offset + e.get("scales_offset")->u64(); sc.bytes = out * 4; sc.dev = scales;
            context.reads->add(sc);
            wt.set_i8(name, codes, scales);
            // decode reads the same copy as a native matrix of the int8-row form, the scales right after the codes
            if (basalt::core::NativeDense::projection_name(name) &&
                !wt.set_native(name, codes, basalt::kernels::kNativeI8Row, i8_q8_1)) {
                basalt::log::error("basalt generate", "dense_i8: %s also has GGUF blocks loaded", name.c_str());
                return 1;
            }
        }
        basalt::log::info("basalt generate", "dense_i8: %.0f MiB of int8 projections", (double) bytes / 1048576.0);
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
    }
    // before session_init: every graph captured from here on has the vector's kernels where it applies
    std::string cvec_summary = "0";
    if (!o.cvec_files.empty()) {
        std::string ce;
        if (!cli::load_control_vectors(o, g, cvec_summary, ce)) {
            basalt::log::error("basalt generate", "control vector: %s", ce.c_str());
            return 2;
        }
    }
    if (o.max_context < (int64_t) o.tokens.size() + o.max_new) {
        basalt::log::error("basalt generate", "--max-context %lld cannot hold %zu prompt + %lld new tokens",
                     (long long) o.max_context, o.tokens.size(), (long long) o.max_new);
        return 2;
    }

    basalt::core::SessionState ss;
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
    context.cvec_summary = &cvec_summary;
    context.ss = &ss;
    context.sbuf = &sbuf;
    context.main_stream = &main_stream;
    context.main_cs = &main_cs;
    context.db = &db;
    return vision(context);
}

}
