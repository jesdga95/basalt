#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "context.hpp"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <thread>

namespace basalt::models::qwen4exp::generate {

namespace {
// Splits one full NVFP4 expert blob (n_ff = 2 * f_half.n_ff) into two TP=2 half-blobs:
// rank 0 gets gate[0..ff/2), up[0..ff/2), down[:, 0..ff/2); rank 1 gets the upper halves; both get the 16-byte tail.
void slice_nvfp4_expert(const uint8_t* full, uint8_t* h0, uint8_t* h1, const basalt::kernels::cpu::NativeFmt& fh) {
    const size_t n_embd = (size_t) fh.n_embd;
    const size_t n_ff_half = (size_t) fh.n_ff;
    const size_t gu_row = n_embd / 64 * 36;
    const size_t d_row_half = n_ff_half / 64 * 36;
    const size_t d_row_full = 2 * d_row_half;
    const size_t gate_half = n_ff_half * gu_row;
    const size_t gate_full = 2 * gate_half;
    const size_t up_off_full = gate_full;
    const size_t down_off_full = 2 * gate_full;
    const size_t tail_off_full = down_off_full + n_embd * d_row_full;
    const size_t up_off_half = fh.up_off;
    const size_t down_off_half = fh.down_off;
    const size_t tail_off_half = fh.bytes - fh.tail;

    std::memcpy(h0, full, gate_half);
    std::memcpy(h1, full + gate_half, gate_half);
    std::memcpy(h0 + up_off_half, full + up_off_full, gate_half);
    std::memcpy(h1 + up_off_half, full + up_off_full + gate_half, gate_half);
    const uint8_t* df = full + down_off_full;
    uint8_t* d0 = h0 + down_off_half;
    uint8_t* d1 = h1 + down_off_half;
    for (size_t r = 0; r < n_embd; ++r) {
        std::memcpy(d0 + r * d_row_half, df + r * d_row_full, d_row_half);
        std::memcpy(d1 + r * d_row_half, df + r * d_row_full + d_row_half, d_row_half);
    }
    std::memcpy(h0 + tail_off_half, full + tail_off_full, fh.tail);
    std::memcpy(h1 + tail_off_half, full + tail_off_full, fh.tail);
}
}  // namespace

int cache_fill(Context& context) {
    auto& o = *context.o;
    auto& split_at = *context.split_at;
    auto& multi_gpu = *context.multi_gpu;
    auto& err = *context.err;
    auto& g = *context.g;
    auto& profile = *context.profile;
    auto& stage_room = context.stage_room;
    auto& model_bytes = *context.model_bytes;
    auto& expert_total_bytes = *context.expert_total_bytes;
    auto& cuda0_fixed_bytes = *context.cuda0_fixed_bytes;
    auto& wt = *context.wt;
    auto& stages = *context.stages;
    auto& last_st = *context.last_st;
    auto& dflash2 = *context.dflash2;
    auto& df_on = *context.df_on;
    auto& n_vocab = *context.n_vocab;
    auto& native_head = *context.native_head;
    auto& srcp = *context.srcp;
    auto& peer_prompt_bytes = context.peer_prompt_bytes;
    auto& xcache = *context.xcache;

    if (g.dense()) {   // no experts, no tier to fill
        uint64_t no_fill_bytes = 0;
        context.cache_fill_bytes = &no_fill_bytes;
        context.peer_split_bytes = [](int) -> int64_t { return 0; };
        context.peer_expert_room = []() -> uint64_t { return 0; };
        return token_path(context);
    }
    // ---- fill the tier from the profile.  This is the only place the plan is applied, and it runs
    // ONCE: with `slots` pairs and `slots` slots the cache is full when this returns, so the decode-time
    // admission finds no room and every non-profiled expert stays a CPU miss.  That is what makes the profile
    // the policy rather than a hint.
    int64_t prefilled = 0;
    uint64_t cache_fill_bytes = 0;   // what the GPU cache took from the profile (counted by its load phase)
    // The model's bytes against what the tiers will hold, from the same quantities the loader uses: the primary card
    // keeps its weights and the cache just sized, the peer card its free memory less its buffers and reserve, and the
    // RAM copy the room past the headroom.  With the file-backed modes the rest is read from the SSD (the default
    // arena mode was checked against the RAM above).
    // what the verify window's splits (the head by vocabulary, the GDN mixer by key head) load on the peer after its
    // expert tier is filled, when the GDN mixer split is taken; without it the head's peer rows fit in what the tier
    // leaves free
    auto peer_split_bytes = [&](int dev0) -> int64_t {
        const int64_t gs = basalt::core::Verifier::gs_peer_bytes(wt, g, dev0, o.peer_device);
        if (gs == 0) return 0;
        const int64_t hs = native_head.weights() != nullptr
            ? basalt::core::Verifier::hs_peer_bytes(native_head.row_bytes(), native_head.type(), n_vocab, g.n_embd,
                                                    basalt::models::qwen4exp::window_rows(o), dev0, o.peer_device) : 0;
        return hs + gs;
    };
    // what one peer card can hold of experts: its free memory less its tier's buffers and reserve
    auto card_room = [&](int dev, int cur) -> uint64_t {
        size_t pfree = 0, ptotal = 0;
        if (cudaSetDevice(dev) != cudaSuccess || basalt::core::gpu_mem_info(&pfree, &ptotal) != cudaSuccess) return 0;
        const uint64_t reserve = ((uint64_t) std::max(o.peer_reserve_mib, 128) << 20) +
                                 (dev == o.peer_device ? peer_prompt_bytes() : 0) +
                                 basalt::core::PeerExperts::device_overhead_bytes(g.n_embd, g.n_ff) +
                                 (dev == o.peer_device ? (uint64_t) peer_split_bytes(cur) : 0);
        return (uint64_t) pfree > reserve ? (uint64_t) pfree - reserve : 0;
    };
    auto peer_expert_room = [&]() -> uint64_t {
        uint64_t room = 0;
        if (o.peer_device < 1) return 0;
        int cur = 0, count = 0;
        if (cudaGetDevice(&cur) != cudaSuccess || cudaGetDeviceCount(&count) != cudaSuccess) {
            (void) cudaGetLastError();
            return 0;
        }
        for (int dev : o.peer_devices)   // (each card once: gpu names a card once)
            if (dev < count) room += card_room(dev, cur);
        (void) cudaSetDevice(cur);
        (void) cudaGetLastError();
        return room;
    };
    if (model_bytes > 0 && o.mmap_experts) {
        const auto free_ram = basalt::core::conversation_available_memory();
        if (free_ram) {
            uint64_t cache_bytes_now = 0;
            const bool tp_moe = (context.tp != nullptr && context.tp->active && context.tp->moe_tp);
    if (!tp_moe && !profile.empty() && srcp != nullptr) {
                const int64_t n = xcache.per_layer_admission()
                                      ? (int64_t) profile.size()
                                      : std::min<int64_t>((int64_t) profile.size(), xcache.slots());
                for (int64_t i = 0; i < n; ++i)
                    cache_bytes_now += basalt::kernels::cpu::expert_layout().blob_bytes(profile[(size_t) i].first);
            }
            cache_bytes_now = std::min(cache_bytes_now, expert_total_bytes);
            const uint64_t vram = cuda0_fixed_bytes + cache_bytes_now;
            uint64_t outside = expert_total_bytes - cache_bytes_now;   // the experts no cache on the primary holds
            uint64_t ram = basalt::core::ram_tier_room(
                o.resident_pin ? std::min(*free_ram, basalt::platform::pinnable_memory()) : *free_ram,
                std::max(o.resident_headroom, basalt::core::plan_reserve(basalt::platform::ram_reserve())), o.resident_pin);
            if (o.resident_cpu_experts && (o.resident_budget > 0 || o.resident_soft)) {
                const uint64_t margin = 256ull << 20;
                ram = ram > margin ? ram - margin : 0;
                if (o.resident_budget > 0) ram = std::min(ram, o.resident_budget);
            }
            // the peer tier holds experts too: what its card has free beyond its buffers and the reserve it leaves
            uint64_t peer_vram = peer_expert_room();
            peer_vram = std::min(peer_vram, outside);
            outside -= peer_vram;
            if (model_bytes > vram + peer_vram + ram) {
                ram = std::min(ram, outside);
                if (model_bytes > vram + peer_vram + ram)
                    basalt::log::warn("basalt", "model %.1f GiB, free VRAM + RAM %.1f GiB: the rest is read from "
                                         "the SSD while generating (slow)",
                                 (double) model_bytes / 1073741824.0,
                                 (double) (vram + peer_vram + ram) / 1073741824.0);
            }
        }
    }
    const bool tp_moe = (context.tp != nullptr && context.tp->active && context.tp->moe_tp);
    if (!tp_moe && !profile.empty() && srcp != nullptr) {
        // per layer, a full layer skips only its own pairs - each layer takes its hottest experts until its range is
        // full
        const bool per_layer = xcache.per_layer_admission();
        const int64_t want = per_layer ? (int64_t) profile.size()
                                       : std::min<int64_t>((int64_t) profile.size(), xcache.slots());
        uint64_t fill_bytes = 0;
        uint64_t fill_total = 0;
        for (int64_t i = 0; i < want; ++i)
            fill_total += basalt::kernels::cpu::expert_layout().blob_bytes(profile[(size_t) i].first);
        cache_fill_bytes = fill_total;
        // the slots are handed out in profile order, then the blobs are read and copied together
        std::vector<std::pair<int32_t, int32_t>> fill_pairs;
        std::vector<int32_t> fill_slots;
        for (int64_t i = 0; i < want; ++i) {
            const int32_t slot = xcache.admit(profile[(size_t) i].first, profile[(size_t) i].second);
            if (slot == basalt::core::kNotResident) {
                if (per_layer) continue;
                break;
            }
            fill_pairs.push_back(profile[(size_t) i]);
            fill_slots.push_back(slot);
            fill_bytes += basalt::kernels::cpu::expert_layout().blob_bytes(profile[(size_t) i].first);
        }
        if (!basalt::core::plan_cache_slots(*context.reads, *srcp, xcache, 0, fill_pairs.data(), fill_slots.data(),
                                            (int64_t) fill_pairs.size(), err)) {
            basalt::log::error("basalt generate", "the profile fill failed: %s", err.c_str());
            return 1;
        }
        prefilled += (int64_t) fill_pairs.size();
        // **AND ONE SLOT IS READ BACK AND COMPARED** once the pass has filled it.  A residency table that is right about
        // indices and wrong about bytes produces a plausible token, which is this project's most expensive failure mode;
        // the cache's own `verify_slot` is the check and it costs one blob-sized D2H at startup.
        if (prefilled > 0)
            context.after->push_back([&xcache, &profile, srcp](std::string& e) {
                const basalt::core::OnDevice on(0);
                return xcache.verify_slot(xcache.slot_of(profile[0].first, profile[0].second),
                                          srcp->blob(profile[0].first, profile[0].second), e,
                                          (int64_t) basalt::kernels::cpu::expert_layout().blob_bytes(profile[0].first));
            });
        basalt::log::info("basalt generate", "pre-filled %lld of %lld slots from the profile (%.0f MB, read in the start's "
                             "pass; slot 0 verified after it)",
                     (long long) prefilled, (long long) (per_layer ? xcache.slots() : want), (double) fill_bytes / 1e6);
    }

    for (auto& stp : stages) {
        GpuStage& st = *stp;
        const auto& lay = basalt::kernels::cpu::expert_layout();
        // the drafter and the head are already allocated by now (they load above, before this), so what is left
        // to hold back is the windows - and on the last stage with DFlash 2, bind scratch plus extra slots' ring sets
        const int64_t df_extra_mib =
            (df_on && &st == last_st)
                ? 24 + (o.batch > 1 ? (int64_t) (((uint64_t) (o.batch - 1) * dflash2.ring_set_bytes() + (1ull << 20) - 1) >> 20) : 0)
                : 0;
        const int64_t room = stage_room(st.dev, true, df_extra_mib);
        const basalt::core::OnDevice on(st.dev);
        {
            size_t fb = 0, tb = 0;
            basalt::core::gpu_mem_info(&fb, &tb);
            basalt::log::info("basalt generate", "layer split, CUDA%d: %.2f GiB free of %.2f, room for experts %.2f GiB",
                         st.dev, (double) fb / 1073741824.0, (double) tb / 1073741824.0, (double) room / 1073741824.0);
        }
        std::vector<int64_t> sized;
        int64_t used = 0;
        for (const auto& pr : st.profile) {
            const int64_t b = ((int64_t) lay.blob_bytes(pr.first) + 255) / 256 * 256;
            if (used + b > room) break;
            used += b;
            sized.push_back((int64_t) lay.blob_bytes(pr.first));
        }
        if (sized.empty() ||
            !st.cache.open_sized(sized, g.n_layers, g.n_expert, err)) {
            basalt::log::error("basalt generate", "layer split, CUDA%d expert cache: %s", st.dev,
                         sized.empty() ? "no room" : err.c_str());
            return 1;
        }
        int64_t filled = 0;
        std::vector<std::pair<int32_t, int32_t>> stage_pairs;
        std::vector<int32_t> stage_slots;
        for (const auto& pr : st.profile) {
            if (filled >= st.cache.slots()) break;
            const int32_t slot = st.cache.admit(pr.first, pr.second);
            if (slot == basalt::core::kNotResident) break;
            stage_pairs.push_back(pr);
            stage_slots.push_back(slot);
            ++filled;
        }
        if (!basalt::core::plan_cache_slots(*context.reads, *srcp, st.cache, st.dev, stage_pairs.data(), stage_slots.data(),
                                            (int64_t) stage_pairs.size(), err)) {
            basalt::log::error("basalt generate", "layer split, CUDA%d profile fill failed: %s", st.dev, err.c_str());
            return 1;
        }
        if (filled == 0) {
            basalt::log::error("basalt generate", "layer split, CUDA%d expert cache: nothing filled", st.dev);
            return 1;
        }
        context.after->push_back([&st, srcp](std::string& e) {
            const basalt::core::OnDevice on(st.dev);
            if (st.cache.verify_slot(st.cache.slot_of(st.profile[0].first, st.profile[0].second),
                                     srcp->blob(st.profile[0].first, st.profile[0].second), e,
                                     (int64_t) basalt::kernels::cpu::expert_layout().blob_bytes(st.profile[0].first)))
                return true;
            e = "layer split, CUDA" + std::to_string(st.dev) + " expert cache: " + e;
            return false;
        });
        basalt::log::info("basalt generate", "layer split: CUDA%d runs layers %lld-%lld, expert cache %lld slots "
                             "(%.2f GiB), %lld of its %zu profiled pairs; slot 0 verified",
                     st.dev, (long long) st.lb, (long long) (st.le - 1), (long long) st.cache.slots(), st.cache.gib(),
                     (long long) filled, st.profile.size());
    }
    if (multi_gpu)
        basalt::log::info("basalt generate", "layer split: CUDA0 runs layers 0-%lld", (long long) (split_at[0] - 1));
    // the experts the stages' caches hold are on a GPU, so the RAM copy leaves them out
    for (const auto& stp : stages)
        for (const auto& pr : stp->profile)
            if (stp->cache.slot_of(pr.first, pr.second) >= 0)
                cache_fill_bytes += basalt::kernels::cpu::expert_layout().blob_bytes(pr.first);

    if (context.tp != nullptr && context.tp->active) {
        auto& tp = *context.tp;
        const auto& lay = basalt::kernels::cpu::expert_layout();
        if (xcache.slots() < (int64_t) profile.size()) {
            basalt::log::error("basalt generate", "TP=2 rank 0 expert cache fit %lld of %zu experts (need all experts resident)",
                               (long long) xcache.slots(), profile.size());
            return 1;
        }
        const basalt::core::OnDevice on1(tp.dev);
        std::vector<int64_t> sized;
        sized.reserve(tp.profile.size());
        for (const auto& pr : tp.profile) sized.push_back((int64_t) lay.blob_bytes(pr.first));
        if (sized.empty() || !tp.cache.open_sized(sized, g.n_layers, g.n_expert, err)) {
            basalt::log::error("basalt generate", "TP=2 rank 1 expert cache: %s", err.c_str());
            return 1;
        }
        if (tp.moe_tp) {
            // TP=2 tensor-parallel MoE: admit all 10,240 experts on both ranks, then slice each full NVFP4 blob once on CPU
            // and stream the two halves asynchronously over PCIe to GPU 0 and GPU 1 in sequential file order.
            const int64_t n_exp = (int64_t) profile.size();
            std::vector<int32_t> slots0((size_t) n_exp), slots1((size_t) n_exp);
            for (int64_t i = 0; i < n_exp; ++i) {
                slots0[(size_t) i] = xcache.admit(profile[(size_t) i].first, profile[(size_t) i].second);
                slots1[(size_t) i] = tp.cache.admit(tp.profile[(size_t) i].first, tp.profile[(size_t) i].second);
                if (slots0[(size_t) i] == basalt::core::kNotResident || slots1[(size_t) i] == basalt::core::kNotResident) {
                    basalt::log::error("basalt generate", "TP=2 MoE cache admit failed at expert %lld/%lld",
                                       (long long) i, (long long) n_exp);
                    return 1;
                }
            }
            const size_t half_bytes = (size_t) lay.max_blob;
            constexpr int kBatch = 16;
            uint8_t* stage0[2] = {nullptr, nullptr};
            uint8_t* stage1[2] = {nullptr, nullptr};
            cudaStream_t s0 = nullptr, s1 = nullptr;
            cudaEvent_t ev0[2] = {nullptr, nullptr}, ev1[2] = {nullptr, nullptr};
            bool ok = true;
            for (int b = 0; b < 2 && ok; ++b) {
                ok = cudaMallocHost(&stage0[b], (size_t) kBatch * half_bytes) == cudaSuccess &&
                     cudaMallocHost(&stage1[b], (size_t) kBatch * half_bytes) == cudaSuccess;
            }
            {
                const basalt::core::OnDevice on0(0);
                ok = ok && cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking) == cudaSuccess &&
                     cudaEventCreateWithFlags(&ev0[0], cudaEventDisableTiming) == cudaSuccess &&
                     cudaEventCreateWithFlags(&ev0[1], cudaEventDisableTiming) == cudaSuccess;
            }
            {
                const basalt::core::OnDevice on1b(tp.dev);
                ok = ok && cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking) == cudaSuccess &&
                     cudaEventCreateWithFlags(&ev1[0], cudaEventDisableTiming) == cudaSuccess &&
                     cudaEventCreateWithFlags(&ev1[1], cudaEventDisableTiming) == cudaSuccess;
            }
            if (!ok) {
                basalt::log::error("basalt generate", "TP=2 MoE loader: failed to allocate pinned staging/streams");
                return 1;
            }
            const auto t0 = std::chrono::steady_clock::now();
            const int n_threads = std::max(1, std::min(8, (int) std::thread::hardware_concurrency()));
            // Persistent mini-pool for the slicing loop
            std::mutex mu;
            std::condition_variable cv_go, cv_done;
            int64_t cur_begin = 0, cur_cnt = 0;
            int cur_buf = 0, epoch = 0, done_workers = 0;
            bool stop = false;
            std::atomic<bool> slice_ok{true};
            std::vector<std::thread> workers;
            workers.reserve((size_t) n_threads);
            for (int tid = 0; tid < n_threads; ++tid) {
                workers.emplace_back([&, tid] {
                    int seen = 0;
                    for (;;) {
                        int64_t b0 = 0, cnt = 0;
                        int buf = 0;
                        {
                            std::unique_lock<std::mutex> lk(mu);
                            cv_go.wait(lk, [&] { return stop || epoch != seen; });
                            if (stop) return;
                            seen = epoch;
                            b0 = cur_begin;
                            cnt = cur_cnt;
                            buf = cur_buf;
                        }
                        for (int64_t k = tid; k < cnt; k += n_threads) {
                            const auto [l, e] = profile[(size_t) (b0 + k)];
                            const uint8_t* full = srcp->blob(l, e);
                            if (full == nullptr) {
                                slice_ok.store(false, std::memory_order_relaxed);
                                break;
                            }
                            slice_nvfp4_expert(full, stage0[buf] + (size_t) k * half_bytes,
                                               stage1[buf] + (size_t) k * half_bytes, lay.fmt[(size_t) l]);
                        }
                        {
                            std::lock_guard<std::mutex> lk(mu);
                            if (++done_workers == n_threads) cv_done.notify_one();
                        }
                    }
                });
            }
            bool ev_live[2] = {false, false};
            for (int64_t i = 0, bi = 0; i < n_exp && ok; i += kBatch, ++bi) {
                const int buf = (int) (bi & 1);
                const int64_t cnt = std::min<int64_t>(kBatch, n_exp - i);
                if (ev_live[buf]) {
                    {
                        const basalt::core::OnDevice on0(0);
                        ok = ok && cudaEventSynchronize(ev0[buf]) == cudaSuccess;
                    }
                    {
                        const basalt::core::OnDevice on1b(tp.dev);
                        ok = ok && cudaEventSynchronize(ev1[buf]) == cudaSuccess;
                    }
                }
                if (!ok) break;
                {
                    std::lock_guard<std::mutex> lk(mu);
                    cur_begin = i;
                    cur_cnt = cnt;
                    cur_buf = buf;
                    done_workers = 0;
                    ++epoch;
                }
                cv_go.notify_all();
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv_done.wait(lk, [&] { return done_workers == n_threads; });
                }
                if (!slice_ok.load(std::memory_order_relaxed)) {
                    ok = false;
                    break;
                }
                {
                    const basalt::core::OnDevice on0(0);
                    for (int64_t k = 0; k < cnt && ok; ++k) {
                        const size_t nb = (size_t) lay.blob_bytes(profile[(size_t) (i + k)].first);
                        ok = cudaMemcpyAsync(xcache.device_slot(slots0[(size_t) (i + k)]),
                                             stage0[buf] + (size_t) k * half_bytes, nb, cudaMemcpyHostToDevice, s0) == cudaSuccess;
                    }
                    ok = ok && cudaEventRecord(ev0[buf], s0) == cudaSuccess;
                }
                {
                    const basalt::core::OnDevice on1b(tp.dev);
                    for (int64_t k = 0; k < cnt && ok; ++k) {
                        const size_t nb = (size_t) lay.blob_bytes(tp.profile[(size_t) (i + k)].first);
                        ok = cudaMemcpyAsync(tp.cache.device_slot(slots1[(size_t) (i + k)]),
                                             stage1[buf] + (size_t) k * half_bytes, nb, cudaMemcpyHostToDevice, s1) == cudaSuccess;
                    }
                    ok = ok && cudaEventRecord(ev1[buf], s1) == cudaSuccess;
                }
                ev_live[buf] = true;
            }
            {
                std::lock_guard<std::mutex> lk(mu);
                stop = true;
            }
            cv_go.notify_all();
            for (auto& w : workers) w.join();
            {
                const basalt::core::OnDevice on0(0);
                ok = ok && cudaStreamSynchronize(s0) == cudaSuccess;
                cudaEventDestroy(ev0[0]);
                cudaEventDestroy(ev0[1]);
                cudaStreamDestroy(s0);
            }
            {
                const basalt::core::OnDevice on1b(tp.dev);
                ok = ok && cudaStreamSynchronize(s1) == cudaSuccess;
                cudaEventDestroy(ev1[0]);
                cudaEventDestroy(ev1[1]);
                cudaStreamDestroy(s1);
            }
            for (int b = 0; b < 2; ++b) {
                if (stage0[b]) cudaFreeHost(stage0[b]);
                if (stage1[b]) cudaFreeHost(stage1[b]);
            }
            if (!ok) {
                basalt::log::error("basalt generate", "TP=2 MoE loader: slicing/upload failed");
                return 1;
            }
            xcache.note_filled(n_exp);
            tp.cache.note_filled(n_exp);
            cache_fill_bytes = 2 * lay.total;
            // Verify slot 0 on BOTH ranks byte-for-byte against a freshly sliced reference
            {
                std::vector<uint8_t> ref0(half_bytes), ref1(half_bytes);
                const auto [l0, e0] = profile[0];
                const uint8_t* full0 = srcp->blob(l0, e0);
                if (full0 == nullptr) {
                    basalt::log::error("basalt generate", "TP=2 MoE verify: cannot read slot 0 source");
                    return 1;
                }
                slice_nvfp4_expert(full0, ref0.data(), ref1.data(), lay.fmt[(size_t) l0]);
                {
                    const basalt::core::OnDevice on0(0);
                    if (!xcache.verify_slot(slots0[0], ref0.data(), err, (int64_t) lay.blob_bytes(l0))) {
                        basalt::log::error("basalt generate", "TP=2 MoE rank 0 verify_slot: %s", err.c_str());
                        return 1;
                    }
                }
                {
                    const basalt::core::OnDevice on1b(tp.dev);
                    if (!tp.cache.verify_slot(slots1[0], ref1.data(), err, (int64_t) lay.blob_bytes(l0))) {
                        basalt::log::error("basalt generate", "TP=2 MoE rank 1 verify_slot: %s", err.c_str());
                        return 1;
                    }
                }
            }
            const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            size_t fb0 = 0, tb0 = 0, fb1 = 0, tb1 = 0;
            {
                const basalt::core::OnDevice on0(0);
                basalt::core::gpu_mem_info(&fb0, &tb0);
            }
            {
                const basalt::core::OnDevice on1b(tp.dev);
                basalt::core::gpu_mem_info(&fb1, &tb1);
            }
            basalt::log::info("basalt generate",
                              "TP=2 MoE sliced & uploaded %lld half-experts/GPU (%.2f GiB/GPU) in %.2fs (%.1f GB/s); "
                              "slot 0 verified on both ranks; free VRAM CUDA0 %.2f GiB, CUDA%d %.2f GiB",
                              (long long) n_exp, xcache.gib(), load_s, (double) (2 * lay.total) / 1e9 / std::max(load_s, 1e-6),
                              (double) fb0 / 1073741824.0, tp.dev, (double) fb1 / 1073741824.0);
        } else {
            std::vector<std::pair<int32_t, int32_t>> tp_pairs;
            std::vector<int32_t> tp_slots;
            tp_pairs.reserve(tp.profile.size());
            tp_slots.reserve(tp.profile.size());
            for (const auto& pr : tp.profile) {
                const int32_t slot = tp.cache.admit(pr.first, pr.second);
                if (slot == basalt::core::kNotResident) break;
                tp_pairs.push_back(pr);
                tp_slots.push_back(slot);
                cache_fill_bytes += lay.blob_bytes(pr.first);
            }
            if ((int64_t) tp_pairs.size() < (int64_t) tp.profile.size() ||
                !basalt::core::plan_cache_slots(*context.reads, *srcp, tp.cache, tp.dev, tp_pairs.data(), tp_slots.data(),
                                                (int64_t) tp_pairs.size(), err)) {
                basalt::log::error("basalt generate", "TP=2 rank 1 profile fill failed: %s", err.c_str());
                return 1;
            }
            context.after->push_back([&tp, srcp](std::string& e) {
                const basalt::core::OnDevice on(tp.dev);
                if (tp.cache.verify_slot(tp.cache.slot_of(tp.profile[0].first, tp.profile[0].second),
                                         srcp->blob(tp.profile[0].first, tp.profile[0].second), e,
                                         (int64_t) basalt::kernels::cpu::expert_layout().blob_bytes(tp.profile[0].first)))
                    return true;
                e = "TP=2 rank 1 expert cache: " + e;
                return false;
            });
            size_t fb = 0, tb = 0;
            basalt::core::gpu_mem_info(&fb, &tb);
            basalt::log::info("basalt generate", "TP=2 rank 1 (CUDA%d): expert cache %lld slots (%.2f GiB), %.2f GiB free",
                              tp.dev, (long long) tp.cache.slots(), tp.cache.gib(), (double) fb / 1073741824.0);
        }
    }

    context.cache_fill_bytes = &cache_fill_bytes;
    context.peer_split_bytes = peer_split_bytes;
    context.peer_expert_room = peer_expert_room;
    return token_path(context);
}

}
