// prefill_cancel_stream_sync_test - Prefill::run() drains both its compute stream and
// non-blocking expert copy stream before returning false on early stop or failure, so
// callers can immediately refill borrowed cache memory without racing in-flight copies.
// Covers: (a) early stop via should_stop(), (b) pending non-blocking copy-stream H2D
// transfers into borrowed staging memory, (c) borrowed cache reuse / subsequent refill
// after cancellation, and (d) normal successful runs leaving ss.ple_prev intact.
// Exit 77 without a CUDA device or with too little free VRAM.
#include "basalt/core/expert_source.hpp"
#include "basalt/core/weights.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/models/qwen4exp/kernels/kv_stream.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/models/qwen4exp/kernels/tp_allreduce.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/platform/clock.hpp"
#include "models/qwen4exp/prefill/run.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace basalt::prefill {
struct PrefillCancelStreamSyncTest {
    static cudaStream_t history_stream(const Prefill& pf) { return pf.impl_->history_copy; }

    // Rank 1 has already received the second and final chunk in buffer 1. Rank 0 will never send it again.
    static bool final_ple_once(Prefill& pf, int64_t past) {
        const int64_t rows = pf.impl_->T;
        std::vector<int64_t> tokens((size_t) (2 * rows));
        std::string err;
        Prefill::Run run(pf, tokens.data(), 2 * rows, past - rows, err);
        run.ple_buf = 1;
        std::fill_n(run.m.ple_emb_host[1], (size_t) rows * run.g.n_embd, 0.0f);
        std::promise<bool> ready;
        run.ple_next = ready.get_future();
        ready.set_value(true);
        Prefill::Run::Chunk last(run, rows);
        const bool once = last.inputs() && !last.ple_pending && !run.ple_next.valid();
        run.m.tp_ple->abort();   // release any duplicate gather before ~Run() joins it
        const auto copy = cudaStreamSynchronize(run.m.copy);
        return cudaStreamSynchronize(run.m.cs) == cudaSuccess && copy == cudaSuccess && once;
    }
};
}  // namespace basalt::prefill

namespace {
namespace cpu = basalt::kernels::cpu;
using basalt::prefill::Prefill;

constexpr int kNvfp4 = 40;
constexpr uint8_t kInitByte = 0x00;
constexpr uint8_t kStreamByte = 0x5A;
constexpr uint8_t kHistByte = 0x5B;
constexpr uint8_t kRefillByte = 0xA5;

bool load_nvfp4_layout(int64_t layers, uint64_t& blob_bytes, std::string& err) {
    cpu::NativeFmt f;
    if (!cpu::native_fmt(kNvfp4, kNvfp4, 2560, 640, f, err)) return false;
    blob_bytes = f.bytes;
    std::ostringstream t;
    t << "# experts v6: cancel-sync-test\n";
    uint64_t off = 0;
    for (int64_t l = 0; l < layers; ++l) {
        t << l << " " << kNvfp4 << " " << kNvfp4 << " " << off << " " << f.bytes << "\n";
        off += f.bytes * 512;
    }
    return cpu::expert_layout_load_text(t.str(), layers, 512, err, 2560, 640);
}

class PinnedPatternSource final : public basalt::core::ExpertSource {
public:
    PinnedPatternSource(const uint8_t* pinned_blob) : blob_(pinned_blob) {}
    const uint8_t* blob(int64_t, int64_t) override { return blob_; }
    bool pinned(int64_t, int64_t) const override { return true; }

private:
    const uint8_t* blob_;
};

// CUDA host callbacks cannot call CUDA themselves. Keep a stream busy until the test releases the gate.
void CUDART_CB wait_for_release(void* data) {
    const auto& release = *static_cast<std::atomic<bool>*>(data);
    while (!release.load(std::memory_order_acquire)) std::this_thread::yield();
}

struct StreamGate {
    std::atomic<bool> release{false};
    std::promise<void> entered;
};

void CUDART_CB wait_on_gate(void* data) {
    auto* gate = static_cast<StreamGate*>(data);
    gate->entered.set_value();
    while (!gate->release.load(std::memory_order_acquire)) std::this_thread::yield();
}

// Verify batched prefill::kv_append (FP32 and BF16, INT8 and FP16) produces bitwise-identical host, stage, and
// resident bytes when publishing via async bulk kv_save_to_host on a second stream vs inline host writes.
bool test_batched_kv_append_bulk_d2h(cudaStream_t cs, cudaStream_t hist_s, int64_t kv_heads) {
    namespace k = basalt::kernels;
    k::QsaShapes s = k::qsa_real_shapes();
    s.n_head_kv = kv_heads;
    s.n_head = 8 * kv_heads;
    constexpr int64_t kPages = 256, kSlots = 128, kPos0 = 256, kT = 128;
    const size_t rows = (size_t) kPages * (size_t) s.n_head_kv * (size_t) s.page_size;
    const size_t r_rows = (size_t) kSlots * (size_t) s.n_head_kv * (size_t) s.page_size;
    const size_t kv_n = (size_t) kT * (size_t) s.n_head_kv * (size_t) s.head_dim;

    std::mt19937 rng(2026u);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<float> h_kf(kv_n), h_vf(kv_n);
    std::vector<uint16_t> h_kb(kv_n), h_vb(kv_n);
    for (size_t i = 0; i < kv_n; ++i) {
        h_kf[i] = dist(rng); h_vf[i] = dist(rng);
        uint32_t bk = 0, bv = 0; std::memcpy(&bk, &h_kf[i], 4); std::memcpy(&bv, &h_vf[i], 4);
        h_kb[i] = (uint16_t) (bk >> 16); h_vb[i] = (uint16_t) (bv >> 16);
    }
    float *d_kf = nullptr, *d_vf = nullptr;
    uint16_t *d_kb = nullptr, *d_vb = nullptr;
    int32_t *d_pt = nullptr, *d_ident = nullptr;
    cudaEvent_t ev_app = nullptr;
    if (cudaMalloc(&d_kf, kv_n * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_vf, kv_n * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_kb, kv_n * sizeof(uint16_t)) != cudaSuccess ||
        cudaMalloc(&d_vb, kv_n * sizeof(uint16_t)) != cudaSuccess ||
        cudaMalloc(&d_pt, (size_t) kPages * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_ident, (size_t) kPages * sizeof(int32_t)) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_app, cudaEventDisableTiming) != cudaSuccess)
        return false;
    std::vector<int32_t> h_pt((size_t) kPages, -1), h_id((size_t) kPages), perm((size_t) kPages);
    for (int64_t p = 0; p < kPages; ++p) { h_id[(size_t) p] = (int32_t) p; perm[(size_t) p] = (int32_t) p; }
    std::shuffle(perm.begin(), perm.end(), rng);
    for (int64_t i = 0; i < kSlots; ++i) h_pt[(size_t) perm[(size_t) i]] = (int32_t) i;
    bool ok = cudaMemcpy(d_kf, h_kf.data(), kv_n * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(d_vf, h_vf.data(), kv_n * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(d_kb, h_kb.data(), kv_n * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(d_vb, h_vb.data(), kv_n * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(d_pt, h_pt.data(), (size_t) kPages * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(d_ident, h_id.data(), (size_t) kPages * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaDeviceSynchronize() == cudaSuccess;
    for (const bool is_int8 : {true, false}) {
        if (!ok) break;
        const size_t code_b = is_int8 ? rows * (size_t) s.head_dim : rows * (size_t) s.head_dim * 2;
        const size_t rcode_b = is_int8 ? r_rows * (size_t) s.head_dim : r_rows * (size_t) s.head_dim * 2;
        const size_t sc_b = is_int8 ? rows * (size_t) (s.head_dim / k::KV_Q8_GROUP) * 2 : 0;
        const size_t rsc_b = is_int8 ? r_rows * (size_t) (s.head_dim / k::KV_Q8_GROUP) * 2 : 0;
        void *hk_ref = nullptr, *hv_ref = nullptr, *hks_ref = nullptr, *hvs_ref = nullptr;
        void *hk_new = nullptr, *hv_new = nullptr, *hks_new = nullptr, *hvs_new = nullptr;
        void *sk_ref = nullptr, *sv_ref = nullptr, *sks_ref = nullptr, *svs_ref = nullptr;
        void *sk_new = nullptr, *sv_new = nullptr, *sks_new = nullptr, *svs_new = nullptr;
        void *rk_ref = nullptr, *rv_ref = nullptr, *rks_ref = nullptr, *rvs_ref = nullptr;
        void *rk_new = nullptr, *rv_new = nullptr, *rks_new = nullptr, *rvs_new = nullptr;
        auto halloc_b = [&](void*& h, void*& d, size_t n) {
            if (n == 0) return true;
            if (cudaHostAlloc(&h, n, cudaHostAllocMapped) != cudaSuccess) return false;
            std::memset(h, 0xA5, n);
            return cudaHostGetDevicePointer(&d, h, 0) == cudaSuccess;
        };
        auto dalloc_b = [&](void*& d, size_t n) {
            if (n == 0) return true;
            return cudaMalloc(&d, n) == cudaSuccess && cudaMemset(d, 0x5A, n) == cudaSuccess;
        };
        void *dhk_ref = nullptr, *dhv_ref = nullptr, *dhks_ref = nullptr, *dhvs_ref = nullptr;
        void *dhk_new = nullptr, *dhv_new = nullptr, *dhks_new = nullptr, *dhvs_new = nullptr;
        bool alloc_ok = halloc_b(hk_ref, dhk_ref, code_b) && halloc_b(hv_ref, dhv_ref, code_b) &&
                        halloc_b(hks_ref, dhks_ref, sc_b) && halloc_b(hvs_ref, dhvs_ref, sc_b) &&
                        halloc_b(hk_new, dhk_new, code_b) && halloc_b(hv_new, dhv_new, code_b) &&
                        halloc_b(hks_new, dhks_new, sc_b) && halloc_b(hvs_new, dhvs_new, sc_b) &&
                        dalloc_b(sk_ref, code_b) && dalloc_b(sv_ref, code_b) && dalloc_b(sks_ref, sc_b) && dalloc_b(svs_ref, sc_b) &&
                        dalloc_b(sk_new, code_b) && dalloc_b(sv_new, code_b) && dalloc_b(sks_new, sc_b) && dalloc_b(svs_new, sc_b) &&
                        dalloc_b(rk_ref, rcode_b) && dalloc_b(rv_ref, rcode_b) && dalloc_b(rks_ref, rsc_b) && dalloc_b(rvs_ref, rsc_b) &&
                        dalloc_b(rk_new, rcode_b) && dalloc_b(rv_new, rcode_b) && dalloc_b(rks_new, rsc_b) && dalloc_b(rvs_new, rsc_b) &&
                        cudaDeviceSynchronize() == cudaSuccess;
        if (!alloc_ok) { ok = false; break; }
        k::KvHostPools hp_ref{}, hp_new{}, st_ref{}, st_new{};
        if (is_int8) {
            hp_ref.k_q = (int8_t*) dhk_ref; hp_ref.v_q = (int8_t*) dhv_ref;
            hp_ref.k_scale = (uint16_t*) dhks_ref; hp_ref.v_scale = (uint16_t*) dhvs_ref;
            hp_new.k_q = (int8_t*) dhk_new; hp_new.v_q = (int8_t*) dhv_new;
            hp_new.k_scale = (uint16_t*) dhks_new; hp_new.v_scale = (uint16_t*) dhvs_new;
            st_ref.k_q = (int8_t*) sk_ref; st_ref.v_q = (int8_t*) sv_ref;
            st_ref.k_scale = (uint16_t*) sks_ref; st_ref.v_scale = (uint16_t*) svs_ref;
            st_new.k_q = (int8_t*) sk_new; st_new.v_q = (int8_t*) sv_new;
            st_new.k_scale = (uint16_t*) sks_new; st_new.v_scale = (uint16_t*) svs_new;
        } else {
            hp_ref.k_pool = (uint16_t*) dhk_ref; hp_ref.v_pool = (uint16_t*) dhv_ref;
            hp_new.k_pool = (uint16_t*) dhk_new; hp_new.v_pool = (uint16_t*) dhv_new;
            st_ref.k_pool = (uint16_t*) sk_ref; st_ref.v_pool = (uint16_t*) sv_ref;
            st_new.k_pool = (uint16_t*) sk_new; st_new.v_pool = (uint16_t*) sv_new;
        }
        k::QsaAttnPools st_new_attn{};
        st_new_attn.k_pool = st_new.k_pool; st_new_attn.v_pool = st_new.v_pool;
        st_new_attn.k_q = st_new.k_q; st_new_attn.v_q = st_new.v_q;
        st_new_attn.k_scale = st_new.k_scale; st_new_attn.v_scale = st_new.v_scale;
        st_new_attn.page_table = d_ident;
        for (const bool use_bf16 : {true, false}) {
            if (use_bf16) {
                basalt::prefill::kv_append(d_kb, d_vb, kT, kPos0, d_pt, s.page_size,
                                           is_int8 ? nullptr : (uint16_t*) rk_ref, is_int8 ? nullptr : (uint16_t*) rv_ref,
                                           is_int8 ? (int8_t*) rk_ref : nullptr, is_int8 ? (int8_t*) rv_ref : nullptr,
                                           (uint16_t*) rks_ref, (uint16_t*) rvs_ref, cs, &hp_ref, &st_ref, (int) s.n_head_kv);
                basalt::prefill::kv_append(d_kb, d_vb, kT, kPos0, d_pt, s.page_size,
                                           is_int8 ? nullptr : (uint16_t*) rk_new, is_int8 ? nullptr : (uint16_t*) rv_new,
                                           is_int8 ? (int8_t*) rk_new : nullptr, is_int8 ? (int8_t*) rv_new : nullptr,
                                           (uint16_t*) rks_new, (uint16_t*) rvs_new, cs, nullptr, &st_new, (int) s.n_head_kv);
            } else {
                basalt::prefill::kv_append(d_kf, d_vf, kT, kPos0, d_pt, s.page_size,
                                           is_int8 ? nullptr : (uint16_t*) rk_ref, is_int8 ? nullptr : (uint16_t*) rv_ref,
                                           is_int8 ? (int8_t*) rk_ref : nullptr, is_int8 ? (int8_t*) rv_ref : nullptr,
                                           (uint16_t*) rks_ref, (uint16_t*) rvs_ref, cs, &hp_ref, &st_ref, (int) s.n_head_kv);
                basalt::prefill::kv_append(d_kf, d_vf, kT, kPos0, d_pt, s.page_size,
                                           is_int8 ? nullptr : (uint16_t*) rk_new, is_int8 ? nullptr : (uint16_t*) rv_new,
                                           is_int8 ? (int8_t*) rk_new : nullptr, is_int8 ? (int8_t*) rv_new : nullptr,
                                           (uint16_t*) rks_new, (uint16_t*) rvs_new, cs, nullptr, &st_new, (int) s.n_head_kv);
            }
            if (cudaEventRecord(ev_app, cs) != cudaSuccess ||
                cudaStreamWaitEvent(hist_s, ev_app, 0) != cudaSuccess ||
                !k::kv_save_to_host(st_new_attn, hp_new, is_int8 ? k::kKvInt8 : k::kKvF16,
                                    kPos0 / s.page_size, (kPos0 + kT) / s.page_size, s, hist_s) ||
                cudaStreamSynchronize(cs) != cudaSuccess ||
                cudaStreamSynchronize(hist_s) != cudaSuccess) {
                ok = false;
                break;
            }
            auto dev_eq = [](const void* a, const void* b, size_t n) {
                if (n == 0) return true;
                std::vector<uint8_t> va(n), vb(n);
                return cudaMemcpy(va.data(), a, n, cudaMemcpyDeviceToHost) == cudaSuccess &&
                       cudaMemcpy(vb.data(), b, n, cudaMemcpyDeviceToHost) == cudaSuccess &&
                       va == vb;
            };
            if (std::memcmp(hk_ref, hk_new, code_b) != 0 || std::memcmp(hv_ref, hv_new, code_b) != 0 ||
                (sc_b > 0 && (std::memcmp(hks_ref, hks_new, sc_b) != 0 || std::memcmp(hvs_ref, hvs_new, sc_b) != 0)) ||
                !dev_eq(sk_ref, sk_new, code_b) || !dev_eq(sv_ref, sv_new, code_b) ||
                !dev_eq(sks_ref, sks_new, sc_b) || !dev_eq(svs_ref, svs_new, sc_b) ||
                !dev_eq(rk_ref, rk_new, rcode_b) || !dev_eq(rv_ref, rv_new, rcode_b) ||
                !dev_eq(rks_ref, rks_new, rsc_b) || !dev_eq(rvs_ref, rvs_new, rsc_b)) {
                ok = false;
            }
        }
        for (void* p : {hk_ref, hv_ref, hks_ref, hvs_ref, hk_new, hv_new, hks_new, hvs_new}) if (p) cudaFreeHost(p);
        for (void* p : {sk_ref, sv_ref, sks_ref, svs_ref, sk_new, sv_new, sks_new, svs_new,
                        rk_ref, rv_ref, rks_ref, rvs_ref, rk_new, rv_new, rks_new, rvs_new})
            if (p) cudaFree(p);
    }
    cudaEventDestroy(ev_app);
    cudaFree(d_kf); cudaFree(d_vf); cudaFree(d_kb); cudaFree(d_vb); cudaFree(d_pt); cudaFree(d_ident);
    return ok;
}

// Verify kv_mode == 1 (streamed KV) skips history_copy for disk-backed sessions and drains history_copy on failure
// independently of the compute stream before returning, so immediate borrowed-buffer refill has zero overwrites.
bool test_streamed_kv_history_drain_on_fail(const basalt::core::WeightTable& wt, const basalt::core::ModelGeometry& g,
                                            const int64_t* tokens, int64_t kChunk, cudaStream_t cs,
                                            cudaStream_t refill_stream) {
    namespace k = basalt::kernels;
    const k::QsaShapes s = k::qsa_real_shapes();
    constexpr int64_t kPages = 4096;    // 16384 FP16 cells; pos0=15360 stages 3840 pages (30 MiB) on history_copy
    constexpr int64_t kPast = 15360;    // below kSparseMinPast (16384): selects AsyncFull history staging
    basalt::core::SessionState ss;
    basalt::core::QsaState qs;
    qs.max_cells = kPages * s.page_size;
    qs.kv_mode = 1;
    qs.kv_int8 = false;
    qs.n_pages = kPages;
    qs.n_slots = k::kKvStreamMinSlots;
    const size_t rows = (size_t) kPages * (size_t) s.n_head_kv * (size_t) s.page_size;
    const size_t pool_b = rows * (size_t) s.head_dim * sizeof(uint16_t);
    void *hk = nullptr, *hv = nullptr, *dhk = nullptr, *dhv = nullptr;
    auto hpin = [&](void*& h, void*& d, size_t n) {
        if (cudaHostAlloc(&h, n, cudaHostAllocMapped) != cudaSuccess) return false;
        std::memset(h, kHistByte, n);
        return cudaHostGetDevicePointer(&d, h, 0) == cudaSuccess;
    };
    if (!hpin(hk, dhk, pool_b) || !hpin(hv, dhv, pool_b)) {
        for (void* p : {hk, hv}) if (p) cudaFreeHost(p);
        return false;
    }
    qs.host.k_pool = (uint16_t*) dhk; qs.host.v_pool = (uint16_t*) dhv;
    ss.qsa_states = &qs;

    const uint64_t borrow_bytes = Prefill::bytes_needed(g, ss, kChunk);
    uint8_t* borrow = nullptr;
    bool ok = borrow_bytes > 0 && cudaMalloc((void**) &borrow, (size_t) borrow_bytes) == cudaSuccess;
    // Disk-backed kv_mode == 1 sessions also create history_copy for async stage flushing during layer-grouped prefill.
    if (ok) {
        basalt::core::QsaState qs_disk = qs;
        qs_disk.kv_disk = reinterpret_cast<k::KvDiskBacking*>(alignof(std::max_align_t));
        basalt::core::SessionState ss_disk;
        ss_disk.qsa_states = &qs_disk;
        Prefill pf_disk;
        std::string derr;
        ok = pf_disk.init(wt, g, ss_disk, nullptr, nullptr, nullptr, kChunk, cs, derr, borrow, borrow_bytes) &&
             basalt::prefill::PrefillCancelStreamSyncTest::history_stream(pf_disk) != nullptr;
        pf_disk.reset();
        ss_disk.qsa_states = nullptr;
    }
    Prefill pf;
    std::string err;
    cudaStream_t hs = nullptr;
    if (ok) {
        // src = nullptr disables expert streaming so only history_copy writes kHistByte into borrow.
        pf.set_link_gbps(28.0);
        ok = pf.init(wt, g, ss, nullptr, nullptr, nullptr, kChunk, cs, err, borrow, borrow_bytes);
        hs = basalt::prefill::PrefillCancelStreamSyncTest::history_stream(pf);
        ok = ok && hs != nullptr;
    }
    std::vector<float> emb_storage((size_t) kChunk * (size_t) g.n_embd, 0.0f);
    std::vector<const float*> hist_emb_ptrs((size_t) (kPast + kChunk), nullptr);
    for (int64_t t = 0; t < kChunk; ++t)
        hist_emb_ptrs[(size_t) (kPast + t)] = emb_storage.data() + (size_t) t * (size_t) g.n_embd;
    pf.embd_rows = hist_emb_ptrs.data();
    std::vector<uint8_t> host_check(ok ? (size_t) borrow_bytes : 0);
    auto count_hist_bytes = [&]() -> size_t {
        size_t n = 0;
        for (uint8_t b : host_check) n += (b == kHistByte);
        return n;
    };
    // Pass 1: synchronize cs inside on_layer(0) before installing a host gate on history_copy, then use only
    // host waits until release so the failed run proves FailDrain waits on history_copy after cs is already idle.
    if (ok) {
        ok = cudaMemset(borrow, kInitByte, (size_t) borrow_bytes) == cudaSuccess &&
             cudaDeviceSynchronize() == cudaSuccess;
        if (ok) {
            StreamGate gate;
            auto entered = gate.entered.get_future();
            std::promise<bool> layer0_gated;
            auto layer0_fut = layer0_gated.get_future();
            bool notified = false;
            pf.on_layer = [&](int64_t, int64_t, int64_t, int64_t) {
                if (notified) return;
                notified = true;
                const bool cs_idle = cudaStreamSynchronize(cs) == cudaSuccess;
                const bool hs_gated = cs_idle && cudaLaunchHostFunc(hs, wait_on_gate, &gate) == cudaSuccess;
                layer0_gated.set_value(hs_gated);
            };
            err.clear();
            auto fut = std::async(std::launch::async, [&] { return pf.run(tokens, kChunk, kPast, err); });
            const bool gated = layer0_fut.wait_for(std::chrono::seconds(5)) == std::future_status::ready &&
                               layer0_fut.get() &&
                               entered.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
            const bool waited = gated && fut.wait_for(std::chrono::milliseconds(100)) == std::future_status::timeout;
            gate.release.store(true, std::memory_order_release);
            const bool ran_ok = fut.get();
            pf.on_layer = nullptr;
            const bool cs_idle = cudaStreamQuery(cs) == cudaSuccess;
            const bool hs_idle = cudaStreamQuery(hs) == cudaSuccess;
            if (!cs_idle) cudaStreamSynchronize(cs);
            if (!hs_idle) cudaStreamSynchronize(hs);
            const bool rd_ok = cudaMemcpy(host_check.data(), borrow, (size_t) borrow_bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
            const size_t landed = rd_ok ? count_hist_bytes() : 0;
            const bool refill_ok = cudaMemsetAsync(borrow, kRefillByte, (size_t) borrow_bytes, refill_stream) == cudaSuccess &&
                                   cudaStreamSynchronize(refill_stream) == cudaSuccess &&
                                   cudaDeviceSynchronize() == cudaSuccess &&
                                   cudaMemcpy(host_check.data(), borrow, (size_t) borrow_bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
                                   std::all_of(host_check.begin(), host_check.end(), [](uint8_t b) { return b == kRefillByte; });
            ok = gated && waited && !ran_ok && cs_idle && hs_idle &&
                 err.find("blk.0.hc_attn_") != std::string::npos && rd_ok && landed >= (size_t{30} << 20) && refill_ok;
            if (!ok)
                std::printf("  hist_drain pass1: gated=%d waited=%d ran_ok=%d cs_idle=%d hs_idle=%d rd_ok=%d landed=%zu refill=%d err=%s\n",
                            (int) gated, (int) waited, (int) ran_ok, (int) cs_idle, (int) hs_idle, (int) rd_ok,
                            landed, (int) refill_ok, err.c_str());
        }
    }
    // Pass 2: repeated un-gated failures followed by immediate borrowed-buffer refill on refill_stream.
    for (int it = 0; ok && it < 6; ++it) {
        if (cudaMemset(borrow, kInitByte, (size_t) borrow_bytes) != cudaSuccess ||
            cudaDeviceSynchronize() != cudaSuccess) {
            ok = false;
            break;
        }
        err.clear();
        const bool ran_ok = pf.run(tokens, kChunk, kPast, err);
        if (ran_ok || err.find("blk.0.hc_attn_") == std::string::npos ||
            cudaMemsetAsync(borrow, kRefillByte, (size_t) borrow_bytes, refill_stream) != cudaSuccess ||
            cudaStreamSynchronize(refill_stream) != cudaSuccess ||
            cudaDeviceSynchronize() != cudaSuccess ||
            cudaMemcpy(host_check.data(), borrow, (size_t) borrow_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
            ok = false;
            break;
        }
        for (uint8_t b : host_check) if (b != kRefillByte) { ok = false; break; }
    }
    pf.reset();
    ss.qsa_states = nullptr;
    if (borrow) cudaFree(borrow);
    for (void* p : {hk, hv}) if (p) cudaFreeHost(p);
    return ok;
}

bool write_tiny_ple_gguf(const std::string& path) {
    namespace k = basalt::kernels;
    std::vector<uint8_t> b;
    auto put = [&](auto v) {
        const auto* p = reinterpret_cast<const uint8_t*>(&v);
        b.insert(b.end(), p, p + sizeof(v));
    };
    constexpr uint32_t kTypeBF16 = 30;
    constexpr uint64_t kRows = 16;
    const std::string name = "per_layer_token_embd.weight";
    put(uint32_t{0x46554747u});   // "GGUF"
    put(uint32_t{3});
    put(uint64_t{1});             // tensors
    put(uint64_t{0});             // metadata
    put(uint64_t{name.size()});
    b.insert(b.end(), name.begin(), name.end());
    put(uint32_t{2});
    put(uint64_t{k::PLE_HEAD_DIM});
    put(kRows);
    put(kTypeBF16);
    put(uint64_t{0});
    b.resize((b.size() + 31) / 32 * 32);
    b.resize(b.size() + (size_t) kRows * (size_t) k::PLE_HEAD_DIM * sizeof(uint16_t), 0);
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(b.data()), (std::streamsize) b.size());
    return out.good();
}

// Regression: on TP=2 rank 1, if layer 0 stage_history() fails while the async PLE gather thread is waiting
// on TpPleShare for rank 0, FailDrain must abort tp_ple before Run::~Run() joins ple_next so neither rank deadlocks.
std::pair<bool, bool> test_tp_ple(const basalt::core::WeightTable& wt, const basalt::core::ModelGeometry& g_full,
                                  const int64_t* tokens, int64_t kChunk, cudaStream_t cs) {
    namespace k = basalt::kernels;
    const std::string gguf_path =
        (std::filesystem::temp_directory_path() / "prefill_cancel_stream_sync_tp_ple.gguf").string();
    struct RemoveGuard {
        std::string p;
        ~RemoveGuard() { std::error_code ec; std::filesystem::remove(p, ec); }
    } rm{gguf_path};
    k::PleTable ple_table;
    std::string err;
    k::PleIoOptions pio;
    pio.mode = k::PleIo::Mmap;
    if (!write_tiny_ple_gguf(gguf_path) || !ple_table.open(gguf_path, err, pio)) {
        std::printf("  tp_ple_abort setup: %s\n", err.c_str());
        return {};
    }

    basalt::core::ModelGeometry g_tp = g_full;
    g_tp.ssm_k_heads = g_full.ssm_k_heads / 2;
    g_tp.ssm_v_heads = g_full.ssm_v_heads / 2;
    g_tp.ssm_conv_channels = 2 * g_tp.ssm_k_heads * g_tp.ssm_state_size + g_tp.ssm_v_heads * g_tp.ssm_state_size;
    g_tp.ssm_value_dim = g_tp.ssm_v_heads * g_tp.ssm_state_size;
    g_tp.n_head = g_full.n_head / 2;
    g_tp.n_head_kv = g_full.n_head_kv / 2;
    g_tp.shared_ff = g_full.n_ff / 2;

    constexpr int64_t kPages = 4096, kPast = 15360;
    basalt::core::SessionState ss;
    basalt::core::QsaState qs;
    qs.max_cells = kPages * 4;
    qs.kv_mode = 1;
    qs.kv_int8 = true;
    qs.n_pages = kPages;
    qs.n_slots = k::kKvStreamMinSlots;
    // Non-linear ring_blocks causes layer-0 stage_history() -> kv_stage_from_host() to return false cleanly.
    qs.host.ring_blocks = 1;
    ss.qsa_states = &qs;

    // Make ss.ple.ready() true while keeping ple_batch false (using quantized key pointers). Rank 1's ple_gather
    // blocks on TpPleShare::cv without touching table rows, and layer 0 fails before layer 1 runs PLE kernels.
    int sentinel = 0;
    ss.ple.table = &ple_table;
    ss.ple.hist = reinterpret_cast<float*>(&sentinel);
    ss.ple.emb_dev = reinterpret_cast<float*>(&sentinel);
    ss.ple.emb_host = reinterpret_cast<float*>(&sentinel);
    ss.ple.scratch = reinterpret_cast<float*>(&sentinel);
    ss.ple.token = reinterpret_cast<int32_t*>(&sentinel);
    ss.ple.prev = reinterpret_cast<int32_t*>(&sentinel);
    ss.ple.w.key_codes = reinterpret_cast<const uint8_t*>(&sentinel);
    ss.ple.w.key_scales = reinterpret_cast<const float*>(&sentinel);
    ss.ple.w.value_bf16 = reinterpret_cast<const uint16_t*>(&sentinel);
    ss.ple.w.norm_key = reinterpret_cast<const float*>(&sentinel);
    ss.ple.w.norm_query = reinterpret_cast<const float*>(&sentinel);
    ss.ple.w.norm_conv = reinterpret_cast<const float*>(&sentinel);
    ss.ple.w.conv1d_f16 = reinterpret_cast<const uint16_t*>(&sentinel);

    const uint64_t borrow_bytes = Prefill::bytes_needed(g_tp, ss, kChunk, /*tp=*/true);
    uint8_t* borrow = nullptr;
    if (borrow_bytes == 0 || cudaMalloc((void**) &borrow, (size_t) borrow_bytes) != cudaSuccess) {
        ss.qsa_states = nullptr;
        return {};
    }

    uint32_t abort_word = 0, timeout_word = 0;
    k::TpSync sync1{};
    sync1.rank = 1;
    sync1.h_abort = &abort_word;
    sync1.h_timeout = &timeout_word;
    basalt::prefill::TpPleShare ready_share, ple_share;

    Prefill pf1;
    pf1.set_tp(&sync1);
    pf1.set_tp_ple_share(&ready_share);
    pf1.set_link_gbps(28.0);
    bool ok = pf1.init(wt, g_tp, ss, nullptr, nullptr, nullptr, kChunk, cs, err, borrow, borrow_bytes);
    std::vector<float> emb_storage((size_t) kChunk * (size_t) g_tp.n_embd, 0.0f);
    std::vector<const float*> emb_ptrs((size_t) (kPast + kChunk), nullptr);
    for (int64_t t = 0; t < kChunk; ++t)
        emb_ptrs[(size_t) (kPast + t)] = emb_storage.data() + (size_t) t * (size_t) g_tp.n_embd;
    pf1.embd_rows = emb_ptrs.data();
    const bool once = ok && basalt::prefill::PrefillCancelStreamSyncTest::final_ple_once(pf1, kPast);
    pf1.set_tp_ple_share(&ple_share);
    pf1.on_layer = [](int64_t, int64_t, int64_t, int64_t) {
        // Give rank 1's async ple_gather thread time to enter TpPleShare::cv.wait before stage_history fails.
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    };

    if (ok) {
        std::atomic<bool> peer_woke{false};
        std::thread peer_waiter([&] {
            std::unique_lock<std::mutex> lk(ple_share.mu);
            ple_share.cv.wait(lk, [&] { return ple_share.aborted; });
            peer_woke.store(true, std::memory_order_release);
        });
        err.clear();
        auto fut = std::async(std::launch::async, [&] { return pf1.run(tokens, kChunk, kPast, err); });
        const bool finished = fut.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
        if (!finished) ple_share.abort();   // unblock a deadlocked run so the test can fail cleanly
        const bool ran_ok = fut.get();
        peer_waiter.join();
        bool aborted_flag = false;
        {
            std::lock_guard<std::mutex> lk(ple_share.mu);
            aborted_flag = ple_share.aborted;
        }
        const bool cs_idle = cudaStreamQuery(cs) == cudaSuccess;
        if (!cs_idle) cudaStreamSynchronize(cs);
        ok = finished && !ran_ok && err == "prefill: queueing history copy" && aborted_flag &&
             peer_woke.load(std::memory_order_acquire) && cs_idle;
        if (!ok)
            std::printf("  tp_ple_abort: finished=%d ran_ok=%d aborted=%d peer_woke=%d cs_idle=%d err=%s\n",
                        (int) finished, (int) ran_ok, (int) aborted_flag, (int) peer_woke.load(), (int) cs_idle,
                        err.c_str());
    }
    pf1.reset();
    ss.qsa_states = nullptr;
    cudaFree(borrow);
    return {once, ok};
}

}  // namespace

int main() {
    int failures = 0;
    auto check = [&](const char* name, bool ok) {
        std::printf("%s %s\n", ok ? "PASS" : "FAIL", name);
        if (!ok) ++failures;
    };

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    if (cudaSetDevice(0) != cudaSuccess) return 77;
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 77;
    if (free_b < (size_t{2} << 30)) {
        std::printf("SKIP: %zu MiB free; need at least 2 GiB\n", free_b >> 20);
        return 77;
    }

    basalt::core::ModelGeometry g;
    uint64_t blob_bytes = 0;
    std::string err;
    if (!load_nvfp4_layout(g.n_layers, blob_bytes, err)) {
        std::printf("FAIL load_nvfp4_layout: %s\n", err.c_str());
        return 1;
    }

    constexpr int64_t kChunk = 64;
    constexpr int kRing = 64;
    Prefill::set_stream_all_min(kChunk);
    Prefill::set_ring_depth(kRing);

    basalt::core::SessionState ss;
    basalt::core::QsaState qs;
    qs.max_cells = 1024;
    qs.kv_mode = 0;
    qs.kv_int8 = true;
    qs.n_pages = 64;
    ss.qsa_states = &qs;

    const uint64_t borrow_bytes = Prefill::bytes_needed(g, ss, kChunk);
    if (borrow_bytes == 0 || free_b < borrow_bytes + (size_t{512} << 20)) {
        ss.qsa_states = nullptr;
        std::printf("SKIP: borrow_bytes=%llu MiB exceeds headroom\n",
                    (unsigned long long) (borrow_bytes >> 20));
        return 77;
    }

    uint8_t* pinned_blob = nullptr;
    uint8_t* borrow = nullptr;
    cudaStream_t cs = nullptr;
    cudaStream_t refill_stream = nullptr;
    if (cudaHostAlloc((void**) &pinned_blob, (size_t) blob_bytes, cudaHostAllocDefault) != cudaSuccess ||
        cudaMalloc((void**) &borrow, (size_t) borrow_bytes) != cudaSuccess ||
        cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&refill_stream, cudaStreamNonBlocking) != cudaSuccess) {
        (void) cudaGetLastError();
        if (refill_stream) cudaStreamDestroy(refill_stream);
        if (cs) cudaStreamDestroy(cs);
        if (borrow) cudaFree(borrow);
        if (pinned_blob) cudaFreeHost(pinned_blob);
        ss.qsa_states = nullptr;
        return 77;
    }
    std::memset(pinned_blob, kStreamByte, (size_t) blob_bytes);
    PinnedPatternSource src(pinned_blob);

    basalt::core::WeightTable wt;
    Prefill pf;
    if (!pf.init(wt, g, ss, &src, nullptr, nullptr, kChunk, cs, err, borrow, borrow_bytes)) {
        std::printf("FAIL Prefill::init: %s\n", err.c_str());
        ++failures;
    }

    std::vector<float> emb_storage((size_t) kChunk * (size_t) g.n_embd, 0.0f);
    std::vector<const float*> emb_ptrs((size_t) kChunk);
    for (int64_t t = 0; t < kChunk; ++t) emb_ptrs[(size_t) t] = emb_storage.data() + (size_t) t * (size_t) g.n_embd;
    pf.embd_rows = emb_ptrs.data();

    std::vector<int64_t> tokens((size_t) kChunk);
    for (int64_t t = 0; t < kChunk; ++t) tokens[(size_t) t] = 1000 + t;

    std::vector<uint8_t> host_check((size_t) borrow_bytes);

    auto run_cancelled_once = [&](bool check_streamed_landed, bool immediate_refill, int& stop_calls) -> bool {
        stop_calls = 0;
        pf.should_stop = [&] {
            ++stop_calls;
            if (stop_calls == 1) return false;  // allow chunk entry, inputs(), and start_stream()
            // Give the issuer thread a brief moment to queue non-blocking H2D copies into borrow.
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            return true;
        };
        err.clear();
        const bool ok = pf.run(tokens.data(), kChunk, 0, err);
        if (ok || err != "cancelled") {
            std::printf("FAIL cancelled run returned ok=%d err=%s\n", (int) ok, err.c_str());
            return false;
        }
        if (cudaStreamQuery(cs) != cudaSuccess) {
            std::printf("FAIL compute stream still busy after cancelled run\n");
            return false;
        }
        if (check_streamed_landed) {
            if (cudaMemcpy(host_check.data(), borrow, (size_t) borrow_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
                std::printf("FAIL device-to-host readback of borrow\n");
                return false;
            }
            size_t streamed_bytes = 0;
            for (uint8_t b : host_check) streamed_bytes += (b == kStreamByte);
            if (streamed_bytes < (size_t) blob_bytes) {
                std::printf("FAIL expected streamed H2D copies in borrow (>= %llu B), saw %zu B\n",
                            (unsigned long long) blob_bytes, streamed_bytes);
                return false;
            }
        }
        if (immediate_refill) {
            // Immediately refill the borrowed memory on an independent non-blocking stream with
            // zero caller-side synchronization of prefill streams. Any still-running copy-stream
            // H2D transfer would overwrite kRefillByte with kStreamByte.
            if (cudaMemsetAsync(borrow, kRefillByte, (size_t) borrow_bytes, refill_stream) != cudaSuccess ||
                cudaStreamSynchronize(refill_stream) != cudaSuccess) {
                std::printf("FAIL immediate refill on independent stream\n");
                return false;
            }
            // Wait for the whole device only after refill_stream completed so any racing copy-stream
            // transfer has also landed before we inspect borrow.
            cudaDeviceSynchronize();
            if (cudaMemcpy(host_check.data(), borrow, (size_t) borrow_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
                std::printf("FAIL readback after refill\n");
                return false;
            }
            size_t bad = 0;
            for (uint8_t b : host_check) bad += (b != kRefillByte);
            if (bad != 0) {
                std::printf("FAIL %zu bytes in refilled borrow were overwritten after cancellation\n", bad);
                return false;
            }
        }
        return true;
    };

    if (failures == 0) {
        // Cancel before the first chunk with known pending compute-stream work. Unlike the streaming/refill checks
        // below, this does not depend on a particular DMA rate or on how much work the issuer managed to queue.
        std::atomic<bool> release{false};
        std::promise<bool> queued;
        auto queued_result = queued.get_future();
        pf.should_stop = [&] {
            queued.set_value(cudaLaunchHostFunc(cs, wait_for_release, &release) == cudaSuccess);
            return true;
        };
        auto cancelled_run = std::async(std::launch::async, [&] { return pf.run(tokens.data(), kChunk, 0, err); });
        const bool ready = queued_result.wait_for(std::chrono::seconds(5)) == std::future_status::ready &&
                           queued_result.get();
        const bool waited = ready && cancelled_run.wait_for(std::chrono::milliseconds(100)) == std::future_status::timeout;
        release.store(true, std::memory_order_release);
        const bool ok = cancelled_run.get();
        const bool idle = cudaStreamQuery(cs) == cudaSuccess;
        if (!idle) cudaStreamSynchronize(cs);   // leave the fixture clean even on an unfixed baseline
        check("early cancellation waits for pending compute-stream work",
              waited && !ok && err == "cancelled" && idle);

        // (a) Early stop via should_stop() + (b) verify non-blocking copy-stream transfers landed and drained.
        cudaMemset(borrow, kInitByte, (size_t) borrow_bytes);
        cudaDeviceSynchronize();
        ss.ple_prev[0] = 101;
        ss.ple_prev[1] = 202;
        int calls = 0;
        const bool a_ok = run_cancelled_once(/*check_streamed_landed=*/true, /*immediate_refill=*/false, calls);
        check("early stop cancels cleanly, drains streams, and preserves ss.ple_prev",
              a_ok && calls >= 2 && ss.ple_prev[0] == 101 && ss.ple_prev[1] == 202);

        // (b) Repeated immediate refill after cancellation with pending non-blocking copy-stream H2D transfers.
        bool refill_ok = true;
        for (int iter = 0; iter < 6 && refill_ok; ++iter) {
            cudaMemset(borrow, kInitByte, (size_t) borrow_bytes);
            cudaDeviceSynchronize();
            refill_ok = run_cancelled_once(/*check_streamed_landed=*/false, /*immediate_refill=*/true, calls);
        }
        check("immediate refill on independent stream after cancellation has zero overwrites", refill_ok);

        // (c) Borrowed cache reuse / relayout + subsequent cancelled run and refill.
        const bool relayout_ok = pf.relayout(kChunk, borrow, borrow_bytes, err);
        bool reuse_ok = relayout_ok;
        if (reuse_ok) {
            cudaMemset(borrow, kInitByte, (size_t) borrow_bytes);
            cudaDeviceSynchronize();
            reuse_ok = run_cancelled_once(/*check_streamed_landed=*/false, /*immediate_refill=*/true, calls);
        }
        check("borrowed cache relayout and subsequent refill after cancellation succeed", reuse_ok);

        // (d) Normal successful run leaves success path and ss.ple_prev unchanged.
        pf.should_stop = [] { return false; };
        ss.ple_prev[0] = 303;
        ss.ple_prev[1] = 404;
        err.clear();
        const bool normal_ok = pf.run(tokens.data(), 0, 0, err);
        const bool normal_idle = cudaStreamQuery(cs) == cudaSuccess;
        check("normal successful run succeeds with ss.ple_prev unchanged",
              normal_ok && err.empty() && normal_idle && ss.ple_prev[0] == 303 && ss.ple_prev[1] == 404);

        // (e) Batched prefill::kv_append (FP32 & BF16, INT8 & FP16) bulk D2H parity for 2 KV heads and TP=2 1 KV head.
        check("batched prefill::kv_append bulk D2H parity matches inline host writes (INT8/FP16, BF16/FP32, 1 & 2 KV heads)",
              test_batched_kv_append_bulk_d2h(cs, refill_stream, 2) &&
                  test_batched_kv_append_bulk_d2h(cs, refill_stream, 1));

        // (f) Streamed KV (kv_mode == 1) creates history_copy for both RAM and disk-backed sessions and drains it on failure.
        check("kv_mode == 1 drains history_copy on failure independently of compute stream before borrowed-buffer refill",
              test_streamed_kv_history_drain_on_fail(wt, g, tokens.data(), kChunk, cs, refill_stream));

        const auto [once, aborted] = test_tp_ple(wt, g, tokens.data(), kChunk, cs);
        check("TP=2 rank 1 lands ready final PLE rows without gathering them again", once);
        check("TP=2 asymmetric stage_history failure aborts TpPleShare without deadlocking ~Run()", aborted);

        const cudaError_t last_err = cudaGetLastError();
        check("no lingering CUDA error", last_err == cudaSuccess);
    }

    pf.reset();
    ss.qsa_states = nullptr;
    cudaStreamDestroy(refill_stream);
    cudaStreamDestroy(cs);
    cudaFree(borrow);
    cudaFreeHost(pinned_blob);
    return failures != 0 ? 1 : 0;
}
