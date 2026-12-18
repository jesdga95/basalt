// src/models/mistral5/prompt.cpp - the prompt path's buffers, its borrowing from the tier, its products and the staging
// of the experts off the card (prompt.hpp).
#include "models/mistral5/prompt.hpp"

#include "basalt/core/device_take.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/session_internal.hpp"

#include <cublas_v2.h>

#include <algorithm>
#include <numeric>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;
namespace mmq = basalt::prefill::mmq;

namespace {

constexpr uint64_t kBlasWorkspace = 32ull << 20;

constexpr int kTypeMxfp4 = 39, kTypeMxfp8 = 46;
constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kMargin = 256 * kMiB;   // beside the path's own bytes: the products' launch scratch

uint64_t align256(uint64_t n) { return (n + 255ull) & ~255ull; }

int64_t prompt_proj_width(const Geometry& g) {
    return std::max<int64_t>((int64_t) g.gdp.conv_cols() + g.gdp.out_cols(), (int64_t) g.n_head * g.head_dim + 2 * g.head_dim);
}

struct PromptPlan {
    uint64_t total = 0;
    // All pointers below are populated when `base != nullptr` (otherwise only `total` is computed).
    void *xq = nullptr, *sort_scr = nullptr, *xq_lat = nullptr, *xq_h = nullptr, *blas_ws = nullptr;
    int32_t *iota = nullptr, *bounds1 = nullptr, *bounds = nullptr, *tok = nullptr, *dst = nullptr, *exp = nullptr, *blk = nullptr;
    float* h = nullptr;
    const void **up_ptrs = nullptr, **dn_ptrs = nullptr;
    uint16_t* xb = nullptr;
};

// Single-buffer layout for PromptPath: persistent chunk buffers first, then one shared phase arena whose disjoint
// sub-regions hold (A) moe_start + sub-batched experts, (B) gdp, (C) sdsa, and (D) mlp/shared_expert/moe_finish/mtp_history.
PromptPlan plan_prompt(const Geometry& g, int rows, int64_t context, uint8_t* base, Work& w) {
    PromptPlan p;
    const int64_t R = rows, E = g.n_embd, F = g.n_ff_exp, LT = g.n_latent, k = g.n_used;
    const int64_t P_all = R * k;
    const int64_t sub = std::min<int64_t>(R, PromptPath::kExpSubRows);
    const int64_t Ps = sub * k;
    const int64_t wide = std::max<int64_t>({g.n_ff, F, (int64_t) g.n_head * g.head_dim, 2 * E});
    const int64_t proj_w = prompt_proj_width(g);
    const int64_t kw_rows = 16 * ((g.idx_dim + g.idx_heads + 15) / 16);

    w = Work{};
    w.R = rows;
    w.score_cap = std::max<int64_t>((int64_t) std::min(rows, kRows) * context, rows > kRows ? (int64_t) 1 << 24 : 0);
    w.pass = (int) std::min<int64_t>(rows, std::max<int64_t>(kRows, std::min<int64_t>(1024, w.score_cap / g.top_k)));

    uint64_t off = 0;
    auto take = [&](uint64_t& cur, size_t bytes) -> void* {
        const uint64_t at = cur;
        cur = align256(cur + std::max<size_t>(bytes, 16));
        return base ? (void*) (base + at) : nullptr;
    };
    auto take_f = [&](uint64_t& cur, int64_t n) -> float* { return (float*) take(cur, (size_t) n * 4); };

    // ---- Persistent buffers (live across phases of a chunk) ----
    w.streams = take_f(off, R * kStreams * E);
    w.upd = take_f(off, R * E);
    w.hn = take_f(off, R * E);
    w.ex_rows = take_f(off, P_all * LT);
    w.rw = take_f(off, P_all);
    w.ids = (int32_t*) take(off, (size_t) P_all * 4);
    w.io = (int32_t*) take(off, (size_t) 2 * R * 4);
    p.xq = take(off, std::max(mmq::q8_bytes(R, wide), prefill::mxfp8::act_bytes(R, wide)));
    p.xb = (uint16_t*) take(off, (size_t) R * E * 2);
    p.iota = (int32_t*) take(off, (size_t) R * 4);
    p.bounds1 = (int32_t*) take(off, 8);
    p.up_ptrs = (const void**) take(off, (size_t) g.n_moe * g.n_expert * sizeof(void*));
    p.dn_ptrs = (const void**) take(off, (size_t) g.n_moe * g.n_expert * sizeof(void*));
    p.blas_ws = take(off, kBlasWorkspace);

    // ---- Shared phase arena: w.xa sits at the start, followed by disjoint phase branches ----
    const uint64_t arena0 = off;
    w.xa = take_f(off, R * E);
    const uint64_t after_xa = off;
    uint64_t peak = after_xa;

    // Phase A: moe_start (w.xr, w.rlog, w.lat) + sub-batched PromptPath::experts()
    uint64_t pa = after_xa;
    w.xr = take_f(pa, R * E);
    w.rlog = take_f(pa, R * g.n_expert);
    w.lat = take_f(pa, R * LT);
    p.sort_scr = take(pa, bk::moe_sort_scratch((int) Ps, g.n_expert));
    p.bounds = (int32_t*) take(pa, (size_t) (g.n_expert + 1) * 4);
    p.blk = (int32_t*) take(pa, (size_t) (g.n_expert + 1) * 4);
    p.tok = (int32_t*) take(pa, (size_t) Ps * 4);
    p.dst = (int32_t*) take(pa, (size_t) Ps * 4);
    p.exp = (int32_t*) take(pa, (size_t) Ps * 4);
    p.xq_lat = take(pa, prefill::mxfp8::act_bytes(sub, LT));
    p.xq_h = take(pa, prefill::mxfp8::act_bytes(Ps, F));
    p.h = take_f(pa, Ps * F);
    peak = std::max(peak, pa);

    // Phase B & C share w.proj right after w.xa, then branch into GDP vs SDSA
    uint64_t p_proj = after_xa;
    w.proj = take_f(p_proj, R * proj_w);
    const uint64_t after_proj = p_proj;

    // Phase B: GDP
    uint64_t pb = after_proj;
    w.conv = take_f(pb, R * g.gdp.conv_cols());
    w.ab = take_f(pb, R * g.gdp.heads * (1 + g.gdp.n));
    w.go = take_f(pb, R * g.gdp.out_cols());
    w.gn = take_f(pb, R * g.gdp.out_cols());
    peak = std::max(peak, pb);

    // Phase C: SDSA (also used by mtp_history's sdsa_keys after w.xa is computed)
    uint64_t pc = after_proj;
    w.xln = take_f(pc, R * E);
    w.iq = take_f(pc, R * g.idx_heads * g.idx_dim);
    w.kw = take_f(pc, R * kw_rows);
    w.qf = take_f(pc, R * g.idx_heads * g.idx_dim);
    w.qw = take_f(pc, R * kIdxMaxHeads);
    w.att = take_f(pc, R * g.n_head * g.head_dim);
    w.scores = take_f(pc, w.score_cap);
    w.sel = (int32_t*) take(pc, (size_t) w.pass * g.top_k * 4);
    w.attn_scr = take(pc, attn_scratch_bytes(w.pass, g.n_head, g.top_k, context));
    peak = std::max(peak, pc);

    // Phase D: MLP / shared_expert / moe_finish / mtp_history pre-sdsa (w.xr is at after_xa; w.xf/w.ffh follow it)
    uint64_t pd = after_xa + align256((size_t) R * E * 4);   // leaves w.xr untouched for mtp_history
    w.xf = take_f(pd, R * E);
    w.ffh = take_f(pd, R * wide);
    w.routed = take_f(pd, R * E);
    w.latn = take_f(pd, R * LT);
    peak = std::max(peak, pd);

    (void) arena0;
    p.total = peak;
    return p;
}

}  // namespace

PromptPath::PromptPath(Mistral5Model& m) : m_(m), w_(std::make_unique<Work>()) {}

PromptPath::~PromptPath() {
    if (copy_) cudaStreamSynchronize(copy_);
    free_all();
    for (cudaEvent_t e : {copied_[0], copied_[1], done_[0], done_[1], staged_})
        if (e) cudaEventDestroy(e);
    if (io_h_) cudaFreeHost(io_h_);
    if (blas_) cublasDestroy((cublasHandle_t) blas_);
    if (copy_) cudaStreamDestroy(copy_);
}

bool PromptPath::init(std::string& err) {
    if (cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking) != cudaSuccess) {
        err = "cannot create the prompt's copy stream";
        return false;
    }
    for (cudaEvent_t* e : {&copied_[0], &copied_[1], &done_[0], &done_[1], &staged_})
        if (cudaEventCreateWithFlags(e, cudaEventDisableTiming) != cudaSuccess) {
            err = "cannot create the prompt's events";
            return false;
        }
    if (cudaHostAlloc((void**) &io_h_, (size_t) 2 * kMaxChunk * 4, cudaHostAllocDefault) != cudaSuccess) {
        io_h_ = nullptr;
        err = "cannot pin the prompt's staging";
        return false;
    }
    cublasHandle_t h = nullptr;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
        err = "cannot open cuBLAS for the prompt path";
        return false;
    }
    blas_ = h;
    cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
    mmq_ = std::make_unique<mmq::Context>();
    return true;
}

// The bytes of the buffers alloc_all takes (the staging apart).
uint64_t PromptPath::min_reserve_bytes(const Geometry& g, int64_t context) {
    Work w;
    return plan_prompt(g, kMinChunk, context, nullptr, w).total + 16 * kMiB + kMargin;
}

uint64_t PromptPath::work_bytes(int rows) const {
    Work w;
    return plan_prompt(m_.geo(), rows, m_.context(), nullptr, w).total + 16 * kMiB;
}

bool PromptPath::alloc_all(std::string& err) {
    const Geometry& g = m_.geo();
    Work probe;
    const uint64_t bytes = plan_prompt(g, rows_, m_.context(), nullptr, probe).total;
    bool ok = true;
    uint8_t* base = (uint8_t*) core::device_take(bufs_, (size_t) bytes, ok);
    if (!ok) {
        cudaGetLastError();
        free_all();
        err = "out of device memory for the prompt path's buffers";
        return false;
    }
    const PromptPlan p = plan_prompt(g, rows_, m_.context(), base, *w_);
    xq_ = p.xq;
    iota_ = p.iota;
    bounds1_ = p.bounds1;
    sort_scr_ = p.sort_scr;
    bounds_ = p.bounds;
    tok_ = p.tok;
    dst_ = p.dst;
    exp_ = p.exp;
    xq_lat_ = p.xq_lat;
    xq_h_ = p.xq_h;
    blk_ = p.blk;
    h_ = p.h;
    up_ptrs_ = p.up_ptrs;
    dn_ptrs_ = p.dn_ptrs;
    xb_ = p.xb;
    blas_ws_ = p.blas_ws;
    std::vector<int32_t> iota((size_t) rows_);
    std::iota(iota.begin(), iota.end(), 0);
    cudaMemcpy(iota_, iota.data(), iota.size() * 4, cudaMemcpyHostToDevice);
    return true;
}

void PromptPath::free_all() {
    for (void* p : bufs_) cudaFree(p);
    bufs_.clear();
    if (staging_) cudaFree(staging_);
    staging_ = nullptr;
    stage_n_ = 0;
    *w_ = Work{};
}

bool PromptPath::begin(cudaStream_t st, int rows, std::string& err) {
    if (began_ && last_stream_ && last_stream_ != st) cudaStreamSynchronize(last_stream_);
    // the buffers' rows: the read's, in steps of kMinChunk, at most kMaxChunk
    if (!began_) fit_ = kMaxChunk;   // a fresh read tries the widest buffers again
    const int want = std::min(fit_, (std::max(rows, 1) + kMinChunk - 1) / kMinChunk * kMinChunk);
    if (began_ && rows_ >= want) {
        last_stream_ = st;
        return true;
    }
    if (began_ && !end(st, err)) return false;
    rows_ = want;
    const Geometry& g = m_.geo();
    core::ExpertTier* tier = m_.tier();
    const int NE = g.n_expert, NL = g.n_moe;
    const uint64_t slot = m_.stage_slot();
    if (cudaStreamSynchronize(st) != cudaSuccess || !m_.experts()->prompt_begin(st, err) || cudaStreamSynchronize(st) != cudaSuccess) {
        if (err.empty()) err = "the session stream failed";
        return false;
    }
    tier->settle();
    const auto most_off = [&] {
        int most = 0;
        for (int l = 0; l < NL; ++l) {
            int n = 0;
            for (int e = 0; e < NE; ++e) n += tier->locate(l, e).dev == nullptr;
            most = std::max(most, n);
        }
        return most;
    };
    // the room: the buffers, and two layers' staging of the experts off the card, which grows as the tier lends
    uint64_t own = work_bytes(rows_) + kMargin;
    int most = most_off();
    bool shrunk = false;
    for (int round = 0;; ++round) {
        const uint64_t need = own + 2 * (uint64_t) most * slot;   // above the tier's floor
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        const uint64_t avail = free_b > tier->free_floor() ? free_b - tier->free_floor() : 0;
        if (avail >= need) break;
        if (!shrunk) {
            shrunk = true;
            tier->shrink();
            tier->settle();
            most = most_off();
            round = -1;
            continue;
        }
        // lending takes slots from every layer, so the staging grows by about two slots for each one a layer gives up
        const uint64_t short_b = need - avail, ask = need + short_b / 4 + 2 * short_b / (uint64_t) NL;
        const bool lent = round < 8 && tier->partial_lend() && tier->lend(ask);
        if (!lent && rows_ > kMinChunk) {   // pick the widest multiple of kMinChunk that fits beside the staging
            int best = kMinChunk;
            const uint64_t stage_b = 2 * (uint64_t) most * slot;
            for (int r = ((rows_ - 1) / kMinChunk) * kMinChunk; r >= kMinChunk; r -= kMinChunk) {
                if (work_bytes(r) + kMargin + stage_b <= avail) {
                    best = r;
                    break;
                }
            }
            if (best >= rows_) best = std::max(kMinChunk, rows_ - kMinChunk);
            rows_ = fit_ = best;
            basalt::log::info("basalt mistral5", "prompt path: chunks of %d rows (the card is %llu MiB short for wider)", rows_,
                              (unsigned long long) (short_b >> 20));
            own = work_bytes(rows_) + kMargin;
            round = -1;
            continue;
        }
        if (!lent) {
            basalt::log::warn("basalt mistral5", "prompt path: %llu MiB short after %d lends (%d experts a layer off the card)",
                              (unsigned long long) (short_b >> 20), round, most);
            tier->reclaim(err, true);
            tier->grow();
            m_.experts()->prompt_begin(st, err);
            err = "no room on the card for the prompt path (" + std::to_string(short_b >> 20) + " MiB short)";
            return false;
        }
        tier->settle();
        most = most_off();
    }
    const auto restore_tier = [&] {
        std::string re;
        tier->reclaim(re, true);
        tier->grow();
        m_.experts()->prompt_begin(st, re);
        cudaStreamSynchronize(st);
    };
    if (!m_.experts()->prompt_begin(st, err) || cudaStreamSynchronize(st) != cudaSuccess) {
        restore_tier();
        return false;
    }
    if (!alloc_all(err)) {
        restore_tier();
        return false;
    }
    stage_n_ = most;
    if (most > 0) {
        const size_t bytes = 2 * (size_t) most * slot + 4096;   // zeroed past the last blob: the products read past it
        if (cudaMalloc((void**) &staging_, bytes) != cudaSuccess || cudaMemset(staging_, 0, bytes) != cudaSuccess) {
            cudaGetLastError();
            staging_ = nullptr;
            free_all();
            restore_tier();
            err = "no device memory for the prompt's staging of the experts off the card (" + std::to_string(bytes >> 20) + " MiB)";
            return false;
        }
    }
    bk::NativeExpertLayout L = bk::native_expert_layout(kTypeMxfp4, kTypeMxfp4, g.n_latent, g.n_ff_exp);
    bk::native_expert_gateless(L, g.clamp);
    ram_.assign((size_t) NL, {});
    std::vector<const void*> up((size_t) NL * NE), dn((size_t) NL * NE);
    for (int l = 0; l < NL; ++l) {
        int k = 0;
        for (int e = 0; e < NE; ++e) {
            const uint8_t* dev = tier->locate(l, e).dev;
            if (!dev) {
                dev = staging_ + ((size_t) (l & 1) * stage_n_ + k) * slot;
                ram_[(size_t) l].push_back({k++, tier->host_blob(l, e), m_.pack().experts[(size_t) l].blob_bytes});
            }
            up[(size_t) l * NE + e] = dev;
            dn[(size_t) l * NE + e] = dev + L.down_off;
        }
    }
    cudaMemcpyAsync((void*) up_ptrs_, up.data(), up.size() * sizeof(void*), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync((void*) dn_ptrs_, dn.data(), dn.size() * sizeof(void*), cudaMemcpyHostToDevice, st);
    if (cudaStreamSynchronize(st) != cudaSuccess) {
        free_all();
        restore_tier();
        err = "cannot write the prompt's expert tables";
        return false;
    }
    began_ = true;
    last_stream_ = st;
    return true;
}

bool PromptPath::end(cudaStream_t st, std::string& err) {
    if (!began_) return true;
    began_ = false;
    if (last_stream_ && last_stream_ != st) cudaStreamSynchronize(last_stream_);
    last_stream_ = nullptr;
    cudaStreamSynchronize(st);
    cudaStreamSynchronize(copy_);
    free_all();
    core::ExpertTier* tier = m_.tier();
    if (!tier->reclaim(err, true)) return false;
    tier->grow();
    return m_.experts()->prompt_begin(st, err) && cudaStreamSynchronize(st) == cudaSuccess;
}

void PromptPath::stage(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st) {
    cudaEventSynchronize(staged_);
    for (int i = 0; i < rows; ++i) {
        io_h_[i] = tokens ? tokens[i] : 0;
        io_h_[kMaxChunk + i] = (int32_t) (pos0 + i);
    }
    Work& w = *w_;
    cudaMemcpyAsync(w.io, io_h_, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(w.io + w.R, io_h_ + kMaxChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
}

void PromptPath::issue(int l) {
    const int b = l & 1;
    const uint64_t slot = m_.stage_slot();
    cudaStreamWaitEvent(copy_, done_[b], 0);
    for (const Staged& x : ram_[(size_t) l])
        cudaMemcpyAsync(staging_ + ((size_t) b * stage_n_ + x.k) * slot, x.host, x.bytes, cudaMemcpyHostToDevice, copy_);
    cudaEventRecord(copied_[b], copy_);
}

void PromptPath::start(cudaStream_t st) {
    if (!staging_) return;
    cudaEventRecord(done_[0], st);   // the chunk before's last reads of the staging come first
    cudaEventRecord(done_[1], st);
    for (int l = 0; l < std::min(2, m_.geo().n_moe); ++l) issue(l);
}

void PromptPath::mx8(const Mx8& m, const float* x, int rows, float* y, cudaStream_t st) {
    if (loaded_.insert({kTypeMxfp8, m.rows}).second) mmq::load(kTypeMxfp8, m.rows);
    const int32_t b[2] = {0, rows};
    cudaMemcpyAsync(bounds1_, b, 8, cudaMemcpyHostToDevice, st);   // pageable: copied before the call returns
    mmq::quantize(x, nullptr, xq_, kTypeMxfp8, m.K, m.K, rows, st);
    mmq::Product p;
    p.w = m.w;
    p.type = kTypeMxfp8;
    p.w_rows = m.rows;
    p.w_cols = m.K;
    p.expert_bytes = 0;
    p.n = 1;
    p.xq = xq_;
    p.bounds = bounds1_;
    p.ids = iota_;
    p.total_rows = rows;
    p.max_rows = rows;
    p.dst = y;
    p.ld_dst = m.rows;
    mmq_->run(p, st);
}

void PromptPath::bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y,
                      cudaStream_t st) {
    if (K > m_.geo().n_embd) throw std::runtime_error("mistral5 prompt bf16: K past the model width");
    bk::f32_to_bf16_bulk(x, xb_, (int64_t) rows * K, st);
    const cublasHandle_t h = (cublasHandle_t) blas_;
    cublasSetStream(h, st);
    cublasSetWorkspace(h, blas_ws_, kBlasWorkspace);
    const float one = 1.0f, zero = 0.0f;
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n_out, rows, (int) K, &one, w, CUDA_R_16BF, (int) K,
                                          xb_, CUDA_R_16BF, (int) K, &zero, y, CUDA_R_32F, (int) ld_y, CUBLAS_COMPUTE_32F,
                                          CUBLAS_GEMM_DEFAULT);
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("mistral5 prompt bf16: cuBLAS status " + std::to_string((int) e));
}

void PromptPath::experts(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int NE = g.n_expert, k = g.n_used, LT = g.n_latent, F = g.n_ff_exp;
    if (staging_) cudaStreamWaitEvent(st, copied_[l & 1], 0);
    for (int r0 = 0; r0 < rows; r0 += kExpSubRows) {
        const int nr = std::min(kExpSubRows, rows - r0);
        const int P = nr * k;
        const float* lat_sub = lat + (size_t) r0 * LT;
        const int32_t* ids_sub = ids + (size_t) r0 * k;
        float* out_sub = out + (size_t) r0 * k * LT;
        bk::moe_sort(ids_sub, nr, k, NE, sort_scr_, bounds_, tok_, dst_, exp_, st);
        prefill::mxfp8::plan_blocks(bounds_, NE, blk_, st);
        prefill::mxfp8::quantize_tokens(lat_sub, nr, LT, LT, xq_lat_, st);
        prefill::mxfp8::Product up;   // W4A8: the experts' MXFP4 codes widened to E4M3 on the FP8 block-scaled MMA
        up.blobs = reinterpret_cast<const unsigned long long*>(up_ptrs_ + (size_t) l * NE);
        up.w_rows = F;
        up.w_cols = LT;
        up.n = NE;
        up.act = xq_lat_;
        up.act_rows = nr;
        up.bounds = bounds_;
        up.blk_off = blk_;
        up.blocks = prefill::mxfp8::max_blocks(P, NE);
        up.ids = tok_;
        up.dst = h_;
        up.ld_dst = F;
        up.w_mxfp4 = true;
        prefill::mxfp8::run(up, st);
        relu2(h_, h_, (int64_t) P * F, g.clamp, st);
        prefill::mxfp8::quantize_tokens(h_, P, F, F, xq_h_, st);
        prefill::mxfp8::Product dn = up;
        dn.blobs = reinterpret_cast<const unsigned long long*>(dn_ptrs_ + (size_t) l * NE);
        dn.w_rows = LT;
        dn.w_cols = F;
        dn.act = xq_h_;
        dn.act_rows = P;
        dn.ids = nullptr;
        dn.dst_ids = dst_;
        dn.dst = out_sub;
        dn.ld_dst = LT;
        prefill::mxfp8::run(dn, st);
    }
    if (staging_) {   // the buffer is free for the layer after the next
        cudaEventRecord(done_[l & 1], st);
        if (l + 2 < g.n_moe) issue(l + 2);
    }
}

}  // namespace basalt::models::mistral5
