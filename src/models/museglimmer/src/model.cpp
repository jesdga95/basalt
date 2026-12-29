#include "model.hpp"
#include "fa_sm75_prompt.h"
#include "kernels.hpp"
#include "lookup.hpp"

#include "basalt/program/grammar/guard.hpp"
#include "pack.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <unordered_map>

namespace gl {
namespace {
constexpr int kAttnChunk = 8192;
constexpr int kFastAttnMaxKeys = 32768;
// Prompt rows per chunk (GL_PF_ROWS, default 8192). Bounds every PR-scaled prefill buffer and the sliding ring's
// chunk hold; larger chunks amortise the per-chunk weight dequant/allreduce launches but grow those buffers.
int pf_rows() {
    static const int v = []() {
        const char* e = std::getenv("GL_PF_ROWS");
        const int r = e ? std::atoi(e) : 8192;
        return (r >= 512 && r <= 65536) ? r : 8192;
    }();
    return v;
}
// Whether the INT8 prefill path can be requested at all (GL_PF_I8=0 disables it); mirrors prefill_chunk's check.
bool wn_slab_requested() {
    static const bool v = []() {
        const char* e = std::getenv("GL_PF_I8");
        return !e || std::strcmp(e, "0") != 0;
    }();
    return v;
}
constexpr int kPfAttnChunk = 512;
constexpr int kPfMinRows = 32;
constexpr int kPfI8Tile = 4096;   // gate/up int32 token tile: rows * n_ff * 4 stays inside the cu slab

// INT8 prefill weight slab (one full layer per ping-pong buffer): stacked qgkv | o | gate+up | down int8 weights,
// 256-byte aligned, then one float scale slot per stage -- a prefetched layer must never overwrite scales that an
// earlier stage of the same layer still reads. Shared by the allocator and prefill_chunk so they cannot drift.
struct PfWnSlab {
    size_t off_o = 0, off_gu = 0, off_dn = 0, i8_end = 0, sc_off = 0;
    size_t sc_o = 0, sc_g = 0, sc_d = 0, bytes = 0;
};
inline PfWnSlab make_pf_wn_slab(int E, int QD, int HD, int FF) {
    PfWnSlab s;
    const size_t n_qg = (size_t) QD + 2 * HD;  // q | gate | k | v stacked rows: 2*(QD/2) + 2*HD
    s.off_o = n_qg * E;
    s.off_gu = s.off_o + (size_t) E * (QD / 2);
    s.off_dn = s.off_gu + (size_t) FF * E;
    s.i8_end = s.off_dn + (size_t) E * (FF / 2);
    s.sc_off = (s.i8_end + 255) & ~(size_t) 255;
    s.sc_o = n_qg;
    s.sc_g = s.sc_o + E;
    s.sc_d = s.sc_g + FF;
    s.bytes = s.sc_off + (s.sc_d + E) * sizeof(float) + 256;
    return s;
}
// The eager attention path's split plan, shared with the graph path so both launch identical partitions.
AttnPlan make_attn_plan(int rows, int pos0, int window, int fast_keys, bool use_tc) {
    AttnPlan p;
    const int key_start = window > 0 ? std::max(0, pos0 - window + 1) : 0;
    const int key_end = pos0 + rows;
    const int nkeys = key_end - key_start;
    if (use_tc && nkeys >= 1024) {
        // Full attention uses 32-key tiles (16 KB SMEM, 2 CTAs/SM = 256 threads/SM) across 136 splits (2 full
        // 68-SM waves) for rows<=4, or 68 splits (2 CTAs/SM for the two RPC=4 row groups) for rows>4.
        // Sliding window (<=2048 keys) uses 64-key tiles with <=32 splits.
        const int ntiles = (window == 0) ? ((nkeys + 31) / 32) : ((nkeys + 63) / 64);
        const int target_splits = window > 0 ? 32 : (rows <= 4 ? 136 : 68);
        p.nparts = std::max(1, std::min(136, std::min(ntiles, target_splits)));
        p.split = true;
        p.tc = true;
    } else if (nkeys <= fast_keys) {
        int nparts = 1;
        while (nparts < 32 && rows * nparts < 64 && nkeys >= (nparts * 2) * 8) nparts *= 2;
        p.nparts = nparts;
        p.split = nparts > 1;
    } else {
        int nparts = (int) std::max<size_t>(1, std::min<size_t>(128, (size_t) nkeys / 512));
        nparts = std::min(nparts, std::max(1, 256 / rows));
        p.nparts = nparts;
        p.split = true;
    }
    return p;
}
// Full attention: pair rows 2i/2i+1 whose key partitions have the same chunk size, so one KV tile load serves
// both rows while each row keeps its own split range and its own 4-warp merge order.
unsigned make_pair_ok(int rows, int pos0, int nparts, int window, bool allow) {
    if (!allow || window > 0 || rows < 2 || nparts < 2) return 0;
    unsigned mask = 0;
    for (int pi = 0; pi * 2 + 1 < rows; ++pi) {
        const int i = pi * 2;
        const int c0 = (pos0 + i + 1 + nparts - 1) / nparts;
        const int c1 = (pos0 + i + 2 + nparts - 1) / nparts;
        if (c0 == c1) mask |= 1u << pi;
    }
    return mask;
}
inline void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
inline void ckb(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string(what) + ": cublas status " + std::to_string((int) s));
}

constexpr char kDiskMagic[8] = {'G', 'L', 'C', 'A', 'C', 'H', '0', '1'};
constexpr uint32_t kDiskVersion = 1;

template <class T>
void disk_wr(std::ostream& f, const T& v) {
    f.write(reinterpret_cast<const char*>(&v), sizeof(T));
}
template <class T>
bool disk_rd(std::istream& f, T& v) {
    f.read(reinterpret_cast<char*>(&v), sizeof(T));
    return (bool) f;
}
void disk_wr_vec32(std::ostream& f, const std::vector<uint32_t>& v) {
    disk_wr<uint64_t>(f, v.size());
    if (!v.empty()) f.write(reinterpret_cast<const char*>(v.data()), (std::streamsize) (v.size() * sizeof(uint32_t)));
}
bool disk_rd_vec32(std::istream& f, std::vector<uint32_t>& v) {
    uint64_t n = 0;
    if (!disk_rd(f, n) || n > (1ull << 28)) return false;
    v.resize((size_t) n);
    if (n && !f.read(reinterpret_cast<char*>(v.data()), (std::streamsize) (n * sizeof(uint32_t)))) return false;
    return true;
}
void disk_wr_vec64(std::ostream& f, const std::vector<uint64_t>& v) {
    disk_wr<uint64_t>(f, v.size());
    if (!v.empty()) f.write(reinterpret_cast<const char*>(v.data()), (std::streamsize) (v.size() * sizeof(uint64_t)));
}
bool disk_rd_vec64(std::istream& f, std::vector<uint64_t>& v) {
    uint64_t n = 0;
    if (!disk_rd(f, n) || n > (1ull << 28)) return false;
    v.resize((size_t) n);
    if (n && !f.read(reinterpret_cast<char*>(v.data()), (std::streamsize) (n * sizeof(uint64_t)))) return false;
    return true;
}
void disk_wr_bytes(std::ostream& f, const std::vector<uint8_t>& b) {
    disk_wr<uint64_t>(f, b.size());
    if (!b.empty()) f.write(reinterpret_cast<const char*>(b.data()), (std::streamsize) b.size());
}
bool disk_rd_bytes(std::istream& f, std::vector<uint8_t>& b) {
    uint64_t n = 0;
    if (!disk_rd(f, n) || n > (1ull << 34)) return false;
    b.resize((size_t) n);
    if (n && !f.read(reinterpret_cast<char*>(b.data()), (std::streamsize) n)) return false;
    return true;
}
void disk_wr_kv(std::ostream& f, const HostKv& kv) {
    disk_wr<uint32_t>(f, (uint32_t) kv.k.size());
    for (size_t i = 0; i < kv.k.size(); ++i) {
        disk_wr_bytes(f, kv.k[i]);
        disk_wr_bytes(f, kv.v[i]);
    }
}
bool disk_rd_kv(std::istream& f, HostKv& kv) {
    uint32_t n = 0;
    if (!disk_rd(f, n) || n > 4096) return false;
    kv.k.resize(n);
    kv.v.resize(n);
    for (uint32_t i = 0; i < n; ++i)
        if (!disk_rd_bytes(f, kv.k[i]) || !disk_rd_bytes(f, kv.v[i])) return false;
    return true;
}
}  // namespace

Engine::Engine(const std::string& gguf_path, const std::string& dflash_path, int max_ctx, int spec) {
    try {
        if (Pack::is_pack_file(gguf_path)) main_.reset(new Pack(gguf_path));
        else main_ = std::make_unique<Gguf>(gguf_path);
        const Gguf& g = *main_;
        std::string arch = g.get_s("general.architecture");
        if (arch != "muse-glimmer" && arch != "museglimmer")
            throw std::runtime_error("not a Muse-Glimmer GGUF (architecture '" + arch + "')");
        const std::string p = arch + ".";
        E_ = (int) g.need_i(p + "embedding_length");
        F_ = (int) g.need_i(p + "feed_forward_length");
        NL_ = (int) g.need_i(p + "block_count");
        NH_ = (int) g.need_i(p + "attention.head_count");
        NKV_ = (int) g.need_i(p + "attention.head_count_kv");
        HD_ = (int) g.need_i(p + "attention.key_length");
        FF_ = F_;
        QD_ = NH_ * HD_;
        KD_ = NKV_ * HD_;
        rms_eps_ = (float) g.get_f(p + "attention.layer_norm_rms_epsilon", 1e-5);
        post_eps_ = (float) g.get_f(p + "attention.post_norm_epsilon", 1e-8);
        q_scale_ = (float) g.get_f(p + "attention.q_scale", 1.0);
        rope_base_ = (float) g.get_f(p + "rope.freq_base", 500000.0);
        out_mult_ = (float) g.get_f(p + "logit_scale", g.get_f(p + "output_multiplier", 0.1961161345));
        softcap_ = (float) g.get_f(p + "final_logit_softcapping", 20.0);
        {
            std::vector<int64_t> sw = g.get_ia(p + "attention.sliding_window_pattern");
            if ((int) sw.size() != NL_) throw std::runtime_error("sliding_window_pattern length mismatch");
            sliding_.resize(sw.size());
            for (size_t i = 0; i < sw.size(); ++i) sliding_[i] = sw[i] != 0;
        }
        const Tensor& temb = g.t("token_embd.weight");
        vocab_ = (int) temb.ne[1];
        local_vocab_ = vocab_ / 2;
        if (local_vocab_ * 2 != vocab_) throw std::runtime_error("vocabulary must split evenly over two cards");
        // A pack pads the vocabulary to whole 128-row tiles; its real count comes from the metadata.
        vocab_real_ = (int) g.get_i(p + "vocab_size", vocab_);
        // special tokens
        try {
            const auto& toks = g.tokens();
            for (size_t i = 0; i < toks.size(); ++i) {
                if (toks[i] == "<|patch|>") pad_id_ = (int) i;
                else if (toks[i] == "<|end_of_text|>") eos_id_ = (uint32_t) i;
                else if (toks[i] == "<|eot|>") eot_id_ = (uint32_t) i;
                else if (toks[i] == "<|start|>") start_id_ = (uint32_t) i;
                else if (toks[i] == "<|message|>") msg_id_ = (uint32_t) i;
                else if (toks[i] == "<|eom|>") eom_id_ = (uint32_t) i;
            }
        } catch (...) {}
        eos_id_ = (uint32_t) g.get_i("tokenizer.ggml.eos_token_id", (int64_t) eos_id_);
        eot_id_ = (uint32_t) g.get_i("tokenizer.ggml.eot_token_id", (int64_t) eot_id_);

        int ndev = 0;
        cudaGetDeviceCount(&ndev);
        if (ndev < 2) throw std::runtime_error("Muse-Glimmer TP2 needs 2 visible CUDA devices (got " + std::to_string(ndev) + ")");
        for (int d = 0; d < 2; ++d) {
            ck(cudaSetDevice(d), "set device");
            ckb(cublasCreate(&blas_[d]), "cublasCreate");
        }
        {
            cudaError_t e0, e1;
            ck(cudaSetDevice(0), "set device");
            e0 = cudaDeviceEnablePeerAccess(1, 0);
            if (e0 == cudaErrorPeerAccessAlreadyEnabled) e0 = cudaSuccess;
            ck(cudaSetDevice(1), "set device");
            e1 = cudaDeviceEnablePeerAccess(0, 0);
            if (e1 == cudaErrorPeerAccessAlreadyEnabled) e1 = cudaSuccess;
            if (e0 == cudaSuccess && e1 == cudaSuccess) {
                for (int d = 0; d < 2; ++d) {
                    ck(cudaSetDevice(d), "set device");
                    if (cudaEventCreateWithFlags(&peer_ev_[d], cudaEventDisableTiming) != cudaSuccess) p2p_ = false;
                    ck(cudaStreamCreateWithFlags(&st_[d], cudaStreamNonBlocking), "stream create");
                    ck(cudaStreamCreateWithFlags(&pf_deq_st_[d], cudaStreamNonBlocking), "pf deq stream create");
                    ck(cudaEventCreateWithFlags(&pf_deq_ev_[d], cudaEventDisableTiming), "pf deq ev create");
                    ck(cudaEventCreateWithFlags(&pf_gemm_ev_[d], cudaEventDisableTiming), "pf gemm ev create");
                    for (int e = 0; e < 3; ++e)
                        ck(cudaEventCreateWithFlags(&pf_wn_ev_[d][e], cudaEventDisableTiming), "pf wn ev create");
                }
                p2p_ = (peer_ev_[0] != nullptr && peer_ev_[1] != nullptr);
            } else {
                (void) cudaGetLastError();
                p2p_ = false;
            }
            std::fprintf(stderr, "glimmer-tp2: P2P allreduce %s\n", p2p_ ? "enabled" : "unavailable (host path)");
        }
        ctx_ = max_ctx > 0 ? max_ctx : 8192;
        spec_ = spec;
        if (const char* dbg = std::getenv("GL_DEBUG_DIR")) debug_dir_ = dbg;
        const size_t pin_bytes = (size_t) kMaxT * (size_t) E_ * sizeof(float);
        for (int d = 0; d < 2; ++d) {
            ck(cudaSetDevice(d), "set device");
            ck(cudaHostAlloc((void**) &pin_[d], pin_bytes, cudaHostAllocDefault), "cudaHostAlloc");
        }
        load_main();
        if (!dflash_path.empty() && spec_ > 0) load_drafter(dflash_path);
        std::fprintf(stderr, "glimmer-tp2: loaded %d layers, embd %d, vocab %d, ctx %d, %s\n", NL_, E_, vocab_, ctx_,
                     has_draft_ ? "dflash drafter on" : "no drafter");
    } catch (...) {
        for (auto& a : allocs_) { cudaSetDevice(a.first); cudaFree(a.second); }
        allocs_.clear();
        for (int d = 0; d < 2; ++d) {
            if (pin_[d]) { cudaFreeHost(pin_[d]); pin_[d] = nullptr; }
            if (blas_[d]) { cublasDestroy(blas_[d]); blas_[d] = nullptr; }
        }
        throw;
    }
}

Engine::~Engine() {
    for (auto& ge : graphs_)
    {
        if (ge.exec) cudaGraphExecDestroy(ge.exec);
        if (ge.exec1) cudaGraphExecDestroy(ge.exec1);
    }
    graphs_.clear();
    for (int i = 0; i < 16; ++i) {
        if (draft_graphs_[i]) { cudaGraphExecDestroy(draft_graphs_[i]); draft_graphs_[i] = nullptr; }
    }
    for (auto& a : allocs_) { cudaSetDevice(a.first); cudaFree(a.second); }
    allocs_.clear();
    for (int d = 0; d < 2; ++d) {
        if (pin_[d]) { cudaFreeHost(pin_[d]); pin_[d] = nullptr; }
        if (blas_[d]) { cublasDestroy(blas_[d]); blas_[d] = nullptr; }
        if (peer_ev_[d]) { cudaEventDestroy(peer_ev_[d]); peer_ev_[d] = nullptr; }
        if (pf_deq_ev_[d]) { cudaSetDevice(d); cudaEventDestroy(pf_deq_ev_[d]); pf_deq_ev_[d] = nullptr; }
        if (pf_gemm_ev_[d]) { cudaSetDevice(d); cudaEventDestroy(pf_gemm_ev_[d]); pf_gemm_ev_[d] = nullptr; }
        for (int e = 0; e < 3; ++e)
            if (pf_wn_ev_[d][e]) { cudaSetDevice(d); cudaEventDestroy(pf_wn_ev_[d][e]); pf_wn_ev_[d][e] = nullptr; }
        if (pf_deq_st_[d]) { cudaSetDevice(d); cudaStreamDestroy(pf_deq_st_[d]); pf_deq_st_[d] = nullptr; }
        if (st_[d]) { cudaSetDevice(d); cudaStreamDestroy(st_[d]); st_[d] = nullptr; }
    }
    if (d_hsel_pin_) { cudaFreeHost(d_hsel_pin_); d_hsel_pin_ = nullptr; }
    for (int d = 0; d < 2; ++d)
    {
        if (tk_pin_[d]) { cudaFreeHost(tk_pin_[d]); tk_pin_[d] = nullptr; }
        if (am_pin_[d]) { cudaFreeHost(am_pin_[d]); am_pin_[d] = nullptr; }
        if (smp_pin_[d]) { cudaFreeHost(smp_pin_[d]); smp_pin_[d] = nullptr; }
        if (sc_[d].uids_pin) { cudaFreeHost(sc_[d].uids_pin); sc_[d].uids_pin = nullptr; }
    }
}

void Engine::alloc_dev(int dev, size_t bytes, void** out) {
    ck(cudaSetDevice(dev), "set device");
    void* p = nullptr;
    ck(cudaMalloc(&p, bytes), "cudaMalloc");
    ck(cudaMemset(p, 0, bytes), "cudaMemset");
    allocs_.push_back({dev, p});
    *out = p;
}

void Engine::upload(int dev, const void* host, size_t bytes, void** out) {
    alloc_dev(dev, bytes, out);
    ck(cudaSetDevice(dev), "set device");
    ck(cudaMemcpy(*out, host, bytes, cudaMemcpyHostToDevice), "upload");
}

void Engine::free_dev(int dev, void* ptr) {
    if (!ptr) return;
    ck(cudaSetDevice(dev), "set device");
    ck(cudaFree(ptr), "cudaFree");
    for (auto it = allocs_.begin(); it != allocs_.end(); ++it)
        if (it->second == ptr) { allocs_.erase(it); return; }
}

void Engine::convert_q8s(int dev, QWeight& w) {
    if ((w.type != T_Q6_K && w.type != T_Q8_0 && w.type != T_BF16) || w.q8s.q) return;
    ck(cudaSetDevice(dev), "set device");
    Q8S s;
    if (w.type == T_Q6_K) q8k_to_q8s(w.data, w.row_stride, w.nrows, w.ncols, s, 0);
    else if (w.type == T_Q8_0) q8_0_to_q8s(w.data, w.row_stride, w.nrows, w.ncols, s, 0);
    else bf16_to_q8s(w.data, w.row_stride, w.nrows, w.ncols, s, 0);
    allocs_.push_back({dev, s.q});
    allocs_.push_back({dev, s.d});
    free_dev(dev, const_cast<void*>(w.data));
    w.data = nullptr;
    w.q8s = s;
}

void Engine::convert_q6s(int dev, QWeight& w) {
    if (w.type != T_Q6_K || w.q6s.ql) return;
    ck(cudaSetDevice(dev), "set device");
    Q6S s;
    q6k_to_q6s(w.data, w.row_stride, w.nrows, w.ncols, s, 0);
    allocs_.push_back({dev, s.ql});
    allocs_.push_back({dev, s.qh});
    allocs_.push_back({dev, s.sc});
    allocs_.push_back({dev, s.d});
    free_dev(dev, const_cast<void*>(w.data));
    w.data = nullptr;
    w.q6s = s;
}

void Engine::convert_q4ks(int dev, QWeight& w) {
    if (w.type != T_Q4_K || w.ks.q) return;
    ck(cudaSetDevice(dev), "set device");
    Q4KS s;
    q4k_to_q4ks(w.data, w.row_stride, w.nrows, w.ncols, s, 0);
    allocs_.push_back({dev, s.q});
    allocs_.push_back({dev, s.ab});
    allocs_.push_back({dev, s.dm});
    free_dev(dev, const_cast<void*>(w.data));
    w.data = nullptr;
    w.ks = s;
}

void Engine::convert_iq4s(int dev, QWeight& w) {
    static const bool disabled = std::getenv("GL_NO_IQ4S") != nullptr;
    if (disabled || w.iq4s.q || (w.ncols % 256) != 0) return;
    if (w.type != T_IQ3_S && w.type != T_IQ3_XXS && w.type != T_IQ4_XS && w.type != T_Q3_K &&
        w.type != T_IQ2_S && w.type != T_IQ2_XS && w.type != T_IQ2_XXS && w.type != T_Q2_K) return;
    ck(cudaSetDevice(dev), "set device");
    IQ4S s;
    to_iq4s(w.data, w.type, w.row_stride, w.nrows, w.ncols, s, 0);
    allocs_.push_back({dev, s.q});
    allocs_.push_back({dev, s.bd});
    if (s.sc) allocs_.push_back({dev, s.sc});
    if (s.sc2) allocs_.push_back({dev, s.sc2});
    if (s.m2) allocs_.push_back({dev, s.m2});
    free_dev(dev, const_cast<void*>(w.data));
    w.data = nullptr;
    w.iq4s = s;
}

void Engine::upload_vec(const Tensor& t, int dev, float** out, bool centered) {
    if (t.type == T_F32 && !centered) {
        upload(dev, t.data, t.nbytes, (void**) out);
        return;
    }
    if (t.type == T_BF16 || (t.type == T_F32 && centered)) {
        // The pack's norms are BF16 as stored; a GGUF's may be F32. Both upload as the engine's F32. A pack's layer
        // norms are centered (the kernel reads 1 + w); upstream adds the one here so its kernels read plain weights.
        const size_t n = t.nbytes / (t.type == T_BF16 ? 2 : 4);
        std::vector<float> f(n);
        if (t.type == T_BF16) {
            const uint16_t* src = (const uint16_t*) t.data;
            for (size_t i = 0; i < n; ++i) {
                uint32_t w = ((uint32_t) src[i]) << 16;
                std::memcpy(&f[i], &w, sizeof(float));
                if (centered) f[i] += 1.0f;
            }
        } else {
            const float* src = (const float*) t.data;
            for (size_t i = 0; i < n; ++i) f[i] = centered ? src[i] + 1.0f : src[i];
        }
        upload(dev, f.data(), n * sizeof(float), (void**) out);
        return;
    }
    throw std::runtime_error("expected F32/BF16 tensor for " + t.name);
}

/// A pack tensor's FP32 scalar (an NVFP4 matrix's weight_scale_2, held as <name>.scale).
static float pack_scale_f32(const Gguf& g, const std::string& name) {
    const Tensor& t = g.t(name);
    if (t.type != T_F32 || t.nbytes < 4) throw std::runtime_error(name + ": expected an F32 scalar");
    float v;
    std::memcpy(&v, t.data, 4);
    return v;
}

QWeight Engine::row_split(const Tensor& t, int dev, int rank, int rows_total, int ncols) {
    if (t.ne[1] != rows_total) throw std::runtime_error(t.name + ": row count mismatch");
    const int half = rows_total / 2;
    QWeight w;
    w.type = t.type;
    w.ncols = ncols;
    w.nrows = half;
    w.row_stride = t.row_bytes();
    const uint8_t* src = t.data + (size_t) rank * half * w.row_stride;
    upload(dev, src, (size_t) half * w.row_stride, (void**) &w.data);
    return w;
}

QWeight Engine::col_split(const Tensor& t, int dev, int rank, int ncols_local, int rows_total) {
    if (t.ne[1] != rows_total) throw std::runtime_error(t.name + ": row count mismatch");
    const TypeInfo ti = type_info(t.type);
    const size_t full_row = t.row_bytes();
    const size_t local_row = (size_t) ncols_local / (size_t) ti.block * (size_t) ti.bytes;
    const size_t off = (size_t) rank * local_row;
    std::vector<uint8_t> tmp((size_t) rows_total * local_row);
    for (int r = 0; r < rows_total; ++r)
        std::memcpy(tmp.data() + (size_t) r * local_row, t.data + (size_t) r * full_row + off, local_row);
    QWeight w;
    w.type = t.type;
    w.ncols = ncols_local;
    w.nrows = rows_total;
    w.row_stride = local_row;
    upload(dev, tmp.data(), tmp.size(), (void**) &w.data);
    return w;
}

QWeight Engine::vocab_split(const Tensor& t, int dev, int rank) {
    if (t.ne[1] != vocab_) throw std::runtime_error(t.name + ": vocabulary mismatch");
    QWeight w;
    w.type = t.type;
    w.ncols = (int) t.ne[0];
    w.nrows = local_vocab_;
    w.row_stride = t.row_bytes();
    const uint8_t* src = t.data + (size_t) rank * local_vocab_ * w.row_stride;
    upload(dev, src, (size_t) local_vocab_ * w.row_stride, (void**) &w.data);
    return w;
}

void Engine::allreduce2_streams(float* b0, float* b1, size_t nfloats, cudaStream_t s0, cudaStream_t s1) {
    ck(cudaSetDevice(1), "set device");
    ck(cudaEventRecord(peer_ev_[1], s1), "peer event1");
    ck(cudaSetDevice(0), "set device");
    ck(cudaStreamWaitEvent(s0, peer_ev_[1], 0), "peer wait1");
    allreduce2_peer(b0, b1, nfloats, s0);
    ck(cudaEventRecord(peer_ev_[0], s0), "peer event0");
    ck(cudaSetDevice(1), "set device");
    ck(cudaStreamWaitEvent(s1, peer_ev_[0], 0), "peer wait0");
}

void Engine::allreduce2(float* b0, float* b1, size_t nfloats) {
    if (p2p_ && peer_ev_[0] && peer_ev_[1]) {
        allreduce2_streams(b0, b1, nfloats, 0, 0);
        return;
    }
    const size_t bytes = nfloats * sizeof(float);
    ck(cudaSetDevice(0), "set device");
    ck(cudaMemcpy(pin_[0], b0, bytes, cudaMemcpyDeviceToHost), "allreduce d2h0");
    ck(cudaSetDevice(1), "set device");
    ck(cudaMemcpy(pin_[1], b1, bytes, cudaMemcpyDeviceToHost), "allreduce d2h1");
    for (size_t i = 0; i < nfloats; ++i) pin_[0][i] += pin_[1][i];
    ck(cudaSetDevice(0), "set device");
    ck(cudaMemcpy(b0, pin_[0], bytes, cudaMemcpyHostToDevice), "allreduce h2d0");
    ck(cudaSetDevice(1), "set device");
    ck(cudaMemcpy(b1, pin_[0], bytes, cudaMemcpyHostToDevice), "allreduce h2d1");
}

void Engine::allreduce2_f16(__half* b0, __half* b1, size_t nhalves) {
    ck(cudaSetDevice(1), "set device");
    ck(cudaEventRecord(peer_ev_[1], 0), "peer event1");
    ck(cudaSetDevice(0), "set device");
    ck(cudaStreamWaitEvent(0, peer_ev_[1], 0), "peer wait1");
    allreduce2_peer_f16(b0, b1, nhalves, 0);
    ck(cudaEventRecord(peer_ev_[0], 0), "peer event0");
    ck(cudaSetDevice(1), "set device");
    ck(cudaStreamWaitEvent(0, peer_ev_[0], 0), "peer wait0");
}

void Engine::gemm_row(int dev, bool transA, bool transB, int M, int N, int K,
                      const float* A, int lda, const float* B, int ldb, float* C, int ldc) {
    (void) transA; (void) ldc;
    ck(cudaSetDevice(dev), "set device");
    const cublasOperation_t opA = CUBLAS_OP_N;
    const cublasOperation_t opB = transB ? CUBLAS_OP_T : CUBLAS_OP_N;
    const int lda_c = lda, ldb_c = ldb;
    const float alpha = 1.f, beta = 0.f;
    ckb(cublasSgemm(blas_[dev], opB, opA, N, M, K, &alpha, B, ldb_c, A, lda_c, &beta, C, N), "cublasSgemm");
}

void Engine::gemm_qk_half(int dev, int M, int N, int K, const __half* A, const __half* B, float* C) {
    ck(cudaSetDevice(dev), "set device");
    const float alpha = 1.f, beta = 0.f;
    ckb(cublasGemmEx(blas_[dev], CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, B, CUDA_R_16F, K,
                     A, CUDA_R_16F, K, &beta, C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F,
                     CUBLAS_GEMM_DEFAULT_TENSOR_OP), "gemm_qk_half");
}

void Engine::gemm_qk_half_f16acc(int dev, int M, int N, int K, const __half* A, const __half* B, __half* C) {
    ck(cudaSetDevice(dev), "set device");
    const __half alpha = __float2half(1.f), beta = __float2half(0.f);
    ckb(cublasGemmEx(blas_[dev], CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, B, CUDA_R_16F, K,
                     A, CUDA_R_16F, K, &beta, C, CUDA_R_16F, N, CUBLAS_COMPUTE_16F,
                     CUBLAS_GEMM_DEFAULT_TENSOR_OP), "gemm_qk_half_f16acc");
}

void Engine::gemm_i8_f16(int dev, int M, int N, int K, const int8_t * W, const int8_t * X, const float * wscale,
                         const float * ascale, int groups, __half * C) {
    ck(cudaSetDevice(dev), "set device");
    const int kg = K / groups;
    const size_t off = ((size_t) N * K + 255) & ~(size_t) 255;
    const size_t wh_bytes = (size_t) E_ * (size_t) FF_ * 2;  // pf_wh_ capacity
    const size_t avail = wh_bytes > off ? wh_bytes - off : 0;
    int tile = (int) std::min<size_t>((size_t) N, avail / ((size_t) std::max(M, 1) * 4 * (size_t) groups));
    tile = std::max(16, (tile / 16) * 16);  // cuBLAS INT8 tensor-op requires the output row count to be a multiple of 16
    int32_t * scratch = reinterpret_cast<int32_t *>((char *) pf_wh_[dev] + off);
    const int32_t alpha = 1, beta = 0;
    for (int n0 = 0; n0 < N; n0 += tile) {
        const int nt = std::min(tile, N - n0);
        for (int g = 0; g < groups; ++g) {
            int32_t * cg = scratch + (size_t) g * M * nt;
            ckb(cublasGemmEx(blas_[dev], CUBLAS_OP_T, CUBLAS_OP_N, nt, M, kg, &alpha,
                             W + (size_t) n0 * K + (size_t) g * kg, CUDA_R_8I, K,
                             X + (size_t) g * kg, CUDA_R_8I, K, &beta, cg, CUDA_R_32I, nt,
                             CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "gemm_i8_f16");
        }
        gl::i8_scale_sum_f16(scratch, M, nt, n0, N, ascale, groups, wscale, N, C, 0);
    }
}

void Engine::gemm_pv_half(int dev, int M, int K, int N, const __half* P, const __half* V, float* O) {
    ck(cudaSetDevice(dev), "set device");
    const float alpha = 1.f, beta = 0.f;
    ckb(cublasGemmEx(blas_[dev], CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, V, CUDA_R_16F, N,
                     P, CUDA_R_16F, K, &beta, O, CUDA_R_32F, N, CUBLAS_COMPUTE_32F,
                     CUBLAS_GEMM_DEFAULT_TENSOR_OP), "gemm_pv_half");
}

void Engine::load_main() {
    const Gguf& g = *main_;
    onorm_[0] = nullptr;
    upload_vec(g.t("output_norm.weight"), 0, &onorm_[0]);
    upload_vec(g.t("output_norm.weight"), 1, &onorm_[1]);

    std::vector<float> inv(HD_ / 2);
    for (int i = 0; i < HD_ / 2; ++i) inv[i] = (float) std::pow((double) rope_base_, -(double) (2 * i) / (double) HD_);
    for (int d = 0; d < 2; ++d) upload(d, inv.data(), inv.size() * sizeof(float), (void**) &inv_freq_[d]);

    // A pack holds every projection as NVFP4 planes; a GGUF holds split-native quantized rows. The pack's attention
    // stacks q, gate, k and v by rows into attn_qgkv, which the layer reads as four matrices.
    const bool pack_nv = g.find("blk.0.attn_qgkv.weight") != nullptr;
    auto nv_slice = [&](const Tensor& t, const std::string& scale_name, int dev, int row0, int rows_loc, int col0,
                        int cols_loc) -> QWeight {
        if (t.type != T_NVFP4) throw std::runtime_error(t.name + ": expected NVFP4 planes");
        // nvf4_load cudaMallocs on the current device: make it rank dev's, or the peer rank would read this
        // card's weights over NVLink (measured 9.3 ms a head call against 0.8 ms local).
        ck(cudaSetDevice(dev), "set device");
        QWeight w;
        w.type = T_NVFP4;
        w.nrows = rows_loc;
        w.ncols = cols_loc;
        nvf4_load(t.data, (int) t.ne[1], (int) t.ne[0], row0, col0, rows_loc, cols_loc, pack_scale_f32(g, scale_name),
                  w.nv, 0);
        allocs_.push_back({dev, (void*) w.nv.codes});
        allocs_.push_back({dev, (void*) w.nv.sc});
        return w;
    };
    if (pack_nv) {
        const Tensor& temb = g.t("token_embd.weight");
        const Tensor& tw = g.t("output.weight");
        emb_[0] = nv_slice(temb, "token_embd.scale", 0, 0, local_vocab_, 0, (int) temb.ne[0]);
        emb_[1] = nv_slice(temb, "token_embd.scale", 1, local_vocab_, local_vocab_, 0, (int) temb.ne[0]);
        head_[0] = nv_slice(tw, "output.scale", 0, 0, local_vocab_, 0, (int) tw.ne[0]);
        head_[1] = nv_slice(tw, "output.scale", 1, local_vocab_, local_vocab_, 0, (int) tw.ne[0]);
    } else {
        emb_[0] = vocab_split(g.t("token_embd.weight"), 0, 0);
        emb_[1] = vocab_split(g.t("token_embd.weight"), 1, 1);
        head_[0] = vocab_split(g.t("output.weight"), 0, 0);
        head_[1] = vocab_split(g.t("output.weight"), 1, 1);
    }
    convert_q6s(0, head_[0]);
    convert_q6s(1, head_[1]);
    convert_iq4s(0, head_[0]);
    convert_iq4s(1, head_[1]);

    kv_cap_.resize(NL_);
    // A sliding layer's ring holds the window plus the whole prefill chunk: the chunk's K/V is stored before its
    // attention runs, so a ring of only the window would overwrite the early rows' windows with later tokens of the
    // same chunk (a query reading future keys as if they were its window).
    for (int l = 0; l < NL_; ++l)
        kv_cap_[l] = sliding_[l] ? std::min(ctx_, pf_rows() + 2048 + 64) : ctx_;
    for (int d = 0; d < 2; ++d) {
        kv_k_[d].resize(NL_, nullptr);
        kv_v_[d].resize(NL_, nullptr);
        for (int l = 0; l < NL_; ++l) {
            const size_t bytes = (size_t) kv_cap_[l] * sizeof(KvQ8);
            alloc_dev(d, bytes, (void**) &kv_k_[d][l]);
            alloc_dev(d, bytes, (void**) &kv_v_[d][l]);
        }
    }

    const size_t q8_bytes = (size_t) kMaxT * (size_t) std::max({E_, FF_ / 2, QD_ / 2}) / 32 * 36;
    const size_t nheads_local = (size_t) (NH_ / 2);
    for (int d = 0; d < 2; ++d) {
        Scratch& s = sc_[d];
        alloc_dev(d, (size_t) kMaxT * E_ * 4, (void**) &s.x);
        alloc_dev(d, (size_t) kMaxT * E_ * 4, (void**) &s.act);
        alloc_dev(d, (size_t) kMaxT * E_ * 4, (void**) &s.o);
        alloc_dev(d, (size_t) kMaxT * E_ * 4, (void**) &s.xn);
        alloc_dev(d, (size_t) kMaxT * (QD_ / 2) * 4, (void**) &s.q);
        alloc_dev(d, (size_t) kMaxT * (QD_ / 2) * 4, (void**) &s.gate);
        alloc_dev(d, (size_t) kMaxT * HD_ * 4, (void**) &s.k);
        alloc_dev(d, (size_t) kMaxT * HD_ * 4, (void**) &s.v);
        alloc_dev(d, (size_t) kMaxT * (FF_ / 2) * 4, (void**) &s.mg);
        alloc_dev(d, (size_t) kMaxT * (FF_ / 2) * 4, (void**) &s.mu);
        alloc_dev(d, (size_t) kMaxT * (FF_ / 2) * 4, (void**) &s.mh);
        const size_t Mmax = (size_t) kMaxT * nheads_local;
        alloc_dev(d, Mmax * (size_t) kAttnChunk * 4, (void**) &s.scores_chunk);
        alloc_dev(d, Mmax * (size_t) kAttnChunk * 2, (void**) &s.p_half);
        alloc_dev(d, (size_t) kAttnChunk * (size_t) HD_ * 2, (void**) &s.k_half);
        alloc_dev(d, (size_t) kAttnChunk * (size_t) HD_ * 2, (void**) &s.v_half);
        alloc_dev(d, Mmax * (size_t) HD_ * 2, (void**) &s.q_half);
        alloc_dev(d, Mmax * (size_t) HD_ * 4, (void**) &s.o_chunk);
        alloc_dev(d, Mmax * (size_t) HD_ * 4, (void**) &s.attn_o);
        alloc_dev(d, Mmax * 4, (void**) &s.attn_mx);
        alloc_dev(d, Mmax * 4, (void**) &s.attn_l);
        alloc_dev(d, Mmax * 4, (void**) &s.attn_scale);
        alloc_dev(d, Mmax * 136 * (size_t) HD_ * 4, (void**) &s.part_o);
        alloc_dev(d, Mmax * 136 * 2 * 4, (void**) &s.part_ml);
        alloc_dev(d, (size_t) kMaxT * 4, (void**) &am_ids_[d]);
        alloc_dev(d, (size_t) kMaxT * 4, (void**) &am_vals_[d]);
        alloc_dev(d, (size_t) kMaxT * (size_t) kMaxCand * 4, (void**) &cand_ids_[d]);
        alloc_dev(d, (size_t) kMaxT * (size_t) kMaxCand * 4, (void**) &cand_vals_[d]);
        alloc_dev(d, (size_t) kMaxT * 4, (void**) &cand_cnt_[d]);
        alloc_dev(d, sizeof(TopkScratch), (void**) &d_tk_scr_[d]);
        alloc_dev(d, sizeof(SampleScratch), (void**) &d_smp_scr_[d]);
        alloc_dev(d, (size_t) kMaxT * 4, (void**) &cand_max_[d]);
        alloc_dev(d, (size_t) kMaxT * 4, (void**) &cand_sum_[d]);
        alloc_dev(d, sizeof(int), (void**) &d_pos0_[d]);
        alloc_dev(d, sizeof(uint32_t), (void**) &d_ep_[d]);
        alloc_dev(d, (size_t) std::max(1, NL_ * 2) * sizeof(uint32_t), (void**) &d_flags_[d]);
        alloc_dev(d, q8_bytes, &s.q8);
        if (d == 0) alloc_dev(d, (size_t) kMaxT * (size_t) (E_ / 32) * 36, &s.tap_q8);
        alloc_dev(d, (size_t) kMaxT * local_vocab_ * 4, (void**) &s.logits);
        alloc_dev(d, (size_t) kMaxT * 4, (void**) &s.ids);
        alloc_dev(d, (size_t) kMaxT * E_ * 4, (void**) &s.tmp_embed);
        ck(cudaHostAlloc((void**) &s.uids_pin, (size_t) kMaxT * sizeof(uint32_t), cudaHostAllocDefault), "uids pin alloc");
    }
    for (int d = 0; d < 2; ++d)
    {
        ck(cudaHostAlloc((void**) &tk_pin_[d], sizeof(TopkPin), cudaHostAllocDefault), "tk pin alloc");
        ck(cudaHostAlloc((void**) &am_pin_[d], sizeof(ArgmaxPin), cudaHostAllocDefault), "am pin alloc");
        ck(cudaHostAlloc((void**) &smp_pin_[d], sizeof(SampPin), cudaHostAllocDefault), "smp pin alloc");
    }

    {
        const size_t PR = (size_t) pf_rows(), Mpf = PR * nheads_local;
        const size_t wh_elems = std::max((size_t) E_ * (size_t) FF_, (size_t) E_ * (size_t) E_);
        const bool need_old_attn = std::getenv("GL_PF_NO_FLASH") != nullptr;
        const bool need_f32_ff = std::getenv("GL_PF_F32ACC") != nullptr;
        for (int d = 0; d < 2; ++d) {
            alloc_dev(d, PR * E_ * 4, (void**) &pf_x_[d]);
            alloc_dev(d, PR * E_ * 4, (void**) &pf_o_[d]);
            alloc_dev(d, PR * (size_t) (QD_ / 2) * 4, (void**) &pf_q_[d]);
            alloc_dev(d, PR * (size_t) (QD_ / 2) * 4, (void**) &pf_gate_[d]);
            alloc_dev(d, PR * (size_t) FF_ * (need_f32_ff ? 2 : 1) * 2, (void**) &pf_mg_[d]);
            if (need_f32_ff) alloc_dev(d, PR * (size_t) (FF_ / 2) * 4, (void**) &pf_mu_[d]);
            alloc_dev(d, PR * (size_t) HD_ * 4, (void**) &pf_k_[d]);
            alloc_dev(d, PR * (size_t) HD_ * 4, (void**) &pf_v_[d]);
            alloc_dev(d, PR * E_ * 2, (void**) &pf_xh_[d]);
            alloc_dev(d, PR * (size_t) (FF_ / 2) * 2, (void**) &pf_hh_[d]);
            alloc_dev(d, PR * (size_t) std::max(FF_ / 2, E_) * 2, (void**) &pf_out_h_[d]);
            alloc_dev(d, wh_elems * 2, (void**) &pf_wh_[d]);
            if (!need_f32_ff && p2p_) {
                const size_t wh2_elems = std::max((size_t) E_ * (size_t) (FF_ / 2), (size_t) E_ * (size_t) (QD_ / 2));
                // The i8 path stages up to pf_rows activation rows of FF/2 int8 in this slab plus the weight and
                // per-row activation scales that follow them; keep that inside the allocation for any chunk size.
                const size_t wh2_need = std::max(wh2_elems * 2,
                        (size_t) pf_rows() * (FF_ / 2) + ((size_t) FF_ + 2 * (size_t) pf_rows()) * 4 + 256);
                alloc_dev(d, wh2_need, (void**) &pf_wh2_[d]);
            }
            // Async dequant slabs for the INT8 prefill path: two ping-pong buffers per rank, one layer each
            // (~242 MB). Allocated when the i8 path is statically possible; GL_PF_I8=0 leaves them idle.
            if (p2p_ && !need_f32_ff && wn_slab_requested()) {
                const PfWnSlab slab = make_pf_wn_slab(E_, QD_, HD_, FF_);
                for (int b = 0; b < 2; ++b) alloc_dev(d, slab.bytes, (void**) &pf_wn_[d][b]);
                ck(cudaEventRecord(pf_wn_ev_[d][2], 0), "wn init free ev");
            }
            alloc_dev(d, Mpf * (size_t) HD_ * 4, (void**) &pf_oacc_[d]);
            // FA2 prompt attention staging (full-attention prefix rows never wrap: slot == position).
            alloc_dev(d, (size_t) ctx_ * HD_ * 2, (void**) &pf_stage_k_[d]);
            alloc_dev(d, (size_t) ctx_ * HD_ * 2, (void**) &pf_stage_v_[d]);
            alloc_dev(d, (size_t) pf_rows() * (QD_ / 2) * 2, (void**) &pf_qhalf_[d]);
            if (need_old_attn) {
                alloc_dev(d, Mpf * (size_t) HD_ * 2, (void**) &pf_qh_[d]);
                alloc_dev(d, (size_t) kPfAttnChunk * (size_t) HD_ * 2, (void**) &pf_kh_[d]);
                alloc_dev(d, (size_t) kPfAttnChunk * (size_t) HD_ * 2, (void**) &pf_vh_[d]);
                alloc_dev(d, Mpf * (size_t) kPfAttnChunk * 4, (void**) &pf_scores_[d]);
                alloc_dev(d, Mpf * (size_t) kPfAttnChunk * 2, (void**) &pf_p_[d]);
                alloc_dev(d, Mpf * (size_t) HD_ * 4, (void**) &pf_ochunk_[d]);
                alloc_dev(d, Mpf * 4, (void**) &pf_mx_[d]);
                alloc_dev(d, Mpf * 4, (void**) &pf_l_[d]);
                alloc_dev(d, Mpf * 4, (void**) &pf_scale_[d]);
            }
            alloc_dev(d, PR * 4, (void**) &pf_ids_[d]);
            if (d == 0) {
                alloc_dev(d, PR * E_ * 4, (void**) &pf_dacc_);
                alloc_dev(d, PR * E_ * 4, (void**) &pf_fctmp_);
            }
        }
    }

    for (int rank = 0; rank < 2; ++rank) {
        layers_[rank].resize(NL_);
        for (int l = 0; l < NL_; ++l) {
            const std::string b = "blk." + std::to_string(l) + ".";
            LayerDev& L = layers_[rank][l];
            if (pack_nv) {
                const Tensor& st = g.t(b + "attn_qgkv.weight");
                const int Rt = (int) st.ne[1], K = (int) st.ne[0];
                if (Rt != 2 * QD_ + 2 * KD_ || K != E_) throw std::runtime_error(b + "attn_qgkv: unexpected shape");
                const std::string qk = b + "attn_qgkv.scale";
                L.q = nv_slice(st, qk, rank, rank * (QD_ / 2), QD_ / 2, 0, K);
                L.gate = nv_slice(st, qk, rank, QD_ + rank * (QD_ / 2), QD_ / 2, 0, K);
                L.k = nv_slice(st, qk, rank, 2 * QD_ + rank * (KD_ / 2), KD_ / 2, 0, K);
                L.v = nv_slice(st, qk, rank, 2 * QD_ + KD_ + rank * (KD_ / 2), KD_ / 2, 0, K);
                L.o = nv_slice(g.t(b + "attn_output.weight"), b + "attn_output.scale", rank, 0, E_, rank * (QD_ / 2),
                               QD_ / 2);
                L.ffn_gate = nv_slice(g.t(b + "ffn_gate.weight"), b + "ffn_gate.scale", rank, rank * (FF_ / 2), FF_ / 2,
                                      0, E_);
                L.ffn_up = nv_slice(g.t(b + "ffn_up.weight"), b + "ffn_up.scale", rank, rank * (FF_ / 2), FF_ / 2, 0,
                                    E_);
                L.ffn_down = nv_slice(g.t(b + "ffn_down.weight"), b + "ffn_down.scale", rank, 0, E_,
                                      rank * (FF_ / 2), FF_ / 2);
            } else {
                L.q = row_split(g.t(b + "attn_q.weight"), rank, rank, QD_, E_);
                L.gate = row_split(g.t(b + "attn_gate.weight"), rank, rank, QD_, E_);
                L.k = row_split(g.t(b + "attn_k.weight"), rank, rank, KD_, E_);
                L.v = row_split(g.t(b + "attn_v.weight"), rank, rank, KD_, E_);
                L.o = col_split(g.t(b + "attn_output.weight"), rank, rank, QD_ / 2, E_);
                L.ffn_gate = row_split(g.t(b + "ffn_gate.weight"), rank, rank, FF_, E_);
                L.ffn_up = row_split(g.t(b + "ffn_up.weight"), rank, rank, FF_, E_);
                L.ffn_down = col_split(g.t(b + "ffn_down.weight"), rank, rank, FF_ / 2, E_);
            }
            auto norm = [&](const char* suffix, const float** dst, float fill = 1.0f, bool centered = false) {
                const Tensor* t = g.find(b + suffix);
                if (t) {
                    // A pack stores its layer norms centered (1 + w); the GGUFs this engine predates hold the
                    // effective weights already. The kernels read plain factors either way.
                    upload_vec(*t, rank, (float**) dst, centered && main_->is_pack());
                    return;
                }
                // A pack holds no query/key norms: the key's is weightless (ones), the query's carries the model's
                // learned constant, which the engine's rmsnorm-then-scale would otherwise miss.
                std::vector<float> v((size_t) E_, fill);
                upload(rank, v.data(), v.size() * sizeof(float), (void**) dst);
            };
            norm("attn_q_norm.weight", &L.q_norm, q_scale_);
            norm("attn_k_norm.weight", &L.k_norm);
            norm("attn_norm.weight", &L.attn_norm, 1.0f, true);
            norm("post_attention_norm.weight", &L.post_attn, 1.0f, true);
            norm("ffn_norm.weight", &L.ffn_norm, 1.0f, true);
            norm("post_ffw_norm.weight", &L.post_ffw, 1.0f, true);
            L.sliding = sliding_[l] != 0;
        }
    }
    for (int rank = 0; rank < 2; ++rank) {
        for (int l = 0; l < NL_; ++l) {
            LayerDev& L = layers_[rank][l];
            convert_q4ks(rank, L.q); convert_q4ks(rank, L.gate); convert_q4ks(rank, L.k);
            convert_q4ks(rank, L.v); convert_q4ks(rank, L.o);
            convert_q4ks(rank, L.ffn_gate); convert_q4ks(rank, L.ffn_up); convert_q4ks(rank, L.ffn_down);
            convert_iq4s(rank, L.q); convert_iq4s(rank, L.gate); convert_iq4s(rank, L.k);
            convert_iq4s(rank, L.v); convert_iq4s(rank, L.o);
            convert_iq4s(rank, L.ffn_gate); convert_iq4s(rank, L.ffn_up); convert_iq4s(rank, L.ffn_down);
            convert_q6s(rank, L.v);
            convert_q6s(rank, L.ffn_down);
            convert_q8s(rank, L.q); convert_q8s(rank, L.gate); convert_q8s(rank, L.k);
            convert_q8s(rank, L.v); convert_q8s(rank, L.o);
            convert_q8s(rank, L.ffn_gate); convert_q8s(rank, L.ffn_up); convert_q8s(rank, L.ffn_down);
        }
    }
}

void Engine::embed_text(const uint32_t* ids, const float* const* img_rows, int rows, bool raw) {
    if (!img_rows && p2p_ && st_[0] && st_[1] && emb_[0].nv.codes && emb_[1].nv.codes && rows <= kMaxT) {
        // Fast async dual-rank NVFP4 embedding path: upload token ids once per rank, decode directly into sc_[rank].x,
        // allreduce2_streams on st_[0]/st_[1], and rmsnorm_rows on both ranks concurrently. Bit-exact with the
        // legacy scatter path (verified against nvf4_rows + scatter).
        for (int rank = 0; rank < 2; ++rank) {
            ck(cudaSetDevice(rank), "set device");
            cudaStream_t st = st_[rank];
            std::memcpy(sc_[rank].uids_pin, ids, (size_t) rows * sizeof(uint32_t));
            ck(cudaMemcpyAsync(sc_[rank].ids, sc_[rank].uids_pin, (size_t) rows * sizeof(uint32_t),
                               cudaMemcpyHostToDevice, st), "uids h2d");
            nvf4_embed_rows(emb_[rank].nv, E_, rank * local_vocab_, local_vocab_,
                            (const uint32_t*) sc_[rank].ids, rows, sc_[rank].x, st);
        }
        allreduce2_streams(sc_[0].x, sc_[1].x, (size_t) rows * E_, st_[0], st_[1]);
        if (!raw) {
            for (int rank = 0; rank < 2; ++rank) {
                ck(cudaSetDevice(rank), "set device");
                rmsnorm_rows(sc_[rank].x, rows, E_, nullptr, rms_eps_, false, st_[rank]);
            }
        }
        for (int rank = 0; rank < 2; ++rank) {
            ck(cudaSetDevice(rank), "set device");
            ck(cudaEventRecord(peer_ev_[rank], st_[rank]), "ev embed");
            ck(cudaStreamWaitEvent(0, peer_ev_[rank], 0), "wait0 embed");
        }
        return;
    }
    for (int rank = 0; rank < 2; ++rank) {
        ck(cudaSetDevice(rank), "set device");
        ck(cudaMemset(sc_[rank].x, 0, (size_t) rows * E_ * 4), "memset embed");
    }
    for (int rank = 0; rank < 2; ++rank) {
        ck(cudaSetDevice(rank), "set device");
        std::vector<int> lids, lpos;
        const int lo = rank * local_vocab_, hi = lo + local_vocab_;
        for (int i = 0; i < rows; ++i) {
            const int id = (int) ids[i];
            if (id >= lo && id < hi) { lids.push_back(id - lo); lpos.push_back(i); }
        }
        if (!lids.empty()) {
            ck(cudaMemcpy(sc_[rank].ids, lids.data(), lids.size() * 4, cudaMemcpyHostToDevice), "ids h2d");
            if (emb_[rank].nv.codes) {
                nvf4_rows(emb_[rank].nv, E_, (const int*) sc_[rank].ids, (int) lids.size(), sc_[rank].tmp_embed, 0);
            } else {
                dequant_rows(emb_[rank].data, emb_[rank].type, emb_[rank].row_stride, E_, sc_[rank].ids,
                             (int) lids.size(), sc_[rank].tmp_embed, 0);
            }
            for (size_t j = 0; j < lids.size(); ++j)
                ck(cudaMemcpy(sc_[rank].x + (size_t) lpos[j] * E_, sc_[rank].tmp_embed + (size_t) j * E_,
                              (size_t) E_ * 4, cudaMemcpyDeviceToDevice), "embed scatter");
        }
    }
    allreduce2(sc_[0].x, sc_[1].x, (size_t) rows * E_);
    if (!raw) {
        for (int rank = 0; rank < 2; ++rank) {
            ck(cudaSetDevice(rank), "set device");
            rmsnorm_rows(sc_[rank].x, rows, E_, nullptr, rms_eps_, false, 0);
        }
        if (img_rows) {
            for (int rank = 0; rank < 2; ++rank) {
                ck(cudaSetDevice(rank), "set device");
                for (int i = 0; i < rows; ++i)
                    if (img_rows[i])
                        ck(cudaMemcpy(sc_[rank].x + (size_t) i * E_, img_rows[i], (size_t) E_ * 4,
                                      cudaMemcpyHostToDevice), "image embed h2d");
            }
        }
    }
}

void Engine::compute_head_topk(const float* xn0, const float* xn1, int rows, int topk,
                               std::vector<int>& out_ids, std::vector<float>& out_lps) {
    const bool async_dual = st_[0] && st_[1] && rows <= kMaxT && topk <= 256;
    if (async_dual) {
        for (int rank = 0; rank < 2; ++rank) {
            ck(cudaSetDevice(rank), "set device");
            cudaStream_t st = st_[rank];
            if (!p2p_) {
                ck(cudaStreamSynchronize(0), "sync tk src");
            }
            quantize_q8_1(rank == 0 ? xn0 : xn1, sc_[rank].q8, E_, rows, st);
            head_logits_mm(rank, rows, st);
            logits_topk_logprobs(sc_[rank].logits, rows, local_vocab_, topk,
                                 d_tk_ids_[rank], d_tk_vals_[rank], d_tk_logz_[rank], st, d_tk_scr_[rank]);
            ck(cudaMemcpyAsync(tk_pin_[rank]->ids, d_tk_ids_[rank], (size_t) rows * topk * 4,
                               cudaMemcpyDeviceToHost, st), "tk id");
            ck(cudaMemcpyAsync(tk_pin_[rank]->vals, d_tk_vals_[rank], (size_t) rows * topk * 4,
                               cudaMemcpyDeviceToHost, st), "tk v");
            ck(cudaMemcpyAsync(tk_pin_[rank]->logz, d_tk_logz_[rank], (size_t) rows * 4,
                               cudaMemcpyDeviceToHost, st), "tk lz");
        }
        for (int rank = 0; rank < 2; ++rank) {
            ck(cudaSetDevice(rank), "set device");
            ck(cudaStreamSynchronize(st_[rank]), "sync tk");
        }
    } else {
        for (int rank = 0; rank < 2; ++rank) {
            ck(cudaSetDevice(rank), "set device");
            quantize_q8_1(rank == 0 ? xn0 : xn1, sc_[rank].q8, E_, rows, 0);
            head_logits_mm(rank, rows, 0);
            logits_topk_logprobs(sc_[rank].logits, rows, local_vocab_, topk,
                                 d_tk_ids_[rank], d_tk_vals_[rank], d_tk_logz_[rank], 0, d_tk_scr_[rank]);
        }
        ck(cudaSetDevice(0), "set device");
        ck(cudaMemcpy(tk_pin_[0]->ids, d_tk_ids_[0], (size_t) rows * topk * 4, cudaMemcpyDeviceToHost), "tk id0");
        ck(cudaMemcpy(tk_pin_[0]->vals, d_tk_vals_[0], (size_t) rows * topk * 4, cudaMemcpyDeviceToHost), "tk v0");
        ck(cudaMemcpy(tk_pin_[0]->logz, d_tk_logz_[0], (size_t) rows * 4, cudaMemcpyDeviceToHost), "tk lz0");
        ck(cudaSetDevice(1), "set device");
        ck(cudaMemcpy(tk_pin_[1]->ids, d_tk_ids_[1], (size_t) rows * topk * 4, cudaMemcpyDeviceToHost), "tk id1");
        ck(cudaMemcpy(tk_pin_[1]->vals, d_tk_vals_[1], (size_t) rows * topk * 4, cudaMemcpyDeviceToHost), "tk v1");
        ck(cudaMemcpy(tk_pin_[1]->logz, d_tk_logz_[1], (size_t) rows * 4, cudaMemcpyDeviceToHost), "tk lz1");
    }
    const int* id0 = tk_pin_[0]->ids;
    const int* id1 = tk_pin_[1]->ids;
    const float* v0 = tk_pin_[0]->vals;
    const float* v1 = tk_pin_[1]->vals;
    const float* lz0 = tk_pin_[0]->logz;
    const float* lz1 = tk_pin_[1]->logz;
    out_ids.resize((size_t) rows * topk);
    out_lps.resize((size_t) rows * topk);
    for (int r = 0; r < rows; ++r) {
        const float mx = std::max(lz0[(size_t) r], lz1[(size_t) r]);
        const float mn = std::min(lz0[(size_t) r], lz1[(size_t) r]);
        const float logz = mx + std::log1pf(std::exp(mn - mx));
        std::vector<std::pair<float, int>> merged;
        merged.reserve((size_t) topk * 2);
        for (int k = 0; k < topk; ++k) {
            merged.push_back({v0[(size_t) r * topk + k], id0[(size_t) r * topk + k]});
            merged.push_back({v1[(size_t) r * topk + k], id1[(size_t) r * topk + k] + local_vocab_});
        }
        std::partial_sort(merged.begin(), merged.begin() + topk, merged.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        for (int k = 0; k < topk; ++k) {
            out_ids[(size_t) r * topk + k] = merged[(size_t) k].second;
            out_lps[(size_t) r * topk + k] = merged[(size_t) k].first - logz;
        }
    }
}

void Engine::head_logits_mm(int rank, int rows, cudaStream_t s) {
    mmvq_dense(head_[rank], sc_[rank].q8, E_ / 32, rows, sc_[rank].logits, local_vocab_, s);
    if (vocab_real_ < vocab_) {
        // The pack pads the vocabulary to whole 128-row tiles; mask this card's padded tail out of the sample.
        const int cap = std::max(0, std::min(local_vocab_, vocab_real_ - rank * local_vocab_));
        if (cap < local_vocab_) logits_mask_tail(sc_[rank].logits, rows, local_vocab_, cap, s);
    }
}

void Engine::compute_head(const float* xn0, const float* xn1, int rows, std::vector<float>& logits_out) {
    for (int rank = 0; rank < 2; ++rank) {
        ck(cudaSetDevice(rank), "set device");
        quantize_q8_1(rank == 0 ? xn0 : xn1, sc_[rank].q8, E_, rows, 0);
        head_logits_mm(rank, rows, 0);
    }
    std::vector<float> h0((size_t) rows * local_vocab_), h1((size_t) rows * local_vocab_);
    ck(cudaSetDevice(0), "set device");
    ck(cudaMemcpy(h0.data(), sc_[0].logits, h0.size() * 4, cudaMemcpyDeviceToHost), "logits d2h0");
    ck(cudaSetDevice(1), "set device");
    ck(cudaMemcpy(h1.data(), sc_[1].logits, h1.size() * 4, cudaMemcpyDeviceToHost), "logits d2h1");
    logits_out.resize((size_t) rows * vocab_);
    for (int r = 0; r < rows; ++r) {
        float* dst = logits_out.data() + (size_t) r * vocab_;
        std::memcpy(dst, h0.data() + (size_t) r * local_vocab_, (size_t) local_vocab_ * 4);
        std::memcpy(dst + local_vocab_, h1.data() + (size_t) r * local_vocab_, (size_t) local_vocab_ * 4);
    }
}

void Engine::compute_head_argmax(const float* xn0, const float* xn1, int rows, std::vector<uint32_t>& picks_out) {
    const bool async_dual = st_[0] && st_[1] && rows <= kMaxT;
    if (async_dual) {
        for (int rank = 0; rank < 2; ++rank) {
            ck(cudaSetDevice(rank), "set device");
            cudaStream_t st = st_[rank];
            if (peer_ev_[rank]) {
                ck(cudaEventRecord(peer_ev_[rank], 0), "ev am src");
                ck(cudaStreamWaitEvent(st, peer_ev_[rank], 0), "wait am src");
            } else {
                ck(cudaStreamSynchronize(0), "sync am src");
            }
            quantize_q8_1(rank == 0 ? xn0 : xn1, sc_[rank].q8, E_, rows, st);
            head_logits_mm(rank, rows, st);
            logits_argmax(sc_[rank].logits, rows, local_vocab_, rank * local_vocab_, am_ids_[rank], am_vals_[rank], st);
            ck(cudaMemcpyAsync(am_pin_[rank]->ids, am_ids_[rank], (size_t) rows * 4, cudaMemcpyDeviceToHost, st), "am id");
            ck(cudaMemcpyAsync(am_pin_[rank]->vals, am_vals_[rank], (size_t) rows * 4, cudaMemcpyDeviceToHost, st), "am val");
        }
        for (int rank = 0; rank < 2; ++rank) {
            ck(cudaSetDevice(rank), "set device");
            ck(cudaStreamSynchronize(st_[rank]), "sync am");
        }
    } else {
        for (int rank = 0; rank < 2; ++rank) {
            ck(cudaSetDevice(rank), "set device");
            quantize_q8_1(rank == 0 ? xn0 : xn1, sc_[rank].q8, E_, rows, 0);
            head_logits_mm(rank, rows, 0);
            logits_argmax(sc_[rank].logits, rows, local_vocab_, rank * local_vocab_, am_ids_[rank], am_vals_[rank], 0);
        }
        for (int rank = 0; rank < 2; ++rank) {
            ck(cudaSetDevice(rank), "set device");
            ck(cudaMemcpyAsync(am_pin_[rank]->ids, am_ids_[rank], (size_t) rows * 4, cudaMemcpyDeviceToHost, 0), "am id");
            ck(cudaMemcpyAsync(am_pin_[rank]->vals, am_vals_[rank], (size_t) rows * 4, cudaMemcpyDeviceToHost, 0), "am val");
        }
        for (int rank = 0; rank < 2; ++rank) {
            ck(cudaSetDevice(rank), "set device");
            ck(cudaStreamSynchronize(0), "sync am0");
        }
    }
    const int* id0 = am_pin_[0]->ids;
    const int* id1 = am_pin_[1]->ids;
    const float* v0 = am_pin_[0]->vals;
    const float* v1 = am_pin_[1]->vals;
    picks_out.resize((size_t) rows);
    for (int r = 0; r < rows; ++r)
        picks_out[(size_t) r] = (uint32_t) (v0[r] >= v1[r] ? id0[r] : id1[r]);
}

bool Engine::collect_cands(int rows, const Sampling& sp, std::vector<CandDist>& out) {
    // One stream-ordered async copy into pinned staging per rank (the head kernels ran on each device's default
    // stream, or the graph streams were host-synced before this call); the merge reads the pinned copies directly.
    for (int d = 0; d < 2; ++d) {
        ck(cudaSetDevice(d), "set device");
        cudaStream_t st = (st_[0] && st_[1]) ? st_[d] : 0;
        ck(cudaMemcpyAsync(smp_pin_[d]->cnt, cand_cnt_[d], (size_t) rows * 4, cudaMemcpyDeviceToHost, st), "smp cnt");
        ck(cudaMemcpyAsync(smp_pin_[d]->mx, cand_max_[d], (size_t) rows * 4, cudaMemcpyDeviceToHost, st), "smp mx");
        ck(cudaMemcpyAsync(smp_pin_[d]->sm, cand_sum_[d], (size_t) rows * 4, cudaMemcpyDeviceToHost, st), "smp sm");
        ck(cudaMemcpyAsync(smp_pin_[d]->ids, cand_ids_[d], (size_t) rows * kMaxCand * 4, cudaMemcpyDeviceToHost, st), "smp ids");
        ck(cudaMemcpyAsync(smp_pin_[d]->vals, cand_vals_[d], (size_t) rows * kMaxCand * 4, cudaMemcpyDeviceToHost, st), "smp vals");
    }
    for (int d = 0; d < 2; ++d) {
        ck(cudaSetDevice(d), "set device");
        ck(cudaStreamSynchronize((st_[0] && st_[1]) ? st_[d] : 0), "smp wait");
    }
    const SampPin& p0 = *smp_pin_[0];
    const SampPin& p1 = *smp_pin_[1];
    for (int r = 0; r < rows; ++r)
        if (p0.cnt[r] > kMaxCand || p1.cnt[r] > kMaxCand) return false;

    out.resize((size_t) rows);
    for (int r = 0; r < rows; ++r) {
        const int n0 = p0.cnt[r], n1 = p1.cnt[r];
        std::vector<std::pair<float, uint32_t>> merged;
        merged.reserve((size_t) (n0 + n1));
        for (int i = 0; i < n0; ++i)
            merged.push_back({p0.vals[(size_t) r * kMaxCand + i], (uint32_t) p0.ids[(size_t) r * kMaxCand + i]});
        for (int i = 0; i < n1; ++i)
            merged.push_back({p1.vals[(size_t) r * kMaxCand + i], (uint32_t) p1.ids[(size_t) r * kMaxCand + i]});
        if (merged.empty()) return false;
        std::sort(merged.begin(), merged.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        const float gmax = std::max(p0.mx[r], p1.mx[r]);
        const double gsum = (double) p0.sm[r] * std::exp((double) p0.mx[r] - gmax)
                          + (double) p1.sm[r] * std::exp((double) p1.mx[r] - gmax);
        const int k = sp.top_k > 0 ? std::min(sp.top_k, (int) merged.size()) : (int) merged.size();
        std::vector<std::pair<uint32_t, double>> kept;
        kept.reserve((size_t) k);
        double cum = 0.0;
        for (int i = 0; i < k; ++i) {
            const double rel = std::exp((double) merged[(size_t) i].first - gmax);
            if (sp.min_p > 0.f && rel < (double) sp.min_p) continue;
            const double p_full = rel / gsum;
            kept.push_back({merged[(size_t) i].second, p_full});
            cum += p_full;
            if (sp.top_p < 1.f && cum >= (double) sp.top_p) break;
        }
        if (kept.empty()) kept.push_back({merged[0].second, 1.0});
        double ksum = 0.0;
        for (const auto& kv : kept) ksum += kv.second;
        out[(size_t) r].probs.clear();
        out[(size_t) r].probs.reserve(kept.size());
        for (const auto& kv : kept) out[(size_t) r].probs.push_back({kv.first, (float) (kv.second / ksum)});
        out[(size_t) r].overflow = false;
    }
    return true;
}

void Engine::dump_dev(const std::string& name, const float* dev, size_t n) {
    if (debug_dir_.empty()) return;
    std::vector<float> h(n);
    ck(cudaSetDevice(0), "set device");
    ck(cudaMemcpy(h.data(), dev, n * 4, cudaMemcpyDeviceToHost), "dump d2h");
    const std::string path = debug_dir_ + "/" + name;
    FILE* f = std::fopen(path.c_str(), "wb");
    if (f) { std::fwrite(h.data(), 4, n, f); std::fclose(f); }
}

void Engine::dump_hidden_step(int rows, int pos0, int head_mode) {
    static const char* path = std::getenv("GL_DUMP_HIDDEN");
    if (!path || !*path) return;
    ck(cudaSetDevice(0), "set device");
    ck(cudaDeviceSynchronize(), "sync0 hidden dump");
    ck(cudaSetDevice(1), "set device");
    ck(cudaDeviceSynchronize(), "sync1 hidden dump");
    const size_t n = (size_t) rows * (size_t) E_;
    std::vector<float> h0(n), h1(n);
    ck(cudaSetDevice(0), "set device");
    ck(cudaMemcpy(h0.data(), sc_[0].xn, n * 4, cudaMemcpyDeviceToHost), "dump xn0");
    ck(cudaSetDevice(1), "set device");
    ck(cudaMemcpy(h1.data(), sc_[1].xn, n * 4, cudaMemcpyDeviceToHost), "dump xn1");
    static FILE* f = nullptr;
    if (!f) {
        f = std::fopen(path, "wb");
        if (!f) return;
    }
    const int32_t hdr[4] = {pos0, rows, head_mode, (int32_t) E_};
    std::fwrite(hdr, sizeof(int32_t), 4, f);
    std::fwrite(h0.data(), sizeof(float), n, f);
    std::fwrite(h1.data(), sizeof(float), n, f);
    std::fflush(f);
}

void Engine::forward_layers(int rows, int pos0, const int* pos0p0, const int* pos0p1, bool compute_head_flag,
                            bool want_taps, int head_mode, float inv_t, const AttnPlan& full_plan,
                            const AttnPlan& slide_plan, cudaStream_t s0, cudaStream_t s1, bool peer_flags) {
    auto st_of = [&](int rank) { return rank == 0 ? s0 : s1; };
    auto p0_of = [&](int rank) { return rank == 0 ? pos0p0 : pos0p1; };
    if (want_taps && has_draft_) {
        ck(cudaSetDevice(0), "set device");
        ck(cudaMemsetAsync(d_dacc_, 0, (size_t) rows * E_ * 4, s0), "memset dacc");
    }
    bool q8_prepared = false;
    for (int l = 0; l < NL_; ++l) {
        const bool sliding = sliding_[l] != 0;
        for (int rank = 0; rank < 2; ++rank) {
            ck(cudaSetDevice(rank), "set device");
            cudaStream_t st = st_of(rank);
            const int* pos0p = p0_of(rank);
            Scratch& s = sc_[rank];
            const LayerDev& L = layers_[rank][l];
            if (!q8_prepared) rmsnorm_quant_q8_1(s.x, rows, E_, L.attn_norm, rms_eps_, s.q8, st);
            if (rows <= 8 && L.q.iq4s.q && L.gate.iq4s.q && L.k.iq4s.q) {
                if (L.v.iq4s.q) {
                    const IQ4S ws[4] = {L.q.iq4s, L.gate.iq4s, L.k.iq4s, L.v.iq4s};
                    const int rs[4] = {QD_ / 2, QD_ / 2, HD_, HD_};
                    float* const os[4] = {s.q, s.gate, s.k, s.v};
                    iq4s_gemv_segs(ws, rs, os, rs, 4, E_, s.q8, rows, st);
                } else {
                    const IQ4S ws[3] = {L.q.iq4s, L.gate.iq4s, L.k.iq4s};
                    const int rs[3] = {QD_ / 2, QD_ / 2, HD_};
                    float* const os[3] = {s.q, s.gate, s.k};
                    iq4s_gemv_segs(ws, rs, os, rs, 3, E_, s.q8, rows, st);
                    mmvq_dense(L.v, s.q8, E_ / 32, rows, s.v, HD_, st);
                }
            } else if (rows <= 8 && L.q.iq4s.q && L.gate.iq4s.q && L.q.iq4s.orig_type == L.gate.iq4s.orig_type) {
                const IQ4S ws[2] = {L.q.iq4s, L.gate.iq4s};
                const int rs[2] = {QD_ / 2, QD_ / 2};
                float* const os[2] = {s.q, s.gate};
                iq4s_gemv_segs(ws, rs, os, rs, 2, E_, s.q8, rows, st);
                mmvq_dense(L.k, s.q8, E_ / 32, rows, s.k, HD_, st);
                mmvq_dense(L.v, s.q8, E_ / 32, rows, s.v, HD_, st);
            } else if (rows <= 8 && L.q.ks.q && L.gate.ks.q && L.k.ks.q) {
                if (L.v.ks.q) {
                    const Q4KS ws[4] = {L.q.ks, L.gate.ks, L.k.ks, L.v.ks};
                    const int rs[4] = {QD_ / 2, QD_ / 2, HD_, HD_};
                    float* const os[4] = {s.q, s.gate, s.k, s.v};
                    q4ks_gemv_segs(ws, rs, os, rs, 4, E_, s.q8, rows, st);
                } else {
                    const Q4KS ws[3] = {L.q.ks, L.gate.ks, L.k.ks};
                    const int rs[3] = {QD_ / 2, QD_ / 2, HD_};
                    float* const os[3] = {s.q, s.gate, s.k};
                    q4ks_gemv_segs(ws, rs, os, rs, 3, E_, s.q8, rows, st);
                    mmvq_dense(L.v, s.q8, E_ / 32, rows, s.v, HD_, st);
                }
            } else if (L.q.nv.codes && L.gate.nv.codes && L.k.nv.codes && L.v.nv.codes) {
                Nvf4Segs segs;
                segs.codes[0] = L.q.nv.codes;    segs.sc[0] = L.q.nv.sc;    segs.S[0] = L.q.nv.S;    segs.out[0] = s.q;    segs.out_stride[0] = QD_ / 2; segs.cum[0] = QD_ / 2;
                segs.codes[1] = L.gate.nv.codes; segs.sc[1] = L.gate.nv.sc; segs.S[1] = L.gate.nv.S; segs.out[1] = s.gate; segs.out_stride[1] = QD_ / 2; segs.cum[1] = segs.cum[0] + QD_ / 2;
                segs.codes[2] = L.k.nv.codes;    segs.sc[2] = L.k.nv.sc;    segs.S[2] = L.k.nv.S;    segs.out[2] = s.k;    segs.out_stride[2] = HD_;     segs.cum[2] = segs.cum[1] + HD_;
                segs.codes[3] = L.v.nv.codes;    segs.sc[3] = L.v.nv.sc;    segs.S[3] = L.v.nv.S;    segs.out[3] = s.v;    segs.out_stride[3] = HD_;     segs.cum[3] = segs.cum[2] + HD_;
                segs.nsegs = 4;
                nvf4_gemv_segs(segs, E_, s.q8, rows, st);
            } else {
                mmvq_dense(L.q, s.q8, E_ / 32, rows, s.q, QD_ / 2, st);
                mmvq_dense(L.gate, s.q8, E_ / 32, rows, s.gate, QD_ / 2, st);
                mmvq_dense(L.k, s.q8, E_ / 32, rows, s.k, HD_, st);
                mmvq_dense(L.v, s.q8, E_ / 32, rows, s.v, HD_, st);
            }
            if (!pos0p && rank == 0 && l == 0 && pos0 == 0) {
                dump_dev("q_raw.bin", s.q, (size_t) rows * (QD_/2));
                dump_dev("gate.bin", s.gate, (size_t) rows * (QD_/2));
                dump_dev("k_raw.bin", s.k, (size_t) rows * HD_);
                dump_dev("v.bin", s.v, (size_t) rows * HD_);
            }
            const int cap = kv_cap_[l];
            if (debug_dir_.empty()) {
                qk_norm_rope_store_kv(s.q, s.k, s.v, kv_k_[rank][l], kv_v_[rank][l], cap, rows, NH_ / 2, HD_,
                                      L.q_norm, L.k_norm, inv_freq_[rank], pos0, sliding,
                                      1.0f / std::sqrt((float) HD_), rms_eps_, st, pos0p);
            } else {
                qk_norm_rope(s.q, s.k, rows, NH_ / 2, 1, HD_, L.q_norm, L.k_norm, inv_freq_[rank], pos0,
                             sliding, 1.0f / std::sqrt((float) HD_), rms_eps_, st, pos0p);
                if (!pos0p && rank == 0 && l == 0 && pos0 == 0) {
                    dump_dev("q_prep.bin", s.q, (size_t) rows * (QD_/2));
                    dump_dev("k_prep.bin", s.k, (size_t) rows * HD_);
                }
                store_kv_q8_pair(kv_k_[rank][l], kv_v_[rank][l], s.k, s.v, rows, pos0, cap, st, pos0p);
            }
            const int nhead = NH_ / 2;
            const AttnPlan& plan = sliding ? slide_plan : full_plan;
            const int window = sliding ? 2048 : 0;
            if (debug_dir_.empty()) {
                if (plan.split) {
                    if (plan.tc) {
                        attn_q8_tc_split(s.q, kv_k_[rank][l], kv_v_[rank][l], cap, rows, nhead, pos0,
                                         window, plan.nparts, s.part_o, s.part_ml, st, pos0p);
                    } else {
                        attn_q8_gqa_split(s.q, kv_k_[rank][l], kv_v_[rank][l], cap, rows, nhead, pos0,
                                          window, plan.nparts, s.part_o, s.part_ml, st, pos0p, plan.pair_ok);
                    }
                    attn_q8_fast_merge_gate_q8(s.part_o, s.part_ml, s.gate, rows, nhead, plan.nparts, s.q8, st);
                } else {
                    attn_q8_fast(s.q, kv_k_[rank][l], kv_v_[rank][l], cap, rows, nhead, pos0, window, s.attn_o, st,
                                 pos0p);
                    attn_gate_quant_q8(s.attn_o, s.gate, rows, nhead, HD_, s.q8, st);
                }
            } else {
                if (plan.split) {
                    if (plan.tc) {
                        attn_q8_tc_split(s.q, kv_k_[rank][l], kv_v_[rank][l], cap, rows, nhead, pos0,
                                         window, plan.nparts, s.part_o, s.part_ml, st, pos0p);
                    } else {
                        attn_q8_gqa_split(s.q, kv_k_[rank][l], kv_v_[rank][l], cap, rows, nhead, pos0,
                                          window, plan.nparts, s.part_o, s.part_ml, st, pos0p, plan.pair_ok);
                    }
                    attn_q8_fast_merge(s.part_o, s.part_ml, rows, nhead, plan.nparts, s.attn_o, st);
                } else {
                    attn_q8_fast(s.q, kv_k_[rank][l], kv_v_[rank][l], cap, rows, nhead, pos0, window, s.attn_o, st,
                                 pos0p);
                }
                if (!pos0p && rank == 0 && l == 0 && pos0 == 0) dump_dev("attn_o.bin", s.attn_o, (size_t) rows * (NH_ / 2) * HD_);
                attn_gate_rows(s.attn_o, s.gate, rows, NH_ / 2, HD_, st);
                if (!pos0p && rank == 0 && l == 0 && pos0 == 0) dump_dev("attn_gated.bin", s.attn_o, (size_t) rows * (QD_/2));
                quantize_q8_1(s.attn_o, s.q8, QD_ / 2, rows, st);
            }
            mmvq_dense(L.o, s.q8, (QD_ / 2) / 32, rows, s.o, E_, st);
            if (!pos0p && rank == 0 && l == 0 && pos0 == 0) dump_dev("o_partial.bin", s.o, (size_t) rows * E_);
        }
        if (p2p_ && peer_ev_[0] && peer_ev_[1]) {
            // Both ranks write partials to s.o; each rank reads both partials directly into norm_add_reduce_quant_q8_1
            // and stores the next layer's activations, writing FFN down partials into s.act (separate buffer) so
            // neither rank overwrites s.o while its peer is still reading it.
            const int ex = l * 2;
            if (peer_flags) {
                ck(cudaSetDevice(0), "set device");
                peer_publish_flag(d_flags_[1] + ex, d_ep_[0], s0);
                ck(cudaSetDevice(1), "set device");
                peer_publish_flag(d_flags_[0] + ex, d_ep_[1], s1);
                ck(cudaSetDevice(0), "set device");
                norm_add_reduce_quant_q8_1(sc_[0].x, sc_[0].o, sc_[1].o, rows, E_, layers_[0][l].post_attn, post_eps_,
                                           layers_[0][l].ffn_norm, rms_eps_, sc_[0].q8, s0, d_flags_[0], d_ep_[0], ex);
                ck(cudaSetDevice(1), "set device");
                norm_add_reduce_quant_q8_1(sc_[1].x, sc_[0].o, sc_[1].o, rows, E_, layers_[1][l].post_attn, post_eps_,
                                           layers_[1][l].ffn_norm, rms_eps_, sc_[1].q8, s1, d_flags_[1], d_ep_[1], ex);
            } else {
                ck(cudaSetDevice(1), "set device");
                ck(cudaEventRecord(peer_ev_[1], s1), "attn tail ev1");
                ck(cudaSetDevice(0), "set device");
                ck(cudaEventRecord(peer_ev_[0], s0), "attn tail ev0");
                ck(cudaStreamWaitEvent(s0, peer_ev_[1], 0), "attn tail wait1");
                norm_add_reduce_quant_q8_1(sc_[0].x, sc_[0].o, sc_[1].o, rows, E_, layers_[0][l].post_attn, post_eps_,
                                           layers_[0][l].ffn_norm, rms_eps_, sc_[0].q8, s0);
                ck(cudaSetDevice(1), "set device");
                ck(cudaStreamWaitEvent(s1, peer_ev_[0], 0), "attn tail wait0");
                norm_add_reduce_quant_q8_1(sc_[1].x, sc_[0].o, sc_[1].o, rows, E_, layers_[1][l].post_attn, post_eps_,
                                           layers_[1][l].ffn_norm, rms_eps_, sc_[1].q8, s1);
            }
        } else {
            if (s0 != 0 || s1 != 0) allreduce2_streams(sc_[0].o, sc_[1].o, (size_t) rows * E_, s0, s1);
            else allreduce2(sc_[0].o, sc_[1].o, (size_t) rows * E_);
            for (int rank = 0; rank < 2; ++rank) {
                ck(cudaSetDevice(rank), "set device");
                cudaStream_t st = st_of(rank);
                Scratch& s = sc_[rank];
                const LayerDev& L = layers_[rank][l];
                norm_add_rmsnorm_quant_q8_1(s.x, s.o, rows, E_, L.post_attn, post_eps_, L.ffn_norm, rms_eps_, s.q8, st);
            }
        }
        for (int rank = 0; rank < 2; ++rank) {
            ck(cudaSetDevice(rank), "set device");
            cudaStream_t st = st_of(rank);
            Scratch& s = sc_[rank];
            const LayerDev& L = layers_[rank][l];
            if (rows <= 8 && L.ffn_gate.iq4s.q && L.ffn_up.iq4s.q) {
                const IQ4S ws[2] = {L.ffn_gate.iq4s, L.ffn_up.iq4s};
                const int rs[2] = {FF_ / 2, FF_ / 2};
                float* const os[2] = {s.mg, s.mu};
                iq4s_gemv_segs(ws, rs, os, rs, 2, E_, s.q8, rows, st);
            } else if (rows <= 8 && L.ffn_gate.ks.q && L.ffn_up.ks.q) {
                const Q4KS ws[2] = {L.ffn_gate.ks, L.ffn_up.ks};
                const int rs[2] = {FF_ / 2, FF_ / 2};
                float* const os[2] = {s.mg, s.mu};
                q4ks_gemv_segs(ws, rs, os, rs, 2, E_, s.q8, rows, st);
            } else if (L.ffn_gate.nv.codes && L.ffn_up.nv.codes) {
                Nvf4Segs segs;
                segs.codes[0] = L.ffn_gate.nv.codes; segs.sc[0] = L.ffn_gate.nv.sc; segs.S[0] = L.ffn_gate.nv.S; segs.out[0] = s.mg; segs.out_stride[0] = FF_ / 2; segs.cum[0] = FF_ / 2;
                segs.codes[1] = L.ffn_up.nv.codes;   segs.sc[1] = L.ffn_up.nv.sc;   segs.S[1] = L.ffn_up.nv.S;   segs.out[1] = s.mu; segs.out_stride[1] = FF_ / 2; segs.cum[1] = FF_;
                segs.nsegs = 2;
                nvf4_gemv_segs(segs, E_, s.q8, rows, st);
            } else {
                mmvq_dense(L.ffn_gate, s.q8, E_ / 32, rows, s.mg, FF_ / 2, st);
                mmvq_dense(L.ffn_up, s.q8, E_ / 32, rows, s.mu, FF_ / 2, st);
            }
            swiglu_quant_q8_1(s.mg, s.mu, rows, FF_ / 2, s.q8, st);
            mmvq_dense(L.ffn_down, s.q8, (FF_ / 2) / 32, rows, (p2p_ && peer_ev_[0] && peer_ev_[1]) ? s.act : s.o, E_, st);
        }
        if (p2p_ && peer_ev_[0] && peer_ev_[1]) {
            const int ex = l * 2 + 1;
            if (peer_flags) {
                ck(cudaSetDevice(0), "set device");
                peer_publish_flag(d_flags_[1] + ex, d_ep_[0], s0);
                ck(cudaSetDevice(1), "set device");
                peer_publish_flag(d_flags_[0] + ex, d_ep_[1], s1);
                if (l + 1 < NL_) {
                    ck(cudaSetDevice(0), "set device");
                    norm_add_reduce_quant_q8_1(sc_[0].x, sc_[0].act, sc_[1].act, rows, E_, layers_[0][l].post_ffw,
                                               post_eps_, layers_[0][l + 1].attn_norm, rms_eps_, sc_[0].q8, s0,
                                               d_flags_[0], d_ep_[0], ex);
                    ck(cudaSetDevice(1), "set device");
                    norm_add_reduce_quant_q8_1(sc_[1].x, sc_[0].act, sc_[1].act, rows, E_, layers_[1][l].post_ffw,
                                               post_eps_, layers_[1][l + 1].attn_norm, rms_eps_, sc_[1].q8, s1,
                                               d_flags_[1], d_ep_[1], ex);
                } else {
                    ck(cudaSetDevice(0), "set device");
                    norm_add_reduce_rows(sc_[0].x, sc_[0].act, sc_[1].act, rows, E_, layers_[0][l].post_ffw, post_eps_,
                                         s0, d_flags_[0], d_ep_[0], ex);
                    ck(cudaSetDevice(1), "set device");
                    norm_add_reduce_rows(sc_[1].x, sc_[0].act, sc_[1].act, rows, E_, layers_[1][l].post_ffw, post_eps_,
                                         s1, d_flags_[1], d_ep_[1], ex);
                }
            } else {
                ck(cudaSetDevice(1), "set device");
                ck(cudaEventRecord(peer_ev_[1], s1), "ffn tail ev1");
                ck(cudaSetDevice(0), "set device");
                ck(cudaEventRecord(peer_ev_[0], s0), "ffn tail ev0");
                if (l + 1 < NL_) {
                    ck(cudaStreamWaitEvent(s0, peer_ev_[1], 0), "ffn tail wait1");
                    norm_add_reduce_quant_q8_1(sc_[0].x, sc_[0].act, sc_[1].act, rows, E_, layers_[0][l].post_ffw, post_eps_,
                                               layers_[0][l + 1].attn_norm, rms_eps_, sc_[0].q8, s0);
                    ck(cudaSetDevice(1), "set device");
                    ck(cudaStreamWaitEvent(s1, peer_ev_[0], 0), "ffn tail wait0");
                    norm_add_reduce_quant_q8_1(sc_[1].x, sc_[0].act, sc_[1].act, rows, E_, layers_[1][l].post_ffw, post_eps_,
                                               layers_[1][l + 1].attn_norm, rms_eps_, sc_[1].q8, s1);
                } else {
                    ck(cudaStreamWaitEvent(s0, peer_ev_[1], 0), "ffn tail wait1");
                    norm_add_reduce_rows(sc_[0].x, sc_[0].act, sc_[1].act, rows, E_, layers_[0][l].post_ffw, post_eps_, s0);
                    ck(cudaSetDevice(1), "set device");
                    ck(cudaStreamWaitEvent(s1, peer_ev_[0], 0), "ffn tail wait0");
                    norm_add_reduce_rows(sc_[1].x, sc_[0].act, sc_[1].act, rows, E_, layers_[1][l].post_ffw, post_eps_, s1);
                }
            }
        } else {
            if (s0 != 0 || s1 != 0) allreduce2_streams(sc_[0].o, sc_[1].o, (size_t) rows * E_, s0, s1);
            else allreduce2(sc_[0].o, sc_[1].o, (size_t) rows * E_);
            for (int rank = 0; rank < 2; ++rank) {
                ck(cudaSetDevice(rank), "set device");
                cudaStream_t st = st_of(rank);
                Scratch& s = sc_[rank];
                const LayerDev& L = layers_[rank][l];
                if (l + 1 < NL_) {
                    const LayerDev& Ln = layers_[rank][l + 1];
                    norm_add_rmsnorm_quant_q8_1(s.x, s.o, rows, E_, L.post_ffw, post_eps_, Ln.attn_norm, rms_eps_, s.q8, st);
                } else {
                    norm_add_rows(s.x, s.o, rows, E_, L.post_ffw, post_eps_, st);
                }
            }
        }
        q8_prepared = true;
        if (!pos0p0 && pos0 == 0 && !debug_dir_.empty()) dump_dev("layer_" + std::to_string(l) + ".bin", sc_[0].x, (size_t) rows * E_);
        if (want_taps && has_draft_) {
            for (int j = 0; j < (int) d_targets_.size(); ++j) {
                if (d_targets_[j] != l) continue;
                ck(cudaSetDevice(0), "set device");
                Scratch& s = sc_[0];
                // Use dedicated tap_q8 so we never overwrite s.q8, which already holds normalized+weighted
                // activations prepared for layer l+1 by norm_add_reduce_quant_q8_1.
                void* tq8 = s.tap_q8 ? s.tap_q8 : s.q8;
                if (!s.tap_q8) q8_prepared = false;
                quantize_q8_1(s.x, tq8, E_, rows, s0);
                if (dfc_q4s_[j].q) q4s_gemv(dfc_q4s_[j], E_, E_, tq8, d_fc_tmp_, E_, rows, s0);
                else mmvq_dense(dfc_contig_[j], tq8, E_ / 32, rows, d_fc_tmp_, E_, s0);
                add_rows(d_dacc_, d_fc_tmp_, rows, E_, s0);
            }
        }
    }
    for (int rank = 0; rank < 2; ++rank) {
        ck(cudaSetDevice(rank), "set device");
        cudaStream_t st = st_of(rank);
        Scratch& s = sc_[rank];
        rmsnorm_to(s.x, s.xn, rows, E_, onorm_[rank], rms_eps_, st);
    }
    if (compute_head_flag && head_mode > 0) {
        for (int rank = 0; rank < 2; ++rank) {
            ck(cudaSetDevice(rank), "set device");
            cudaStream_t st = st_of(rank);
            quantize_q8_1(sc_[rank].xn, sc_[rank].q8, E_, rows, st);
            head_logits_mm(rank, rows, st);
            if (head_mode == 1) {
                logits_argmax(sc_[rank].logits, rows, local_vocab_, rank * local_vocab_, am_ids_[rank], am_vals_[rank], st);
            } else if (head_mode == 2) {
                logits_sample_cand(sc_[rank].logits, rows, local_vocab_, rank * local_vocab_, out_mult_, softcap_,
                                   inv_t, 14.0f, cand_ids_[rank], cand_vals_[rank], cand_cnt_[rank],
                                   cand_max_[rank], cand_sum_[rank], st, d_smp_scr_[rank]);
            }
        }
    }
}

void Engine::forward_chunk(const uint32_t* ids, const float* const* img_rows, int rows, int pos0,
                           bool compute_head_flag, bool want_taps, std::vector<float>& logits_out,
                           std::vector<uint32_t>* argmax_out, std::vector<CandDist>* cands_out,
                           const Sampling* samp_for_cand) {
    embed_text(ids, img_rows, rows, false);
    if (pos0 == 0 && !debug_dir_.empty()) dump_dev("embed.bin", sc_[0].x, (size_t) rows * E_);

    static const int fast_keys = []() {
        const char* e = std::getenv("GL_FAST_KEYS");
        return e ? std::atoi(e) : kFastAttnMaxKeys;
    }();
    static const bool use_graph_env = std::getenv("GL_NO_GRAPH") == nullptr;
    // A full forward graph of this 52-layer TP2 model has over a thousand nodes; cudaGraphLaunch's host cost grows
    // with them (~0.5 ms here) and is serial before the GPU starts, while eager launches hide behind the 20+ ms of
    // GPU work. The default therefore keeps the historical rows==1/fast-regime graph; GL_GRAPH_VERIFY=1 selects the
    // (byte-exact, see GL_DUMP_HIDDEN) plan-keyed graph for draft-verify widths and deep contexts too.
    static const bool graph_verify = std::getenv("GL_GRAPH_VERIFY") != nullptr;
    const int head_mode = !compute_head_flag ? 0 : (argmax_out ? 1 : (cands_out ? 2 : 0));
    const float inv_t = (head_mode == 2 && samp_for_cand && samp_for_cand->temperature > 0.f)
                        ? (1.f / samp_for_cand->temperature)
                        : 1.f;
    int inv_t_bits = 0;
    std::memcpy(&inv_t_bits, &inv_t, 4);
    static const bool attn_pair = std::getenv("GL_ATTN_NO_PAIR") == nullptr;
    static const bool attn_tc = std::getenv("GL_ATTN_NO_TC") == nullptr;
    const bool tc_ok = attn_tc && NH_ == 32;
    AttnPlan full_plan = make_attn_plan(rows, pos0, 0, fast_keys, tc_ok);
    full_plan.pair_ok = (NH_ == 32 && !full_plan.tc)
                        ? make_pair_ok(rows, pos0, full_plan.nparts, 0, attn_pair && full_plan.split)
                        : 0;
    if (std::getenv("GL_TRACE_PAIR") && full_plan.pair_ok)
        std::fprintf(stderr, "glimmer-tp2: pair rows=%d pos=%d nparts=%d mask=0x%x\n", rows, pos0,
                     full_plan.nparts, full_plan.pair_ok);
    const AttnPlan slide_plan = make_attn_plan(rows, pos0, 2048, fast_keys, tc_ok);
    // The graph captures the same kernels and the same split plan the eager path would run for this (rows, pos0);
    // the plan is part of the graph key, so replay only happens when the current chunk's plan matches the capture.
    const bool can_graph = use_graph_env && p2p_ && st_[0] && st_[1] && debug_dir_.empty()
                           && (((rows == 1) && (pos0 + rows <= fast_keys)) || graph_verify)
                           && (!compute_head_flag || head_mode > 0);

    if (can_graph) {
        static const bool use_peer_flags = std::getenv("GL_NO_PEER_FLAGS") == nullptr;
        const uint32_t ep = ++peer_ep_;
        // Wait for default-stream embed_text on both devices, upload pos0 (and epoch when using peer flags).
        ck(cudaSetDevice(1), "set device");
        ck(cudaEventRecord(peer_ev_[1], 0), "ev1 embed");
        ck(cudaStreamWaitEvent(st_[1], peer_ev_[1], 0), "wait1 embed");
        ck(cudaMemcpyAsync(d_pos0_[1], &pos0, sizeof(int), cudaMemcpyHostToDevice, st_[1]), "pos0 h2d 1");
        if (use_peer_flags) {
            ck(cudaMemcpyAsync(d_ep_[1], &ep, sizeof(uint32_t), cudaMemcpyHostToDevice, st_[1]), "ep h2d 1");
        } else {
            ck(cudaEventRecord(peer_ev_[1], st_[1]), "ev1 ready");
        }

        ck(cudaSetDevice(0), "set device");
        ck(cudaEventRecord(peer_ev_[0], 0), "ev0 embed");
        ck(cudaStreamWaitEvent(st_[0], peer_ev_[0], 0), "wait0 embed");
        ck(cudaMemcpyAsync(d_pos0_[0], &pos0, sizeof(int), cudaMemcpyHostToDevice, st_[0]), "pos0 h2d 0");
        if (use_peer_flags) {
            ck(cudaMemcpyAsync(d_ep_[0], &ep, sizeof(uint32_t), cudaMemcpyHostToDevice, st_[0]), "ep h2d 0");
        } else {
            ck(cudaStreamWaitEvent(st_[0], peer_ev_[1], 0), "wait0 peer1");
        }

        cudaGraphExec_t exec = nullptr, exec1 = nullptr;
        for (const auto& ge : graphs_) {
            if (ge.rows == rows && ge.head == compute_head_flag && ge.taps == want_taps && ge.head_mode == head_mode
                && ge.full.nparts == full_plan.nparts && ge.full.split == full_plan.split && ge.full.tc == full_plan.tc
                && ge.full.pair_ok == full_plan.pair_ok
                && ge.slide.nparts == slide_plan.nparts && ge.slide.split == slide_plan.split && ge.slide.tc == slide_plan.tc
                && (head_mode != 2 || ge.inv_t_bits == inv_t_bits)) {
                exec = ge.exec;
                exec1 = ge.exec1;
                break;
            }
        }
        if (!exec) {
            const auto cap_t0 = std::chrono::steady_clock::now();
            if (use_peer_flags) {
                // Capture rank 0 and rank 1 independently on their own streams; synchronization inside the forward
                // pass uses device-side peer flags so there are no cross-GPU event nodes in the graph.
                cudaGraph_t g0 = nullptr, g1 = nullptr;
                ck(cudaSetDevice(0), "set device");
                ck(cudaStreamSynchronize(st_[0]), "sync0 before capture");
                ck(cudaSetDevice(1), "set device");
                ck(cudaStreamSynchronize(st_[1]), "sync1 before capture");
                ck(cudaSetDevice(0), "set device");
                ck(cudaStreamBeginCapture(st_[0], cudaStreamCaptureModeThreadLocal), "graph0 capture begin");
                ck(cudaSetDevice(1), "set device");
                ck(cudaStreamBeginCapture(st_[1], cudaStreamCaptureModeThreadLocal), "graph1 capture begin");
                forward_layers(rows, pos0, d_pos0_[0], d_pos0_[1], compute_head_flag, want_taps, head_mode, inv_t,
                               full_plan, slide_plan, st_[0], st_[1], true);
                ck(cudaSetDevice(0), "set device");
                ck(cudaStreamEndCapture(st_[0], &g0), "graph0 capture end");
                ck(cudaSetDevice(1), "set device");
                ck(cudaStreamEndCapture(st_[1], &g1), "graph1 capture end");
                ck(cudaSetDevice(0), "set device");
                ck(cudaGraphInstantiate(&exec, g0, nullptr, nullptr, 0), "graph0 instantiate");
                ck(cudaGraphDestroy(g0), "graph0 destroy");
                ck(cudaSetDevice(1), "set device");
                ck(cudaGraphInstantiate(&exec1, g1, nullptr, nullptr, 0), "graph1 instantiate");
                ck(cudaGraphDestroy(g1), "graph1 destroy");
                graphs_.push_back({rows, compute_head_flag, want_taps, head_mode, inv_t_bits, full_plan, slide_plan,
                                   exec, exec1});
            } else {
                cudaGraph_t g = nullptr;
                // Capture on idle streams so a graph of another shape that is still queued on st_[0]/st_[1] is not
                // pending while this capture records its nodes.
                ck(cudaSetDevice(0), "set device");
                ck(cudaStreamSynchronize(st_[0]), "sync0 before capture");
                ck(cudaSetDevice(1), "set device");
                ck(cudaStreamSynchronize(st_[1]), "sync1 before capture");
                ck(cudaSetDevice(0), "set device");
                ck(cudaStreamBeginCapture(st_[0], cudaStreamCaptureModeThreadLocal), "graph capture begin");
                ck(cudaEventRecord(peer_ev_[0], st_[0]), "ev0 fork");
                ck(cudaSetDevice(1), "set device");
                ck(cudaStreamWaitEvent(st_[1], peer_ev_[0], 0), "wait1 fork");
                forward_layers(rows, pos0, d_pos0_[0], d_pos0_[1], compute_head_flag, want_taps, head_mode, inv_t,
                               full_plan, slide_plan, st_[0], st_[1], false);
                // Join st_[1] back into st_[0] so the entire dual-GPU graph ends on st_[0]
                ck(cudaSetDevice(1), "set device");
                ck(cudaEventRecord(peer_ev_[1], st_[1]), "ev1 join");
                ck(cudaSetDevice(0), "set device");
                ck(cudaStreamWaitEvent(st_[0], peer_ev_[1], 0), "wait0 join");
                ck(cudaStreamEndCapture(st_[0], &g), "graph capture end");
                ck(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0), "graph instantiate");
                ck(cudaGraphDestroy(g), "graph destroy");
                graphs_.push_back({rows, compute_head_flag, want_taps, head_mode, inv_t_bits, full_plan, slide_plan,
                                   exec, nullptr});
            }
            if (std::getenv("GL_TRACE_GRAPH")) {
                const double ms = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - cap_t0).count();
                std::fprintf(stderr,
                             "glimmer-tp2: graph capture rows=%d pos=%d head=%d mode=%d taps=%d full=%d/%d slide=%d/%d pair=0x%x %.1fms\n",
                             rows, pos0, (int) compute_head_flag, head_mode, (int) want_taps, full_plan.nparts,
                             (int) full_plan.split, slide_plan.nparts, (int) slide_plan.split, full_plan.pair_ok, ms);
            }
        }
        if (exec1) {
            ck(cudaSetDevice(0), "set device");
            ck(cudaGraphLaunch(exec, st_[0]), "graph0 launch");
            ck(cudaSetDevice(1), "set device");
            ck(cudaGraphLaunch(exec1, st_[1]), "graph1 launch");
        } else {
            ck(cudaSetDevice(0), "set device");
            ck(cudaGraphLaunch(exec, st_[0]), "graph launch");
        }
        if (compute_head_flag && head_mode == 1) {
            for (int rank = 0; rank < 2; ++rank) {
                ck(cudaSetDevice(rank), "set device");
                cudaStream_t st = (rank == 1 && !exec1) ? st_[0] : st_[rank];
                ck(cudaMemcpyAsync(am_pin_[rank]->ids, am_ids_[rank], (size_t) rows * 4, cudaMemcpyDeviceToHost, st), "am id");
                ck(cudaMemcpyAsync(am_pin_[rank]->vals, am_vals_[rank], (size_t) rows * 4, cudaMemcpyDeviceToHost, st), "am val");
            }
            ck(cudaSetDevice(0), "set device");
            ck(cudaStreamSynchronize(st_[0]), "graph0 sync");
            if (exec1) {
                ck(cudaSetDevice(1), "set device");
                ck(cudaStreamSynchronize(st_[1]), "graph1 sync");
            }
            const int* id0 = am_pin_[0]->ids;
            const int* id1 = am_pin_[1]->ids;
            const float* v0 = am_pin_[0]->vals;
            const float* v1 = am_pin_[1]->vals;
            argmax_out->resize((size_t) rows);
            for (int r = 0; r < rows; ++r)
                (*argmax_out)[(size_t) r] = (uint32_t) (v0[r] >= v1[r] ? id0[r] : id1[r]);
        } else if (compute_head_flag && head_mode == 2) {
            if (!exec1) {
                ck(cudaSetDevice(0), "set device");
                ck(cudaStreamSynchronize(st_[0]), "graph0 sync");
            }
            if (!collect_cands(rows, *samp_for_cand, *cands_out)) {
                cands_out->clear();
                compute_head(sc_[0].xn, sc_[1].xn, rows, logits_out);
            }
        } else {
            // Ensure stream 0 callers (like drafter_commit) see completed sc_[0].x / d_dacc_
            ck(cudaSetDevice(0), "set device");
            ck(cudaEventRecord(peer_ev_[0], st_[0]), "ev0 graph done");
            ck(cudaStreamWaitEvent(0, peer_ev_[0], 0), "wait0 graph done");
            if (exec1) {
                ck(cudaSetDevice(1), "set device");
                ck(cudaEventRecord(peer_ev_[1], st_[1]), "ev1 graph done");
                ck(cudaStreamWaitEvent(0, peer_ev_[1], 0), "wait1 graph done");
            }
        }
        dump_hidden_step(rows, pos0, head_mode);
        return;
    }

    forward_layers(rows, pos0, nullptr, nullptr, compute_head_flag, want_taps, 0, inv_t, full_plan, slide_plan, 0, 0);
    if (pos0 == 0 && !debug_dir_.empty()) dump_dev("final_norm.bin", sc_[0].xn, (size_t) rows * E_);
    if (compute_head_flag) {
        if (argmax_out) {
            compute_head_argmax(sc_[0].xn, sc_[1].xn, rows, *argmax_out);
        } else if (cands_out) {
            const bool async_dual = st_[0] && st_[1];
            for (int rank = 0; rank < 2; ++rank) {
                ck(cudaSetDevice(rank), "set device");
                cudaStream_t st = async_dual ? st_[rank] : 0;
                if (async_dual) {
                    if (peer_ev_[rank]) {
                        ck(cudaEventRecord(peer_ev_[rank], 0), "ev smp src");
                        ck(cudaStreamWaitEvent(st, peer_ev_[rank], 0), "wait smp src");
                    } else {
                        ck(cudaStreamSynchronize(0), "sync smp src");
                    }
                }
                quantize_q8_1(sc_[rank].xn, sc_[rank].q8, E_, rows, st);
                head_logits_mm(rank, rows, st);
                logits_sample_cand(sc_[rank].logits, rows, local_vocab_, rank * local_vocab_, out_mult_, softcap_,
                                   inv_t, 14.0f, cand_ids_[rank], cand_vals_[rank], cand_cnt_[rank],
                                   cand_max_[rank], cand_sum_[rank], st, d_smp_scr_[rank]);
            }
            if (!collect_cands(rows, *samp_for_cand, *cands_out)) {
                cands_out->clear();
                compute_head(sc_[0].xn, sc_[1].xn, rows, logits_out);
            }
        } else {
            compute_head(sc_[0].xn, sc_[1].xn, rows, logits_out);
            if (pos0 == 0 && !debug_dir_.empty()) {
                FILE* f = std::fopen((debug_dir_ + "/logits.bin").c_str(), "wb");
                if (f) { std::fwrite(logits_out.data(), 4, logits_out.size(), f); std::fclose(f); }
            }
        }
    }
    dump_hidden_step(rows, pos0, head_mode);
}

void Engine::embed_prefill(const uint32_t* ids, const float* const* img_rows, int rows) {
    for (int rank = 0; rank < 2; ++rank) {
        ck(cudaSetDevice(rank), "set device");
        ck(cudaMemcpyAsync(pf_ids_[rank], ids, (size_t) rows * 4, cudaMemcpyHostToDevice, 0), "pf ids h2d");
        const int lo = rank * local_vocab_, hi = lo + local_vocab_;
        // Prefill: every row is looked up; a card whose id falls outside its half contributes zeros.
        if (emb_[rank].nv.codes) {
            nvf4_embed_rows(emb_[rank].nv, E_, lo, local_vocab_, pf_ids_[rank], rows, pf_x_[rank], 0);
        } else {
            embed_lookup_rows((const uint8_t*) emb_[rank].data, emb_[rank].type, emb_[rank].row_stride, E_, lo, hi,
                              pf_ids_[rank], rows, pf_x_[rank], 0);
        }
    }
    allreduce2(pf_x_[0], pf_x_[1], (size_t) rows * E_);
    for (int rank = 0; rank < 2; ++rank) {
        ck(cudaSetDevice(rank), "set device");
        rmsnorm_rows(pf_x_[rank], rows, E_, nullptr, rms_eps_, false, 0);
        for (int i = 0; i < rows; ++i)
            if (img_rows && img_rows[i])
                ck(cudaMemcpy(pf_x_[rank] + (size_t) i * E_, img_rows[i], (size_t) E_ * 4,
                              cudaMemcpyHostToDevice), "pf image h2d");
    }
}

void Engine::prefill_chunk(const uint32_t* ids, const float* const* img_rows, int rows, int pos0, bool want_taps,
                           bool last_chunk, std::vector<float>& logits_out, std::vector<uint32_t>* argmax_out) {
    embed_prefill(ids, img_rows, rows);
    if (want_taps && has_draft_) {
        ck(cudaSetDevice(0), "set device");
        ck(cudaMemsetAsync(pf_dacc_, 0, (size_t) rows * E_ * 4, 0), "pf dacc memset");
    }
    static const bool use_f32acc = std::getenv("GL_PF_F32ACC") != nullptr;
    const bool f16_pipe = !use_f32acc && p2p_;
    const char* i8_env = std::getenv("GL_PF_I8");
    const bool i8_req = !i8_env || std::strcmp(i8_env, "0") != 0;
    const bool async_deq = f16_pipe && !i8_req && pf_wh2_[0] && pf_wh2_[1] && pf_deq_st_[0] && pf_deq_st_[1];
    auto dequant_w = [&](int rank, const QWeight& w, __half* dst_wh, cudaStream_t s = 0) {
        if (w.ks.q) {
            dequant_q4ks_f16(w.ks, w.nrows, w.ncols, dst_wh, s);
        } else if (w.q6s.ql) {
            dequant_q6s_f16(w.q6s, w.nrows, w.ncols, dst_wh, s);
        } else if (w.q8s.q) {
            dequant_q8s_f16(w.q8s, w.nrows, w.ncols, dst_wh, s);
        } else if (w.iq4s.q) {
            dequant_iq4s_f16(w.iq4s, w.nrows, w.ncols, dst_wh, s);
        } else if (w.nv.codes) {
            dequant_nvf4_f16(w.nv, w.nrows, w.ncols, dst_wh, s);
        } else {
            const size_t nblocks = (size_t) w.nrows * (size_t) w.ncols / (size_t) type_info(w.type).block;
            dequant_matrix_f16(w.data, w.type, nblocks, dst_wh, s);
        }
    };
    auto dequant_qgkv = [&](int rank, const LayerDev& L, __half* dst, cudaStream_t s) {
        const int qd_l = QD_ / 2, kd_l = HD_;
        dequant_w(rank, L.q, dst, s);
        dequant_w(rank, L.gate, dst + (size_t) qd_l * E_, s);
        dequant_w(rank, L.k, dst + (size_t) (2 * qd_l) * E_, s);
        dequant_w(rank, L.v, dst + (size_t) (2 * qd_l + kd_l) * E_, s);
    };
    auto dequant_ffn_gu = [&](int rank, const LayerDev& L, __half* dst, cudaStream_t s) {
        dequant_w(rank, L.ffn_gate, dst, s);
        dequant_w(rank, L.ffn_up, dst + (size_t) (FF_ / 2) * E_, s);
    };
    int i8_groups = 1;
    const size_t wh_bytes = (size_t) E_ * (size_t) FF_ * 2;
    // INT8 weight dequant onto an explicit target and stream. The async ping-pong path pre-dequantises a whole
    // layer one iteration ahead on the side stream; scale pointers address per-stage slots inside the slab.
    auto dequant_w_i8_s = [&](int rank, const QWeight& w, int8_t* dst, float* wscale, cudaStream_t s) {
        if (w.ks.q) {
            gl::dequant_q4ks_to_i8_row(w.ks, w.nrows, w.ncols, i8_groups, dst, wscale, 0, s);
        } else if (w.q6s.ql) {
            gl::dequant_q6s_to_i8_row(w.q6s, w.nrows, w.ncols, i8_groups, dst, wscale, 0, s);
        } else if (w.q8s.q) {
            gl::dequant_q8s_to_i8_row(w.q8s, w.nrows, w.ncols, i8_groups, dst, wscale, 0, s);
        } else if (w.iq4s.q) {
            gl::dequant_iq4s_to_i8_row(w.iq4s, w.nrows, w.ncols, i8_groups, dst, wscale, 0, s);
        } else if (w.nv.codes) {
            gl::dequant_nvf4_to_i8_row(w.nv, w.nrows, w.ncols, dst, wscale, s);
        } else {
            // Non-quantised weights (not this pack): stage through the f16 tail of pf_wh_ on the caller's stream.
            __half* f16_tmp = reinterpret_cast<__half*>((char*) pf_wh_[rank] + wh_bytes -
                                                        (size_t) w.nrows * (size_t) w.ncols * 2);
            dequant_w(rank, w, f16_tmp, s);
            gl::quantize_f16_to_i8_row(f16_tmp, w.nrows, w.ncols, 1, dst, wscale, s);
        }
    };
    const PfWnSlab slab = make_pf_wn_slab(E_, QD_, HD_, FF_);
    auto wn_sc = [&](int rank, int b) { return (float*) ((char*) pf_wn_[rank][b] + slab.sc_off); };
    auto wn_dequant_layer = [&](int rank, int l, int8_t* base, float* sc, cudaStream_t s) {
        const LayerDev& L = layers_[rank][l];
        const int qd_l = QD_ / 2, kd_l = HD_;
        dequant_w_i8_s(rank, L.q, base, sc, s);  // qgkv stack in split-kernel column order: q | gate | k | v
        dequant_w_i8_s(rank, L.gate, base + (size_t) qd_l * E_, sc + qd_l, s);
        dequant_w_i8_s(rank, L.k, base + (size_t) (2 * qd_l) * E_, sc + 2 * qd_l, s);
        dequant_w_i8_s(rank, L.v, base + (size_t) (2 * qd_l + kd_l) * E_, sc + 2 * qd_l + kd_l, s);
        dequant_w_i8_s(rank, L.o, base + slab.off_o, sc + slab.sc_o, s);
        // Stacked gate+up: one dequant per layer feeds every token tile (the old tile loop re-dequantised twice).
        dequant_w_i8_s(rank, L.ffn_gate, base + slab.off_gu, sc + slab.sc_g, s);
        dequant_w_i8_s(rank, L.ffn_up, base + slab.off_gu + (size_t) (FF_ / 2) * E_, sc + slab.sc_g + FF_ / 2, s);
        dequant_w_i8_s(rank, L.ffn_down, base + slab.off_dn, sc + slab.sc_d, s);
    };
    auto linear_rank = [&](int rank, const QWeight& w, const __half* xh, float* out) {
        dequant_w(rank, w, pf_wh_[rank], 0);
        if (!use_f32acc) {
            gemm_qk_half_f16acc(rank, rows, w.nrows, w.ncols, xh, pf_wh_[rank], pf_out_h_[rank]);
            cast_f16_f32(pf_out_h_[rank], out, rows * w.nrows, 0);
        } else {
            gemm_qk_half(rank, rows, w.nrows, w.ncols, xh, pf_wh_[rank], out);
        }
    };
    // INT8 cuBLAS prefill path (default on; set GL_PF_I8=0 to disable): block-256 WHT + per-row int8 weights and
    // activations, ordinary INT8 GEMM (~130 TOPS), and a scaled int32->F16 epilogue.
    bool i8_on = i8_req && !use_f32acc && p2p_ && pf_wh2_[0] && pf_wh2_[1];
    i8_groups = 1;
    if (i8_on) {
        // cuBLAS INT8 tensor-op needs N % 16 == 0, and block-256 WHT needs K % 256 == 0.
        if (E_ % 256 != 0 || FF_ % 16 != 0 || (FF_ / 2) % 256 != 0 || (QD_ / 2) % 256 != 0 ||
            (QD_ + 2 * HD_) % 16 != 0) {
            i8_on = false;
        }
    }
    if (async_deq && !i8_on) {
        for (int rank = 0; rank < 2; ++rank) {
            ck(cudaSetDevice(rank), "set device");
            dequant_qgkv(rank, layers_[rank][0], pf_wh_[rank], pf_deq_st_[rank]);
            ck(cudaEventRecord(pf_deq_ev_[rank], pf_deq_st_[rank]), "pf deq ev");
        }
    }
    if (i8_on) {
        if (!pf_wn_[0][0] || !pf_wn_[1][0]) throw std::runtime_error("int8 prefill requires the pf_wn slabs");
        // Async dequant pipeline: layer 0 lands here; every later layer is enqueued one iteration ahead (at the
        // end of its predecessor's o-projection section). Each side-stream dequant first waits on ev[2] --
        // recorded after every down GEMM -- which is exactly when the slab it writes became free.
        for (int rank = 0; rank < 2; ++rank) {
            ck(cudaSetDevice(rank), "set device");
            cudaStream_t sdeq = pf_deq_st_[rank];
            ck(cudaStreamWaitEvent(sdeq, pf_wn_ev_[rank][2], 0), "wn prefetch wait");
            wn_dequant_layer(rank, 0, pf_wn_[rank][0], wn_sc(rank, 0), sdeq);
            ck(cudaEventRecord(pf_wn_ev_[rank][0], sdeq), "wn prefetch ready ev");
        }
    }
    bool xh_ready = false;
    for (int l = 0; l < NL_; ++l) {
        const bool sliding = sliding_[l] != 0;
        for (int rank = 0; rank < 2; ++rank) {
            ck(cudaSetDevice(rank), "set device");
            const LayerDev& L = layers_[rank][l];
            if (!xh_ready) rmsnorm_to_f16(pf_x_[rank], pf_xh_[rank], rows, E_, L.attn_norm, rms_eps_, 0);
            if (i8_on) {
                const int qd_l = QD_ / 2, kd_l = HD_;
                const int n_qgkv = 2 * qd_l + 2 * kd_l;
                int8_t* a8 = (int8_t*) pf_wh2_[rank];
                const size_t a8_bytes = ((size_t) rows * (size_t) (FF_ / 2) + 255) & ~(size_t) 255;
                float* asc = (float*) ((char*) pf_wh2_[rank] + a8_bytes);
                const int wb = l & 1;
                int8_t* w8 = pf_wn_[rank][wb];
                float* wsc = wn_sc(rank, wb);
                ck(cudaStreamWaitEvent(0, pf_wn_ev_[rank][wb], 0), "wn wait qgkv ready");
                gl::quantize_f16_to_i8_row(pf_xh_[rank], rows, E_, i8_groups, a8, asc, 0);
                const size_t off = ((size_t) n_qgkv * E_ + 255) & ~(size_t) 255;
                const size_t wh_bytes = (size_t) E_ * (size_t) FF_ * 2;
                if (off + (size_t) rows * n_qgkv * 4 <= wh_bytes) {
                    int32_t* scratch = reinterpret_cast<int32_t*>((char*) pf_wh_[rank] + off);
                    const int32_t alpha = 1, beta = 0;
                    ckb(cublasGemmEx(blas_[rank], CUBLAS_OP_T, CUBLAS_OP_N, n_qgkv, rows, E_, &alpha, w8, CUDA_R_8I,
                                     E_, a8, CUDA_R_8I, E_, &beta, scratch, CUDA_R_32I, n_qgkv, CUBLAS_COMPUTE_32I,
                                     CUBLAS_GEMM_DEFAULT_TENSOR_OP), "gemm_i8_qgkv");
                    gl::i8_scale_split_qgkv_f32(scratch, rows, qd_l, kd_l, asc, wsc, pf_q_[rank], pf_gate_[rank],
                                                pf_k_[rank], pf_v_[rank], 0);
                } else if ((wh_bytes - off) >= (size_t) n_qgkv * 4) {
                    // Chunk larger than the int32 scratch slab: tile the qgkv GEMM instead. The weights are already
                    // dequantised once above, int32 accumulation is exact so any row subset gives identical values,
                    // and the split epilogue is row-local -- bit-identical to the single call.
                    const int qt = (int) ((wh_bytes - off) / ((size_t) n_qgkv * 4));
                    int32_t* scratch = reinterpret_cast<int32_t*>((char*) pf_wh_[rank] + off);
                    const int32_t alpha = 1, beta = 0;
                    for (int r0 = 0; r0 < rows; r0 += qt) {
                        const int tr = std::min(qt, rows - r0);
                        ckb(cublasGemmEx(blas_[rank], CUBLAS_OP_T, CUBLAS_OP_N, n_qgkv, tr, E_, &alpha, w8, CUDA_R_8I,
                                         E_, a8 + (size_t) r0 * E_, CUDA_R_8I, E_, &beta, scratch, CUDA_R_32I, n_qgkv,
                                         CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "gemm_i8_qgkv_tile");
                        gl::i8_scale_split_qgkv_f32(scratch, tr, qd_l, kd_l, asc + (size_t) r0 * i8_groups, wsc,
                                                    pf_q_[rank] + (size_t) r0 * qd_l, pf_gate_[rank] + (size_t) r0 * qd_l,
                                                    pf_k_[rank] + (size_t) r0 * kd_l, pf_v_[rank] + (size_t) r0 * kd_l, 0);
                    }
                } else {
                    gemm_i8_f16(rank, rows, n_qgkv, E_, w8, a8, wsc, asc, i8_groups, pf_out_h_[rank]);
                    split_qgkv_f16_to_f32(pf_out_h_[rank], rows, qd_l, kd_l, pf_q_[rank], pf_gate_[rank], pf_k_[rank],
                                          pf_v_[rank], 0);
                }
            } else if (f16_pipe) {
                const int qd_l = QD_ / 2, kd_l = HD_;
                __half* w0 = pf_wh_[rank];
                if (async_deq) {
                    ck(cudaStreamWaitEvent(0, pf_deq_ev_[rank], 0), "pf wait qgkv");
                    dequant_w(rank, L.o, pf_wh2_[rank], pf_deq_st_[rank]);
                    ck(cudaEventRecord(pf_deq_ev_[rank], pf_deq_st_[rank]), "pf deq o ev");
                } else {
                    dequant_qgkv(rank, L, w0, 0);
                }
                gemm_qk_half_f16acc(rank, rows, 2 * qd_l + 2 * kd_l, E_, pf_xh_[rank], w0, pf_out_h_[rank]);
                if (async_deq) {
                    ck(cudaEventRecord(pf_gemm_ev_[rank], 0), "pf gemm qgkv ev");
                    ck(cudaStreamWaitEvent(pf_deq_st_[rank], pf_gemm_ev_[rank], 0), "pf deq wait qgkv");
                    dequant_ffn_gu(rank, L, pf_wh_[rank], pf_deq_st_[rank]);
                }
                split_qgkv_f16_to_f32(pf_out_h_[rank], rows, qd_l, kd_l, pf_q_[rank], pf_gate_[rank], pf_k_[rank],
                                      pf_v_[rank], 0);
            } else {
                linear_rank(rank, L.q, pf_xh_[rank], pf_q_[rank]);
                linear_rank(rank, L.gate, pf_xh_[rank], pf_gate_[rank]);
                linear_rank(rank, L.k, pf_xh_[rank], pf_k_[rank]);
                linear_rank(rank, L.v, pf_xh_[rank], pf_v_[rank]);
            }
            const int cap = kv_cap_[l];
            qk_norm_rope_store_kv(pf_q_[rank], pf_k_[rank], pf_v_[rank], kv_k_[rank][l], kv_v_[rank][l], cap, rows,
                                  NH_ / 2, HD_, L.q_norm, L.k_norm, inv_freq_[rank], pos0, sliding,
                                  1.0f / std::sqrt((float) HD_), rms_eps_, 0);
            static const bool pf_no_flash = std::getenv("GL_PF_NO_FLASH") != nullptr;
            static const bool fa2_on = []() {
                const char* e = std::getenv("GL_PF_FA2");
                return !e || std::strcmp(e, "0") != 0;
            }();
            static const int fa2_min_pos = []() {
                const char* e = std::getenv("GL_PF_FA2_MINPOS");
                return e ? std::atoi(e) : 0;   // FA2 for every full-attention chunk; raise it to keep the Q8 kernel
            }();
            static const bool fa2_cmp = std::getenv("GL_PF_FA2_CMP") != nullptr;
            static const bool fa2_sliding_on = []() {
                const char* e = std::getenv("GL_PF_FA2_SLIDING");
                return !e || std::strcmp(e, "0") != 0;
            }();
            // Full-attention chunks run the vendored FlashAttention-2 sm75 kernel over a staged F16 prefix (it beat
            // the engine's Q8 flash kernel at every depth measured: +30% prefill at 200k, +5% at 10k); sliding-window
            // blocks stage [max(0, pos0 - 2048 + 1), pos0 + rows) out of their ring and use FA2's Is_local mode.
            const bool fa2_use = fa2_on && (NH_ / 2) == 16 && HD_ == 128 &&
                                 (!sliding ? (pos0 >= fa2_min_pos) : (fa2_sliding_on && (pos0 + rows <= ctx_)));
            if (fa2_use) {
                if (!sliding) {
                    stage_kv_f16(kv_k_[rank][l], kv_v_[rank][l], pf_stage_k_[rank], pf_stage_v_[rank], 0,
                                 pos0 + rows, 0);
                    pf_fa2_attn(pf_q_[rank], pf_stage_k_[rank], pf_stage_v_[rank], pf_oacc_[rank], pf_qhalf_[rank],
                                rows, pos0 + rows, NH_ / 2, 1, 0, 1.0f, 0, 0);
                } else {
                    const int key_start = std::max(0, pos0 - 2048 + 1);
                    const int nkeys = (pos0 + rows) - key_start;
                    stage_kv_ring_f16(kv_k_[rank][l], kv_v_[rank][l], cap, pf_stage_k_[rank], pf_stage_v_[rank],
                                      key_start, nkeys, 0);
                    pf_fa2_attn(pf_q_[rank], pf_stage_k_[rank], pf_stage_v_[rank], pf_oacc_[rank], pf_qhalf_[rank],
                                rows, nkeys, NH_ / 2, 1, 0, 1.0f, 0, 2048);
                }
                if (fa2_cmp) {
                    const int cmp_rows = std::min(rows, 64);
                    std::vector<float> a((size_t) cmp_rows * (QD_ / 2)), b(a.size());
                    ck(cudaMemcpy(a.data(), pf_oacc_[rank], (size_t) cmp_rows * (QD_ / 2) * 4,
                                  cudaMemcpyDeviceToHost), "fa2 cmp a");
                    pf_flash_attn_q8(pf_q_[rank], kv_k_[rank][l], kv_v_[rank][l], cap, rows, NH_ / 2, pos0,
                                     sliding ? 2048 : 0, pf_oacc_[rank], 0);
                    ck(cudaMemcpy(b.data(), pf_oacc_[rank], (size_t) cmp_rows * (QD_ / 2) * 4,
                                  cudaMemcpyDeviceToHost), "fa2 cmp b");
                    double amax = 0.0, bmax = 0.0;
                    for (size_t i = 0; i < a.size(); ++i) {
                        const double d = fabs((double) a[i] - (double) b[i]);
                        amax = std::max(amax, d);
                        bmax = std::max(bmax, fabs((double) b[i]));
                    }
                    std::fprintf(stderr, "[fa2-cmp] rank=%d layer=%d rows=%d pos0=%d max|fa2-q8|=%.3e rel=%.3e\n",
                                 rank, l, cmp_rows, pos0, amax, bmax > 0 ? amax / bmax : 0.0);
                }
            } else if (!pf_no_flash && (NH_ / 2) == 16) {
                pf_flash_attn_q8(pf_q_[rank], kv_k_[rank][l], kv_v_[rank][l], cap, rows, NH_ / 2, pos0,
                                 sliding ? 2048 : 0, pf_oacc_[rank], 0);
            } else {
                const int M = rows * (NH_ / 2);
                cast_f32_f16(pf_q_[rank], pf_qh_[rank], M * HD_, 0);
                attn_state_init(pf_mx_[rank], pf_l_[rank], pf_oacc_[rank], M, 0);
                const int key_start = sliding ? std::max(0, pos0 - 2048 + 1) : 0;
                const int key_end = pos0 + rows;
                for (int c0 = key_start; c0 < key_end; c0 += kPfAttnChunk) {
                    const int n = std::min(kPfAttnChunk, key_end - c0);
                    dequant_kv_chunk(kv_k_[rank][l], cap, c0, n, pf_kh_[rank], 0);
                    dequant_kv_chunk(kv_v_[rank][l], cap, c0, n, pf_vh_[rank], 0);
                    gemm_qk_half(rank, M, n, HD_, pf_qh_[rank], pf_kh_[rank], pf_scores_[rank]);
                    attn_softmax_update(pf_scores_[rank], pf_p_[rank], pf_mx_[rank], pf_l_[rank], pf_scale_[rank],
                                        M, n, c0, pos0, NH_ / 2, sliding ? 2048 : 0, 0);
                    gemm_pv_half(rank, M, n, HD_, pf_p_[rank], pf_vh_[rank], pf_ochunk_[rank]);
                    attn_accum(pf_oacc_[rank], pf_ochunk_[rank], pf_scale_[rank], M, 0);
                }
                attn_normalize(pf_oacc_[rank], pf_l_[rank], M, 0);
            }
            if (i8_on) {
                int8_t* a8 = (int8_t*) pf_wh2_[rank];
                const size_t a8_bytes = ((size_t) rows * (size_t) (FF_ / 2) + 255) & ~(size_t) 255;
                float* asc = (float*) ((char*) pf_wh2_[rank] + a8_bytes);
                const int wb = l & 1;
                gl::attn_gate_quant_i8(pf_oacc_[rank], pf_gate_[rank], a8, asc, rows, NH_ / 2, HD_, 0);
                gemm_i8_f16(rank, rows, L.o.nrows, L.o.ncols, pf_wn_[rank][wb] + slab.off_o, a8,
                            wn_sc(rank, wb) + slab.sc_o, asc, i8_groups, pf_out_h_[rank]);
                if (l + 1 < NL_) {
                    // Enqueue layer l+1's dequant on the side stream: it writes slab (l+1)&1 -- freed by layer
                    // l-1's down GEMM -- and runs while this layer's FFN and the following layers proceed.
                    const int nb = (l + 1) & 1;
                    cudaStream_t sdeq = pf_deq_st_[rank];
                    ck(cudaStreamWaitEvent(sdeq, pf_wn_ev_[rank][2], 0), "wn next wait free");
                    wn_dequant_layer(rank, l + 1, pf_wn_[rank][nb], wn_sc(rank, nb), sdeq);
                    ck(cudaEventRecord(pf_wn_ev_[rank][nb], sdeq), "wn next ready ev");
                }
            } else if (f16_pipe) {
                attn_gate_to_f16(pf_oacc_[rank], pf_gate_[rank], pf_xh_[rank], rows, NH_ / 2, HD_, 0);
                __half* wo = async_deq ? pf_wh2_[rank] : pf_wh_[rank];
                if (async_deq) {
                    ck(cudaStreamWaitEvent(0, pf_deq_ev_[rank], 0), "pf wait o");
                    ck(cudaEventRecord(pf_deq_ev_[rank], pf_deq_st_[rank]), "pf deq gu ev");
                } else {
                    dequant_w(rank, L.o, wo, 0);
                }
                gemm_qk_half_f16acc(rank, rows, L.o.nrows, L.o.ncols, pf_xh_[rank], wo, pf_out_h_[rank]);
                if (async_deq) {
                    ck(cudaEventRecord(pf_gemm_ev_[rank], 0), "pf gemm o ev");
                    ck(cudaStreamWaitEvent(pf_deq_st_[rank], pf_gemm_ev_[rank], 0), "pf deq wait o");
                    dequant_w(rank, L.ffn_down, pf_wh2_[rank], pf_deq_st_[rank]);
                }
            } else {
                attn_gate_to_f16(pf_oacc_[rank], pf_gate_[rank], pf_xh_[rank], rows, NH_ / 2, HD_, 0);
                linear_rank(rank, L.o, pf_xh_[rank], pf_o_[rank]);
            }
        }
        if (i8_on) {
            // Bidirectional P2P reduce+norm: both GPUs read pf_out_h_[0/1] concurrently over NVLink without
            // write-back. FFN down writes its partial into pf_act_h_ (= pf_o_, unused until post-loop final norm)
            // so neither rank can overwrite pf_out_h_ while its peer is still reading it.
            __half* pf_act_h[2] = {reinterpret_cast<__half*>(pf_o_[0]), reinterpret_cast<__half*>(pf_o_[1])};
            // Note: on tap layers (where rank 1 writes pf_o_[1] in want_taps) and on the final layer (where
            // post-loop rmsnorm_to writes pf_o_[0/1]), rank 1 must wait until rank 0 finishes reading pf_act_h[1]
            // in norm_add_reduce_rows_f16! Putting a peer_ev_[0] wait on rank 1 whenever !fuse_next closes both
            // hazards cleanly (only 6 times per 52-layer chunk).
            static const bool seq_ar = std::getenv("GL_PF_SEQ_AR") != nullptr;
            if (!seq_ar && peer_ev_[0] && peer_ev_[1]) {
                ck(cudaSetDevice(1), "set device");
                ck(cudaEventRecord(peer_ev_[1], 0), "pf attn ar ev1");
                ck(cudaSetDevice(0), "set device");
                ck(cudaEventRecord(peer_ev_[0], 0), "pf attn ar ev0");
                ck(cudaStreamWaitEvent(0, peer_ev_[1], 0), "pf attn ar wait1");
                norm_add_reduce_rmsnorm_f16(pf_x_[0], pf_out_h_[0], pf_out_h_[1], pf_xh_[0], rows, E_,
                                            layers_[0][l].post_attn, post_eps_, layers_[0][l].ffn_norm, rms_eps_, 0);
                ck(cudaSetDevice(1), "set device");
                ck(cudaStreamWaitEvent(0, peer_ev_[0], 0), "pf attn ar wait0");
                norm_add_reduce_rmsnorm_f16(pf_x_[1], pf_out_h_[1], pf_out_h_[0], pf_xh_[1], rows, E_,
                                            layers_[1][l].post_attn, post_eps_, layers_[1][l].ffn_norm, rms_eps_, 0);
            } else {
                allreduce2_f16(pf_out_h_[0], pf_out_h_[1], (size_t) rows * E_);
                for (int rank = 0; rank < 2; ++rank) {
                    ck(cudaSetDevice(rank), "set device");
                    const LayerDev& L = layers_[rank][l];
                    norm_add_rmsnorm_f16(pf_x_[rank], pf_out_h_[rank], pf_xh_[rank], rows, E_, L.post_attn, post_eps_,
                                         L.ffn_norm, rms_eps_, 0);
                }
            }
            for (int rank = 0; rank < 2; ++rank) {
                ck(cudaSetDevice(rank), "set device");
                const LayerDev& L = layers_[rank][l];
                int8_t* a8 = (int8_t*) pf_wh2_[rank];
                const size_t a8_bytes = ((size_t) rows * (size_t) (FF_ / 2) + 255) & ~(size_t) 255;
                float* asc = (float*) ((char*) pf_wh2_[rank] + a8_bytes);
                const int wb = l & 1;
                // The stacked gate+up weights already sit in the slab, dequantised once per layer by the side
                // stream -- every token tile below reads them in place (no per-tile re-dequant).
                int8_t* wgu = pf_wn_[rank][wb] + slab.off_gu;
                float* wsc_gu = wn_sc(rank, wb) + slab.sc_g;
                gl::quantize_f16_to_i8_row(pf_xh_[rank], rows, E_, i8_groups, a8, asc, 0);
                const int n_ff = FF_ / 2;
                const size_t up_off = ((size_t) n_ff * E_ + 255) & ~(size_t) 255;
                const size_t wh_bytes = (size_t) E_ * (size_t) FF_ * 2;
                // The int32 gate/up outputs live in bounded scratch: token tiles of at most kPfI8Tile rows. Nine
                // thousand tokens' worth would not fit the cu slab beside the int32 outputs.
                const int i8_tile = std::min(rows, kPfI8Tile);
                const size_t need_c = (size_t) i8_tile * n_ff * 4;
                if (need_c <= (size_t) pf_rows() * FF_ * 2 && up_off + need_c <= wh_bytes) {
                    const int32_t alpha = 1, beta = 0;
                    int32_t* cg = reinterpret_cast<int32_t*>(pf_mg_[rank]);
                    int32_t* cu = reinterpret_cast<int32_t*>((char*) pf_wh_[rank] + up_off);
                    for (int r0 = 0; r0 < rows; r0 += i8_tile) {
                        const int tr = std::min(i8_tile, rows - r0);
                        ckb(cublasGemmEx(blas_[rank], CUBLAS_OP_T, CUBLAS_OP_N, n_ff, tr, E_, &alpha, wgu, CUDA_R_8I,
                                         E_, a8 + (size_t) r0 * E_, CUDA_R_8I, E_, &beta, cg, CUDA_R_32I, n_ff,
                                         CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "gemm_i8_ffn_gate");
                        ckb(cublasGemmEx(blas_[rank], CUBLAS_OP_T, CUBLAS_OP_N, n_ff, tr, E_, &alpha,
                                         wgu + (size_t) n_ff * E_, CUDA_R_8I, E_, a8 + (size_t) r0 * E_, CUDA_R_8I,
                                         E_, &beta, cu, CUDA_R_32I, n_ff, CUBLAS_COMPUTE_32I,
                                         CUBLAS_GEMM_DEFAULT_TENSOR_OP), "gemm_i8_ffn_up");
                        // Write quantized int8 directly into pf_wh_ (available since weights moved to pf_wn_) or pf_hh_!
                        // Wait: a8 holds input [rows, E_] which is STILL read by subsequent tiles r0!
                        // So write quantized int8 into pf_hh_[rank] (size rows*n_ff*2 >= rows*n_ff) and asc into pf_mu_/tail!
                        // Wait: let's check: after the loop, down GEMM reads from a8! Can we pass (int8_t*)pf_hh_ directly to down GEMM?!
                        // YES! pf_hh_ is rows * n_ff * 2 bytes, so int8_t* a8_dn = (int8_t*)pf_hh_, float* asc_dn = (float*)((int8_t*)pf_hh_ + ((size_t)rows*n_ff + 255 & ~255))!
                        // Since pf_hh_ has rows * n_ff * 2 >= rows * n_ff + rows * 4 (n_ff = 9984 >> 4!), both a8_dn and asc_dn fit inside pf_hh_ with zero overlap with a8!
                        int8_t* a8_dn = reinterpret_cast<int8_t*>(pf_hh_[rank]);
                        float* asc_dn = reinterpret_cast<float*>(a8_dn + (((size_t) rows * n_ff + 255) & ~(size_t) 255));
                        gl::i8_scale_swiglu_quant_i8(cg, cu, tr, n_ff, asc + r0, wsc_gu, wsc_gu + n_ff,
                                                     a8_dn + (size_t) r0 * n_ff, asc_dn + r0, 0);
                    }
                    int8_t* a8_dn = reinterpret_cast<int8_t*>(pf_hh_[rank]);
                    float* asc_dn = reinterpret_cast<float*>(a8_dn + (((size_t) rows * n_ff + 255) & ~(size_t) 255));
                    gemm_i8_f16(rank, rows, L.ffn_down.nrows, L.ffn_down.ncols, pf_wn_[rank][wb] + slab.off_dn, a8_dn,
                                wn_sc(rank, wb) + slab.sc_d, asc_dn, i8_groups,
                                seq_ar ? pf_out_h_[rank] : pf_act_h[rank]);
                } else {
                    gemm_i8_f16(rank, rows, FF_, E_, wgu, a8, wsc_gu, asc, i8_groups, (__half*) pf_mg_[rank]);
                    swiglu_interleaved_f16((const __half*) pf_mg_[rank], pf_hh_[rank], rows, n_ff, 0);
                    gl::quantize_f16_to_i8_row(pf_hh_[rank], rows, FF_ / 2, i8_groups, a8, asc, 0);
                    gemm_i8_f16(rank, rows, L.ffn_down.nrows, L.ffn_down.ncols, pf_wn_[rank][wb] + slab.off_dn, a8,
                                wn_sc(rank, wb) + slab.sc_d, asc, i8_groups,
                                seq_ar ? pf_out_h_[rank] : pf_act_h[rank]);
                }
                ck(cudaEventRecord(pf_wn_ev_[rank][2], 0), "wn down consumed ev");
            }
            bool is_tap_layer = false;
            if (want_taps && has_draft_) for (int t : d_targets_) if (t == l) is_tap_layer = true;
            const bool fuse_next = (l + 1 < NL_) && !is_tap_layer;
            if (!seq_ar && peer_ev_[0] && peer_ev_[1]) {
                ck(cudaSetDevice(1), "set device");
                ck(cudaEventRecord(peer_ev_[1], 0), "pf ffn ar ev1");
                ck(cudaSetDevice(0), "set device");
                ck(cudaEventRecord(peer_ev_[0], 0), "pf ffn ar ev0");
                if (fuse_next) {
                    ck(cudaStreamWaitEvent(0, peer_ev_[1], 0), "pf ffn ar wait1");
                    norm_add_reduce_rmsnorm_f16(pf_x_[0], pf_act_h[0], pf_act_h[1], pf_xh_[0], rows, E_,
                                                layers_[0][l].post_ffw, post_eps_, layers_[0][l + 1].attn_norm,
                                                rms_eps_, 0);
                    ck(cudaSetDevice(1), "set device");
                    ck(cudaStreamWaitEvent(0, peer_ev_[0], 0), "pf ffn ar wait0");
                    norm_add_reduce_rmsnorm_f16(pf_x_[1], pf_act_h[1], pf_act_h[0], pf_xh_[1], rows, E_,
                                                layers_[1][l].post_ffw, post_eps_, layers_[1][l + 1].attn_norm,
                                                rms_eps_, 0);
                } else {
                    ck(cudaStreamWaitEvent(0, peer_ev_[1], 0), "pf ffn ar wait1");
                    norm_add_reduce_rows_f16(pf_x_[0], pf_act_h[0], pf_act_h[1], rows, E_, layers_[0][l].post_ffw,
                                             post_eps_, 0);
                    ck(cudaEventRecord(peer_ev_[0], 0), "pf ffn ar r0 done");
                    ck(cudaSetDevice(1), "set device");
                    ck(cudaStreamWaitEvent(0, peer_ev_[0], 0), "pf ffn ar wait0");
                    norm_add_reduce_rows_f16(pf_x_[1], pf_act_h[1], pf_act_h[0], rows, E_, layers_[1][l].post_ffw,
                                             post_eps_, 0);
                    // Rank 0 overwrites pf_o_[0] (= pf_act_h[0]) at post-loop rmsnorm_to (l == NL_-1);
                    // ensure rank 1 finishes reading pf_act_h[0] before rank 0 writes pf_o_[0].
                    ck(cudaEventRecord(peer_ev_[1], 0), "pf ffn ar r1 done");
                    ck(cudaSetDevice(0), "set device");
                    ck(cudaStreamWaitEvent(0, peer_ev_[1], 0), "pf ffn ar wait1 done");
                }
            } else {
                allreduce2_f16(pf_out_h_[0], pf_out_h_[1], (size_t) rows * E_);
                for (int rank = 0; rank < 2; ++rank) {
                    ck(cudaSetDevice(rank), "set device");
                    const LayerDev& L = layers_[rank][l];
                    if (fuse_next) {
                        norm_add_rmsnorm_f16(pf_x_[rank], pf_out_h_[rank], pf_xh_[rank], rows, E_, L.post_ffw, post_eps_,
                                             layers_[rank][l + 1].attn_norm, rms_eps_, 0);
                    } else {
                        norm_add_rows_f16(pf_x_[rank], pf_out_h_[rank], rows, E_, L.post_ffw, post_eps_, 0);
                    }
                }
            }
            xh_ready = fuse_next;
        } else if (f16_pipe) {
            allreduce2_f16(pf_out_h_[0], pf_out_h_[1], (size_t) rows * E_);
            for (int rank = 0; rank < 2; ++rank) {
                ck(cudaSetDevice(rank), "set device");
                const LayerDev& L = layers_[rank][l];
                norm_add_rmsnorm_f16(pf_x_[rank], pf_out_h_[rank], pf_xh_[rank], rows, E_, L.post_attn, post_eps_,
                                     L.ffn_norm, rms_eps_, 0);
                __half* wgu = pf_wh_[rank];
                if (async_deq) {
                    ck(cudaStreamWaitEvent(0, pf_deq_ev_[rank], 0), "pf wait gu");
                    ck(cudaEventRecord(pf_deq_ev_[rank], pf_deq_st_[rank]), "pf deq down ev");
                } else {
                    dequant_ffn_gu(rank, L, wgu, 0);
                }
                gemm_qk_half_f16acc(rank, rows, FF_, E_, pf_xh_[rank], wgu, (__half*) pf_mg_[rank]);
                if (async_deq && l + 1 < NL_) {
                    ck(cudaEventRecord(pf_gemm_ev_[rank], 0), "pf gemm gu ev");
                    ck(cudaStreamWaitEvent(pf_deq_st_[rank], pf_gemm_ev_[rank], 0), "pf deq wait gu");
                    dequant_qgkv(rank, layers_[rank][l + 1], pf_wh_[rank], pf_deq_st_[rank]);
                }
                swiglu_interleaved_f16((const __half*) pf_mg_[rank], pf_hh_[rank], rows, FF_ / 2, 0);
                __half* wdn = async_deq ? pf_wh2_[rank] : pf_wh_[rank];
                if (async_deq) {
                    ck(cudaStreamWaitEvent(0, pf_deq_ev_[rank], 0), "pf wait down");
                    if (l + 1 < NL_) ck(cudaEventRecord(pf_deq_ev_[rank], pf_deq_st_[rank]), "pf deq nxt qgkv");
                } else {
                    dequant_w(rank, L.ffn_down, wdn, 0);
                }
                gemm_qk_half_f16acc(rank, rows, L.ffn_down.nrows, L.ffn_down.ncols, pf_hh_[rank], wdn, pf_out_h_[rank]);
                if (async_deq) {
                    ck(cudaEventRecord(pf_gemm_ev_[rank], 0), "pf gemm down ev");
                    ck(cudaStreamWaitEvent(pf_deq_st_[rank], pf_gemm_ev_[rank], 0), "pf deq wait down");
                }
            }
            allreduce2_f16(pf_out_h_[0], pf_out_h_[1], (size_t) rows * E_);
            bool is_tap_layer = false;
            if (want_taps && has_draft_) for (int t : d_targets_) if (t == l) is_tap_layer = true;
            const bool fuse_next = (l + 1 < NL_) && !is_tap_layer;
            for (int rank = 0; rank < 2; ++rank) {
                ck(cudaSetDevice(rank), "set device");
                const LayerDev& L = layers_[rank][l];
                if (fuse_next) {
                    norm_add_rmsnorm_f16(pf_x_[rank], pf_out_h_[rank], pf_xh_[rank], rows, E_, L.post_ffw, post_eps_,
                                         layers_[rank][l + 1].attn_norm, rms_eps_, 0);
                } else {
                    norm_add_rows_f16(pf_x_[rank], pf_out_h_[rank], rows, E_, L.post_ffw, post_eps_, 0);
                }
            }
            xh_ready = fuse_next;
        } else {
            allreduce2(pf_o_[0], pf_o_[1], (size_t) rows * E_);
            for (int rank = 0; rank < 2; ++rank) {
                ck(cudaSetDevice(rank), "set device");
                const LayerDev& L = layers_[rank][l];
                norm_add_rows(pf_x_[rank], pf_o_[rank], rows, E_, L.post_attn, post_eps_, 0);
                rmsnorm_to_f16(pf_x_[rank], pf_xh_[rank], rows, E_, L.ffn_norm, rms_eps_, 0);
                linear_rank(rank, L.ffn_gate, pf_xh_[rank], pf_mg_[rank]);
                linear_rank(rank, L.ffn_up, pf_xh_[rank], pf_mu_[rank]);
                swiglu_to_f16(pf_mg_[rank], pf_mu_[rank], pf_hh_[rank], rows, FF_ / 2, 0);
                linear_rank(rank, L.ffn_down, pf_hh_[rank], pf_o_[rank]);
            }
            allreduce2(pf_o_[0], pf_o_[1], (size_t) rows * E_);
            for (int rank = 0; rank < 2; ++rank) {
                ck(cudaSetDevice(rank), "set device");
                const LayerDev& L = layers_[rank][l];
                norm_add_rows(pf_x_[rank], pf_o_[rank], rows, E_, L.post_ffw, post_eps_, 0);
            }
        }
        if (want_taps && has_draft_) {
            bool tapped = false;
            for (int j = 0; j < (int) d_targets_.size(); ++j) {
                if (d_targets_[j] != l) continue;
                tapped = true;
                static const bool tap_single = std::getenv("GL_PF_TAP_SINGLE") != nullptr;
                static const bool tap_fp16 = std::getenv("GL_PF_TAP_FP16") != nullptr;
                if (!tap_single && !use_f32acc && i8_on && p2p_ && dfc_tp2_[j][0].nv.codes && dfc_tp2_[j][1].nv.codes) {
                    // TP2 parallel tap projection on both GPUs (pf_x_[0] == pf_x_[1] at tap layers): each rank
                    // computes half of the output columns [E/2], rank 1 copies its FP16 half over NVLink to
                    // pf_out_h_[0] + rows*half, and rank 0 accumulates both halves directly into pf_dacc_.
                    // Target model state is completely untouched.
                    const int half = E_ / 2;
                    if (!tap_fp16) {
                        for (int rank = 0; rank < 2; ++rank) {
                            ck(cudaSetDevice(rank), "set device");
                            cast_f32_f16(pf_x_[rank], pf_xh_[rank], rows * E_, 0);
                            int8_t* a8 = (int8_t*) pf_wh2_[rank];
                            const size_t a8_bytes = ((size_t) rows * (size_t) (FF_ / 2) + 255) & ~(size_t) 255;
                            float* asc = (float*) ((char*) pf_wh2_[rank] + a8_bytes);
                            int8_t* w8 = reinterpret_cast<int8_t*>(pf_wh_[rank]);
                            float* wsc = reinterpret_cast<float*>(pf_mg_[rank]);
                            gl::dequant_nvf4_to_i8_row(dfc_tp2_[j][rank].nv, half, E_, w8, wsc, 0);
                            gl::quantize_f16_to_i8_row(pf_xh_[rank], rows, E_, 1, a8, asc, 0);
                            __half* out_dst = (rank == 0) ? pf_out_h_[0] : reinterpret_cast<__half*>(pf_o_[1]);
                            gemm_i8_f16(rank, rows, half, E_, w8, a8, wsc, asc, 1, out_dst);
                        }
                    } else {
                        for (int rank = 0; rank < 2; ++rank) {
                            ck(cudaSetDevice(rank), "set device");
                            cast_f32_f16(pf_x_[rank], pf_xh_[rank], rows * E_, 0);
                            __half* wtmp = pf_wh_[rank];
                            dequant_w(rank, dfc_tp2_[j][rank], wtmp, 0);
                            __half* out_dst = (rank == 0) ? pf_out_h_[0] : reinterpret_cast<__half*>(pf_o_[1]);
                            gemm_qk_half_f16acc(rank, rows, half, E_, pf_xh_[rank], wtmp, out_dst);
                        }
                    }
                    ck(cudaSetDevice(1), "set device");
                    ck(cudaEventRecord(peer_ev_[1], 0), "pf tap ev1");
                    ck(cudaSetDevice(0), "set device");
                    ck(cudaStreamWaitEvent(0, peer_ev_[1], 0), "pf tap wait1");
                    __half* h1_dst = pf_out_h_[0] + (size_t) rows * half;
                    ck(cudaMemcpyPeerAsync(h1_dst, 0, reinterpret_cast<__half*>(pf_o_[1]), 1,
                                           (size_t) rows * half * 2, 0), "pf tap p2p");
                    gl::add_tap_halves_f16_to_f32(pf_dacc_, pf_out_h_[0], h1_dst, rows, half, 0);
                    // Wait for rank 0's P2P read of pf_o_[1] before layer l+1's FFN overwrites pf_o_[1].
                    ck(cudaEventRecord(peer_ev_[0], 0), "pf tap ev0");
                    ck(cudaSetDevice(1), "set device");
                    ck(cudaStreamWaitEvent(0, peer_ev_[0], 0), "pf tap wait0");
                    continue;
                }
                ck(cudaSetDevice(0), "set device");
                cast_f32_f16(pf_x_[0], pf_xh_[0], rows * E_, 0);
                __half* wtmp = async_deq ? pf_wh2_[0] : pf_wh_[0];
                dequant_w(0, dfc_contig_[j], wtmp, 0);
                if (!use_f32acc) {
                    gemm_qk_half_f16acc(0, rows, dfc_contig_[j].nrows, dfc_contig_[j].ncols, pf_xh_[0], wtmp,
                                        pf_out_h_[0]);
                    cast_f16_f32(pf_out_h_[0], pf_fctmp_, rows * dfc_contig_[j].nrows, 0);
                } else {
                    gemm_qk_half(0, rows, dfc_contig_[j].nrows, dfc_contig_[j].ncols, pf_xh_[0], wtmp, pf_fctmp_);
                }
                add_rows(pf_dacc_, pf_fctmp_, rows, E_, 0);
            }
            if (tapped && async_deq) {
                ck(cudaSetDevice(0), "set device");
                ck(cudaEventRecord(pf_gemm_ev_[0], 0), "pf tap gemm ev");
                ck(cudaStreamWaitEvent(pf_deq_st_[0], pf_gemm_ev_[0], 0), "pf deq wait tap");
            }
        }
    }
    for (int rank = 0; rank < 2; ++rank) {
        ck(cudaSetDevice(rank), "set device");
        rmsnorm_to(pf_x_[rank], pf_o_[rank], rows, E_, onorm_[rank], rms_eps_, 0);
    }
    if (last_chunk) {
        if (argmax_out)
            compute_head_argmax(pf_o_[0] + (size_t) (rows - 1) * E_, pf_o_[1] + (size_t) (rows - 1) * E_, 1, *argmax_out);
        else
            compute_head(pf_o_[0] + (size_t) (rows - 1) * E_, pf_o_[1] + (size_t) (rows - 1) * E_, 1, logits_out);
    }
}

void Engine::commit_dacc_prefill(int pos0, int rows) {
    if (!has_draft_ || rows <= 0) return;
    const int kd = d_nkv_ * d_hd_;
    if (rows <= pf_rows() && kd <= QD_ / 2 && (size_t) kd * E_ <= (size_t) E_ * FF_) {
        ck(cudaSetDevice(0), "set device");
        rmsnorm_to_f16(pf_dacc_, pf_xh_[0], rows, E_, d_hidden_norm_, d_eps_, 0);
        const bool interleaved = std::getenv("GL_DFLASH_INTERLEAVED") == nullptr;
        auto deq_dw = [&](const QWeight& w) {
            if (w.ks.q) gl::dequant_q4ks_f16(w.ks, w.nrows, w.ncols, pf_wh_[0], 0);
            else if (w.q6s.ql) gl::dequant_q6s_f16(w.q6s, w.nrows, w.ncols, pf_wh_[0], 0);
            else if (w.q8s.q) gl::dequant_q8s_f16(w.q8s, w.nrows, w.ncols, pf_wh_[0], 0);
            else if (w.iq4s.q) gl::dequant_iq4s_f16(w.iq4s, w.nrows, w.ncols, pf_wh_[0], 0);
            else if (w.nv.codes) gl::dequant_nvf4_f16(w.nv, w.nrows, w.ncols, pf_wh_[0], 0);
            else {
                const size_t nblocks = (size_t) w.nrows * (size_t) w.ncols / (size_t) type_info(w.type).block;
                dequant_matrix_f16(w.data, w.type, nblocks, pf_wh_[0], 0);
            }
        };
        for (int l = 0; l < d_nlayer_; ++l) {
            const DrafLayer& L = dl_[(size_t) l];
            deq_dw(L.k);
            gemm_qk_half(0, rows, kd, E_, pf_xh_[0], pf_wh_[0], pf_q_[0]);
            deq_dw(L.v);
            gemm_qk_half(0, rows, kd, E_, pf_xh_[0], pf_wh_[0], pf_gate_[0]);
            rmsnorm_heads(pf_q_[0], rows, d_nkv_, d_hd_, L.k_norm, 1.0f, d_eps_, 0);
            rope_rows(pf_q_[0], rows, d_nkv_, d_hd_, d_inv_freq_, pos0, 0, interleaved);
            store_ring_rows(d_kv_k_ + (size_t) l * d_cap_ * kd, pf_q_[0], rows, pos0, d_cap_, kd, 0);
            store_ring_rows(d_kv_v_ + (size_t) l * d_cap_ * kd, pf_gate_[0], rows, pos0, d_cap_, kd, 0);
        }
        return;
    }
    for (int off = 0; off < rows; off += kMaxT) {
        const int nr = std::min(kMaxT, rows - off);
        ck(cudaSetDevice(0), "set device");
        ck(cudaMemcpy(d_dacc_, pf_dacc_ + (size_t) off * E_, (size_t) nr * E_ * 4,
                      cudaMemcpyDeviceToDevice), "pf dacc copy");
        drafter_commit(pos0 + off, nr);
    }
}

uint32_t Engine::argmax_row(const float* raw) {
    uint32_t best = 0;
    float bv = -INFINITY;
    for (int i = 0; i < vocab_; ++i) {
        const float v = raw[i] * out_mult_;
        const float sc = softcap_ * std::tanh(v / softcap_);
        if (sc > bv) { bv = sc; best = (uint32_t) i; }
    }
    return best;
}

uint32_t Engine::sample_row(const float* raw, const std::vector<uint32_t>& seq, const Sampling& sp,
                            std::mt19937_64& rng, std::vector<float>& work,
                            const uint32_t* allow_mask, size_t allow_words, bool* found) {
    auto allowed = [&](int i) {
        return !allow_mask ||
               ((size_t) (i >> 5) < allow_words && ((allow_mask[(size_t) (i >> 5)] >> (unsigned) (i & 31)) & 1u) != 0u);
    };
    work.resize(vocab_);
    for (int i = 0; i < vocab_; ++i) {
        const float v = raw[i] * out_mult_;
        work[i] = softcap_ * std::tanh(v / softcap_);
    }
    if (sp.rep != 1.f || sp.freq != 0.f || sp.pres != 0.f) {
        const int n = (int) seq.size();
        const int start = sp.penalty_last_n > 0 ? std::max(0, n - sp.penalty_last_n) : 0;
        std::unordered_map<uint32_t, int> cnt;
        for (int i = start; i < n; ++i) cnt[seq[(size_t) i]]++;
        for (auto& kv : cnt) {
            if (kv.first >= (uint32_t) vocab_) continue;
            float& v = work[kv.first];
            if (sp.rep != 1.f) v = v > 0.f ? v / sp.rep : v * sp.rep;
            if (sp.freq != 0.f) v -= sp.freq * (float) kv.second;
            if (sp.pres != 0.f) v -= sp.pres;
        }
    }
    if (!(sp.temperature > 0.f)) {
        uint32_t best = 0;
        float bv = -INFINITY;
        bool any = false;
        for (int i = 0; i < vocab_; ++i) {
            if (!allowed(i)) continue;
            if (work[i] > bv) { bv = work[i]; best = (uint32_t) i; any = true; }
        }
        if (found) *found = any;
        if (!any) return 0;
        return best;
    }
    const float inv_t = 1.f / sp.temperature;
    for (int i = 0; i < vocab_; ++i) work[i] *= inv_t;
    std::vector<std::pair<float, uint32_t>> v;
    v.reserve((size_t) vocab_);
    for (int i = 0; i < vocab_; ++i)
        if (allowed(i)) v.push_back({work[i], (uint32_t) i});
    if (v.empty()) {
        if (found) *found = false;
        return 0;
    }
    if (found) *found = true;
    std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    const int k = sp.top_k > 0 ? std::min(sp.top_k, (int) v.size()) : (int) v.size();
    const float maxv = v[0].first;
    // min_p on softmax probability: p = exp(x - max)/sum; min_p threshold relative to max prob
    std::vector<float> probs((size_t) k);
    double sum = 0.0;
    for (int i = 0; i < k; ++i) {
        if (sp.min_p > 0.f) {
            const float rel = std::exp(v[i].first - maxv);
            if (rel < sp.min_p) { probs[i] = 0.f; continue; }
        }
        probs[i] = std::exp(v[i].first - maxv);
        sum += probs[i];
    }
    if (sum <= 0.0) { probs.assign((size_t) k, 0.f); probs[0] = 1.f; sum = 1.0; }
    std::vector<int> idx;
    idx.reserve((size_t) k);
    double cum = 0.0;
    if (sp.top_p < 1.f) {
        for (int i = 0; i < k; ++i) {
            if (probs[i] <= 0.f) continue;
            idx.push_back(i);
            cum += probs[i] / sum;
            if (cum >= sp.top_p) break;
        }
        if (idx.empty()) idx.push_back(0);
    } else {
        for (int i = 0; i < k; ++i) if (probs[i] > 0.f) idx.push_back(i);
        if (idx.empty()) idx.push_back(0);
    }
    double total = 0.0;
    for (int i : idx) total += probs[i];
    std::uniform_real_distribution<double> dist(0.0, total);
    double r = dist(rng);
    double acc = 0.0;
    for (int i : idx) {
        acc += probs[i];
        if (r <= acc) return v[i].second;
    }
    return v[idx.back()].second;
}

bool Engine::cache_active() const {
    return cache_opt_.prompt_cache > 0 || cache_opt_.ram_bytes > 0 || cache_opt_.disk_bytes > 0;
}

void Engine::set_cache_options(const CacheOptions& o) {
    cache_opt_ = o;
    if (cache_opt_.disk_enabled() && !cache_opt_.disk_dir.empty()) cache_disk_scan();
    cache_enforce_limits();
}

CacheStats Engine::cache_stats() const {
    CacheStats s = cache_stats_;
    s.parked = 0;
    s.ram_bytes = 0;
    for (const auto& p : cache_entries_) {
        if (p->parked) {
            ++s.parked;
            s.ram_bytes += p->base_bytes();
        }
        s.ram_bytes += p->ckpt_bytes();
    }
    s.disk_conversations = cache_disk_.size();
    s.disk_bytes = cache_disk_bytes_;
    return s;
}

std::string Engine::cache_conv_line() const {
    const CacheStats s = cache_stats();
    char buf[256];
    std::snprintf(buf, sizeof buf,
                  "CONV parked=%zu bytes=%zu retained=%zu evictions=%zu dropped=%zu refused=%zu restored=%zu "
                  "disk_files=%zu disk_bytes=%zu disk_budget=%zu",
                  s.parked, s.ram_bytes, s.retained_bytes, s.evictions, s.dropped, s.refused, s.restored,
                  s.disk_conversations, s.disk_bytes, cache_opt_.disk_bytes);
    return buf;
}

void Engine::clear_conversation_cache() {
    // The live conversation on the device and its checkpoints stay (the cache does not hold those); parked
    // conversations leave. The disk tier (when this engine has one) is emptied by the same command.
    for (auto& p : cache_entries_) {
        if (p->uid != live_uid_) {
            p.reset();
        } else {
            p->parked = false;
            p->full.clear();
            p->live_ring.clear();
            p->live_ids.clear();
            p->live_img.clear();
            p->live_len = 0;
        }
    }
    cache_entries_.erase(std::remove_if(cache_entries_.begin(), cache_entries_.end(),
                                        [](const std::unique_ptr<CacheEntry>& p) { return !p; }),
                         cache_entries_.end());
    cache_disk_clear();
    cache_stats_.evictions = cache_stats_.dropped = cache_stats_.refused = 0;
    cache_enforce_limits();
}

CacheEntry* Engine::cache_entry(uint64_t uid) {
    if (uid == 0) return nullptr;
    for (auto& p : cache_entries_)
        if (p->uid == uid) return p.get();
    return nullptr;
}

CacheEntry* Engine::cache_new_entry() {
    auto e = std::make_unique<CacheEntry>();
    e->uid = cache_next_uid_++;
    e->stamp = ++cache_clock_;
    CacheEntry* raw = e.get();
    cache_entries_.push_back(std::move(e));
    return raw;
}

void Engine::drop_prefix_cache() {
    // A failed or cancelled read leaves the live K/V unknown. Its entry (when not parked) has no base image,
    // so its checkpoints cannot be restored later: drop it, but leave parked conversations alone.
    if (live_uid_ != 0) {
        CacheEntry* e = cache_entry(live_uid_);
        if (e && !e->parked) {
            const uint64_t uid = live_uid_;
            cache_entries_.erase(std::remove_if(cache_entries_.begin(), cache_entries_.end(),
                                                [uid](const std::unique_ptr<CacheEntry>& p) { return p->uid == uid; }),
                                 cache_entries_.end());
        }
    }
    cache_ids_.clear();
    cache_img_.clear();
    cache_len_ = 0;
    cache_draft_ = false;
    live_uid_ = 0;
}

size_t Engine::live_prefix_reuse(const std::vector<uint32_t>& prompt, const std::vector<uint64_t>* img_fp,
                                 size_t* match_out) const {
    const size_t kSlidingKeep = (size_t) pf_rows() + 64;
    size_t match = 0;
    if (cache_len_ > 0 && !cache_ids_.empty()) {
        const size_t lim = std::min(cache_len_, prompt.size());
        while (match < lim) {
            if (prompt[match] != cache_ids_[match]) break;
            const uint64_t a = (img_fp && match < img_fp->size()) ? (*img_fp)[match] : 0;
            const uint64_t b = match < cache_img_.size() ? cache_img_[match] : 0;
            if (a != b) break;
            ++match;
        }
    }
    size_t reuse = 0;
    if (match > 0 && (match == cache_len_ || cache_len_ - match <= kSlidingKeep)) {
        reuse = std::min(match, prompt.size() - 1);   // the last prompt token is always run for its logits
        if (reuse < cache_len_ && cache_len_ - reuse > kSlidingKeep) reuse = 0;
    }
    if (match_out) *match_out = match;
    return reuse;
}

void Engine::cache_save_ring(int64_t pos, HostKv& out) {
    out.k.assign((size_t) 2 * NL_, {});
    out.v.assign((size_t) 2 * NL_, {});
    const int w = (int) std::min<int64_t>(std::max<int64_t>(pos, 0), 2048);
    if (w <= 0) return;
    for (int d = 0; d < 2; ++d) {
        ck(cudaSetDevice(d), "set device");
        ck(cudaDeviceSynchronize(), "sync before ring snapshot");
        for (int l = 0; l < NL_; ++l) {
            if (!sliding_[l]) continue;
            const int cap = kv_cap_[l];
            const int64_t start = pos - w;
            const int first = (int) (((start % cap) + cap) % cap);
            const int run = std::min(w, cap - first);
            const size_t idx = (size_t) d * NL_ + l;
            out.k[idx].resize((size_t) w * sizeof(KvQ8));
            out.v[idx].resize((size_t) w * sizeof(KvQ8));
            ck(cudaMemcpy(out.k[idx].data(), kv_k_[d][l] + (size_t) first, (size_t) run * sizeof(KvQ8),
                          cudaMemcpyDeviceToHost), "ring k snapshot");
            if (run < w)
                ck(cudaMemcpy(out.k[idx].data() + (size_t) run * sizeof(KvQ8), kv_k_[d][l],
                              (size_t) (w - run) * sizeof(KvQ8), cudaMemcpyDeviceToHost), "ring k snapshot 2");
            ck(cudaMemcpy(out.v[idx].data(), kv_v_[d][l] + (size_t) first, (size_t) run * sizeof(KvQ8),
                          cudaMemcpyDeviceToHost), "ring v snapshot");
            if (run < w)
                ck(cudaMemcpy(out.v[idx].data() + (size_t) run * sizeof(KvQ8), kv_v_[d][l],
                              (size_t) (w - run) * sizeof(KvQ8), cudaMemcpyDeviceToHost), "ring v snapshot 2");
        }
    }
}

void Engine::cache_restore_ring(int64_t pos, const HostKv& in) {
    const int w = (int) std::min<int64_t>(std::max<int64_t>(pos, 0), 2048);
    if (w <= 0) return;
    for (int d = 0; d < 2; ++d) {
        ck(cudaSetDevice(d), "set device");
        for (int l = 0; l < NL_; ++l) {
            if (!sliding_[l]) continue;
            const size_t idx = (size_t) d * NL_ + l;
            const size_t need = (size_t) w * sizeof(KvQ8);
            if (idx >= in.k.size() || in.k[idx].size() < need || in.v[idx].size() < need)
                throw std::runtime_error("conversation cache: checkpoint ring is short");
            const int cap = kv_cap_[l];
            const int64_t start = pos - w;
            const int first = (int) (((start % cap) + cap) % cap);
            const int run = std::min(w, cap - first);
            ck(cudaMemcpy(kv_k_[d][l] + (size_t) first, in.k[idx].data(), (size_t) run * sizeof(KvQ8),
                          cudaMemcpyHostToDevice), "ring k restore");
            if (run < w)
                ck(cudaMemcpy(kv_k_[d][l], in.k[idx].data() + (size_t) run * sizeof(KvQ8),
                              (size_t) (w - run) * sizeof(KvQ8), cudaMemcpyHostToDevice), "ring k restore 2");
            ck(cudaMemcpy(kv_v_[d][l] + (size_t) first, in.v[idx].data(), (size_t) run * sizeof(KvQ8),
                          cudaMemcpyHostToDevice), "ring v restore");
            if (run < w)
                ck(cudaMemcpy(kv_v_[d][l], in.v[idx].data() + (size_t) run * sizeof(KvQ8),
                              (size_t) (w - run) * sizeof(KvQ8), cudaMemcpyHostToDevice), "ring v restore 2");
        }
    }
}

void Engine::cache_save_full(int64_t len, HostKv& out) {
    out.k.assign((size_t) 2 * NL_, {});
    out.v.assign((size_t) 2 * NL_, {});
    if (len <= 0) return;
    for (int d = 0; d < 2; ++d) {
        ck(cudaSetDevice(d), "set device");
        ck(cudaDeviceSynchronize(), "sync before full snapshot");
        for (int l = 0; l < NL_; ++l) {
            if (sliding_[l]) continue;
            const size_t idx = (size_t) d * NL_ + l;
            out.k[idx].resize((size_t) len * sizeof(KvQ8));
            out.v[idx].resize((size_t) len * sizeof(KvQ8));
            ck(cudaMemcpy(out.k[idx].data(), kv_k_[d][l], (size_t) len * sizeof(KvQ8), cudaMemcpyDeviceToHost),
               "full k snapshot");
            ck(cudaMemcpy(out.v[idx].data(), kv_v_[d][l], (size_t) len * sizeof(KvQ8), cudaMemcpyDeviceToHost),
               "full v snapshot");
        }
    }
}

void Engine::cache_restore_full(int64_t len, const HostKv& in) {
    if (len <= 0) return;
    for (int d = 0; d < 2; ++d) {
        ck(cudaSetDevice(d), "set device");
        for (int l = 0; l < NL_; ++l) {
            if (sliding_[l]) continue;
            const size_t idx = (size_t) d * NL_ + l;
            const size_t need = (size_t) len * sizeof(KvQ8);
            if (idx >= in.k.size() || in.k[idx].size() < need || in.v[idx].size() < need)
                throw std::runtime_error("conversation cache: base image is short");
            ck(cudaMemcpy(kv_k_[d][l], in.k[idx].data(), need, cudaMemcpyHostToDevice), "full k restore");
            ck(cudaMemcpy(kv_v_[d][l], in.v[idx].data(), need, cudaMemcpyHostToDevice), "full v restore");
        }
    }
}

uint64_t Engine::cache_geom_hash() const {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](uint64_t v) {
        h ^= v;
        h *= 1099511628211ull;
    };
    mix((uint64_t) NL_);
    mix((uint64_t) E_);
    mix((uint64_t) NH_);
    mix((uint64_t) NKV_);
    mix((uint64_t) HD_);
    mix((uint64_t) FF_);
    mix((uint64_t) ctx_);
    for (int l = 0; l < NL_; ++l) mix((uint64_t) (sliding_[l] ? 1 : 0));
    return h;
}

void Engine::cache_disk_evict_to(size_t incoming) {
    while (!cache_disk_.empty() &&
           (cache_opt_.disk_bytes == 0 || cache_disk_bytes_ + incoming > cache_opt_.disk_bytes)) {
        size_t victim = 0;
        for (size_t i = 1; i < cache_disk_.size(); ++i)
            if (cache_disk_[i].stamp < cache_disk_[victim].stamp) victim = i;
        std::error_code ec;
        std::filesystem::remove(cache_disk_[victim].path, ec);
        cache_disk_bytes_ -= std::min(cache_disk_bytes_, cache_disk_[victim].file_bytes);
        cache_disk_.erase(cache_disk_.begin() + (std::ptrdiff_t) victim);
    }
}

void Engine::cache_disk_clear() {
    for (const auto& d : cache_disk_) {
        std::error_code ec;
        std::filesystem::remove(d.path, ec);
    }
    cache_disk_.clear();
    cache_disk_bytes_ = 0;
}

void Engine::cache_disk_scan() {
    cache_disk_.clear();
    cache_disk_bytes_ = 0;
    cache_disk_ready_ = true;
    if (!cache_opt_.disk_enabled() || cache_opt_.disk_dir.empty()) return;
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::create_directories(cache_opt_.disk_dir, ec);
    if (ec) {
        std::fprintf(stderr, "glimmer-tp2: conversation cache dir %s: %s\n", cache_opt_.disk_dir.c_str(),
                     ec.message().c_str());
        return;
    }
    const uint64_t geom = cache_geom_hash();
    for (const auto& ent : fs::directory_iterator(cache_opt_.disk_dir, ec)) {
        if (ec) break;
        if (!ent.is_regular_file(ec) || ent.path().extension() != ".glc") continue;
        std::ifstream f(ent.path(), std::ios::binary);
        if (!f) continue;
        char magic[8];
        uint32_t version = 0, nl = 0, nckpt = 0;
        uint64_t file_geom = 0, stamp = 0, live_len = 0;
        DiskEntry de;
        bool ok = (bool) f.read(magic, 8) && std::memcmp(magic, kDiskMagic, 8) == 0 && disk_rd(f, version) &&
                  version == kDiskVersion && disk_rd(f, nl) && nl == (uint32_t) NL_ && disk_rd(f, file_geom) &&
                  file_geom == geom && disk_rd(f, stamp) && disk_rd(f, live_len) && disk_rd_vec32(f, de.live_ids) &&
                  disk_rd_vec64(f, de.live_img) && live_len == de.live_ids.size() && live_len == de.live_img.size() &&
                  disk_rd(f, nckpt) && nckpt < 4096;
        if (ok) {
            de.live_len = (size_t) live_len;
            de.ckpts.resize(nckpt);
            for (uint32_t i = 0; i < nckpt && ok; ++i) {
                uint32_t kind = 0;
                uint64_t cstamp = 0;
                ok = disk_rd(f, kind) && disk_rd(f, cstamp) && disk_rd_vec32(f, de.ckpts[i].ids) &&
                     disk_rd_vec64(f, de.ckpts[i].img);
                de.ckpts[i].kind = (int) kind;
                de.ckpts[i].stamp = cstamp;
            }
        }
        if (!ok) continue;
        de.path = ent.path().string();
        de.file_bytes = (size_t) ent.file_size(ec);
        de.stamp = stamp;
        cache_disk_bytes_ += de.file_bytes;
        cache_disk_.push_back(std::move(de));
    }
    if (cache_opt_.disk_bytes > 0) cache_disk_evict_to(0);
}

bool Engine::cache_disk_write(const CacheEntry& e) {
    if (!cache_opt_.disk_enabled() || cache_opt_.disk_dir.empty() || !e.parked) return false;
    if (cache_opt_.disk_min_tokens > 0 && (int) e.live_len < cache_opt_.disk_min_tokens) return false;
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::create_directories(cache_opt_.disk_dir, ec);
    if (ec) return false;
    const uint64_t now = (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count();
    const fs::path path = fs::path(cache_opt_.disk_dir) /
                          ("glc-" + std::to_string(now) + "-" + std::to_string(cache_disk_seq_++) + ".glc");
    const fs::path tmp = path.string() + ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) return false;
        f.write(kDiskMagic, 8);
        disk_wr(f, kDiskVersion);
        disk_wr(f, (uint32_t) NL_);
        disk_wr(f, cache_geom_hash());
        disk_wr(f, e.stamp);
        disk_wr(f, (uint64_t) e.live_ids.size());
        disk_wr_vec32(f, e.live_ids);
        disk_wr_vec64(f, e.live_img);
        disk_wr(f, (uint32_t) e.ckpts.size());
        for (const auto& c : e.ckpts) {
            disk_wr(f, (uint32_t) c.kind);
            disk_wr(f, c.stamp);
            disk_wr_vec32(f, c.ids);
            disk_wr_vec64(f, c.img);
        }
        disk_wr_kv(f, e.live_ring);
        disk_wr_kv(f, e.full);
        for (const auto& c : e.ckpts) disk_wr_kv(f, c.ring);
        f.flush();
        if (!f.good()) {
            f.close();
            fs::remove(tmp, ec);
            return false;
        }
    }
    const size_t size = (size_t) fs::file_size(tmp, ec);
    if (ec || (cache_opt_.disk_bytes > 0 && size > cache_opt_.disk_bytes)) {
        fs::remove(tmp, ec);
        return false;
    }
    cache_disk_evict_to(size);
    fs::rename(tmp, path, ec);
    if (ec) {
        fs::remove(tmp, ec);
        return false;
    }
    DiskEntry de;
    de.path = path.string();
    de.file_bytes = size;
    de.live_ids = e.live_ids;
    de.live_img = e.live_img;
    de.live_len = e.live_ids.size();
    de.stamp = e.stamp;
    de.ckpts.resize(e.ckpts.size());
    for (size_t i = 0; i < e.ckpts.size(); ++i) {
        de.ckpts[i].ids = e.ckpts[i].ids;
        de.ckpts[i].img = e.ckpts[i].img;
        de.ckpts[i].kind = e.ckpts[i].kind;
        de.ckpts[i].stamp = e.ckpts[i].stamp;
    }
    cache_disk_bytes_ += size;
    cache_disk_.push_back(std::move(de));
    if (std::getenv("GL_TRACE_CACHE") != nullptr)
        std::fprintf(stderr, "glimmer-tp2: cache spill %zu tokens, %zu bytes -> %s\n", e.live_ids.size(), size,
                     path.string().c_str());
    return true;
}

bool Engine::cache_disk_load(size_t index, CacheEntry*& out) {
    if (index >= cache_disk_.size()) return false;
    DiskEntry de = std::move(cache_disk_[index]);
    cache_disk_.erase(cache_disk_.begin() + (std::ptrdiff_t) index);
    cache_disk_bytes_ -= std::min(cache_disk_bytes_, de.file_bytes);
    std::error_code ec;
    auto fail = [&]() {
        std::filesystem::remove(de.path, ec);
        return false;
    };
    std::ifstream f(de.path, std::ios::binary);
    if (!f) return fail();
    char magic[8];
    uint32_t version = 0, nl = 0, nckpt = 0;
    uint64_t geom = 0, stamp = 0, live_len = 0;
    std::vector<uint32_t> live_ids;
    std::vector<uint64_t> live_img;
    bool ok = (bool) f.read(magic, 8) && std::memcmp(magic, kDiskMagic, 8) == 0 && disk_rd(f, version) &&
              version == kDiskVersion && disk_rd(f, nl) && nl == (uint32_t) NL_ && disk_rd(f, geom) &&
              geom == cache_geom_hash() && disk_rd(f, stamp) && disk_rd(f, live_len) && disk_rd_vec32(f, live_ids) &&
              disk_rd_vec64(f, live_img) && live_len == live_ids.size() && live_len == live_img.size() &&
              disk_rd(f, nckpt) && nckpt < 4096;
    std::vector<CacheCheckpoint> ckpts;
    if (ok) {
        ckpts.resize(nckpt);
        for (uint32_t i = 0; i < nckpt && ok; ++i) {
            uint32_t kind = 0;
            uint64_t cstamp = 0;
            ok = disk_rd(f, kind) && disk_rd(f, cstamp) && disk_rd_vec32(f, ckpts[i].ids) &&
                 disk_rd_vec64(f, ckpts[i].img);
            ckpts[i].kind = (int) kind;
            ckpts[i].stamp = cstamp;
        }
    }
    HostKv live_ring, full;
    if (ok) ok = disk_rd_kv(f, live_ring) && disk_rd_kv(f, full);
    for (uint32_t i = 0; i < nckpt && ok; ++i) ok = disk_rd_kv(f, ckpts[i].ring);
    if (!ok) return fail();
    auto e = std::make_unique<CacheEntry>();
    e->uid = cache_next_uid_++;
    e->parked = true;
    e->stamp = stamp ? stamp : ++cache_clock_;
    e->live_len = (size_t) live_len;
    e->live_ids = std::move(live_ids);
    e->live_img = std::move(live_img);
    e->live_ring = std::move(live_ring);
    e->full = std::move(full);
    e->ckpts = std::move(ckpts);
    CacheEntry* raw = e.get();
    cache_entries_.push_back(std::move(e));
    std::filesystem::remove(de.path, ec);
    out = raw;
    if (std::getenv("GL_TRACE_CACHE") != nullptr)
        std::fprintf(stderr, "glimmer-tp2: cache loaded %zu tokens from %s\n", raw->live_ids.size(), de.path.c_str());
    return true;
}

void Engine::cache_prune_entry(CacheEntry& e) {
    if (cache_opt_.prompt_cache <= 0) {
        e.ckpts.clear();
        return;
    }
    std::vector<CacheCheckpoint> all = std::move(e.ckpts);
    e.ckpts.clear();
    if (all.empty()) return;
    std::stable_sort(all.begin(), all.end(), [](const CacheCheckpoint& a, const CacheCheckpoint& b) {
        return a.ids.size() < b.ids.size();
    });
    std::vector<CacheCheckpoint> roots, turns, strides;
    for (auto& c : all) {
        if (c.kind == 1) roots.push_back(std::move(c));
        else if (c.kind == 2) strides.push_back(std::move(c));
        else turns.push_back(std::move(c));
    }
    const size_t max_n = (size_t) cache_opt_.prompt_cache;
    std::vector<CacheCheckpoint> keep;
    if (!roots.empty()) keep.push_back(std::move(roots.back()));
    size_t room = max_n > keep.size() ? max_n - keep.size() : 0;
    const size_t take_turns = std::min<size_t>({room, (size_t) 2, turns.size()});
    if (take_turns) {
        for (size_t i = turns.size() - take_turns; i < turns.size(); ++i) keep.push_back(std::move(turns[i]));
        room -= take_turns;
    }
    const size_t take_strides = std::min<size_t>({room, (size_t) 4, strides.size()});
    if (take_strides) {
        for (size_t i = strides.size() - take_strides; i < strides.size(); ++i) keep.push_back(std::move(strides[i]));
    }
    std::sort(keep.begin(), keep.end(), [](const CacheCheckpoint& a, const CacheCheckpoint& b) {
        return a.ids.size() < b.ids.size();
    });
    e.ckpts = std::move(keep);
}

void Engine::cache_enforce_limits() {
    // Entries that are neither parked nor live have no base image, so their checkpoints can never be restored.
    cache_entries_.erase(std::remove_if(cache_entries_.begin(), cache_entries_.end(),
                                        [&](const std::unique_ptr<CacheEntry>& p) {
                                            return !p->parked && p->uid != live_uid_;
                                        }),
                         cache_entries_.end());

    const size_t ck_cap = cache_opt_.prompt_cache > 0 ? cache_opt_.checkpoint_bytes : 0;
    size_t ck_total = 0;
    for (auto& p : cache_entries_) ck_total += p->ckpt_bytes();
    while (ck_total > ck_cap) {
        CacheEntry* victim = nullptr;
        size_t vi = 0;
        int best_prio = 3;
        uint64_t oldest = 0;
        for (auto& p : cache_entries_) {
            for (size_t i = 0; i < p->ckpts.size(); ++i) {
                const auto& c = p->ckpts[i];
                const int prio = c.kind == 2 ? 0 : (c.kind == 0 ? 1 : 2);
                if (!victim || prio < best_prio || (prio == best_prio && c.stamp < oldest)) {
                    victim = p.get();
                    vi = i;
                    best_prio = prio;
                    oldest = c.stamp;
                }
            }
        }
        if (!victim) break;
        ck_total -= victim->ckpts[vi].bytes();
        victim->ckpts.erase(victim->ckpts.begin() + (std::ptrdiff_t) vi);
    }

    const bool tiered = cache_opt_.ram_bytes > 0;
    const size_t max_parked = tiered ? std::max<size_t>(cache_opt_.slots, 1) : 1;
    for (;;) {
        size_t count = 0, bytes = 0;
        for (auto& p : cache_entries_) {
            if (!p->parked) continue;
            ++count;
            bytes += p->base_bytes();
        }
        if (count <= max_parked && (!tiered || bytes <= cache_opt_.ram_bytes)) break;
        CacheEntry* victim = nullptr;
        for (auto& p : cache_entries_) {
            if (!p->parked || p->uid == live_uid_) continue;
            if (!victim || p->stamp < victim->stamp) victim = p.get();
        }
        if (!victim) break;
        const uint64_t uid = victim->uid;
        const bool spilled = cache_opt_.disk_enabled() && cache_disk_write(*victim);
        cache_entries_.erase(std::remove_if(cache_entries_.begin(), cache_entries_.end(),
                                            [uid](const std::unique_ptr<CacheEntry>& p) { return p->uid == uid; }),
                             cache_entries_.end());
        ++cache_stats_.evictions;
        if (!spilled) ++cache_stats_.dropped;
    }
}

void Engine::cache_park_live() {
    if (cache_len_ == 0) return;
    if (cache_opt_.min_tokens > 0 && (int) cache_len_ < cache_opt_.min_tokens) return;
    CacheEntry* e = cache_entry(live_uid_);
    if (!e) {
        e = cache_new_entry();
        live_uid_ = e->uid;
    }
    e->live_ids = cache_ids_;
    e->live_img = cache_img_;
    e->live_len = cache_len_;
    cache_save_full((int64_t) cache_len_, e->full);
    cache_save_ring((int64_t) cache_len_, e->live_ring);
    e->parked = true;
    e->stamp = ++cache_clock_;
}

void Engine::cache_finish(std::vector<CacheCheckpoint>& news) {
    if (!cache_active()) return;
    CacheEntry* e = cache_entry(live_uid_);
    if (!e) {
        e = cache_new_entry();
        live_uid_ = e->uid;
    }
    for (auto& n : news) {
        bool found = false;
        for (const auto& c : e->ckpts) {
            if (c.ids.size() == n.ids.size() && c.ids == n.ids && c.img == n.img) {
                found = true;
                break;
            }
        }
        if (!found) e->ckpts.push_back(std::move(n));
    }
    cache_prune_entry(*e);
    cache_enforce_limits();
}

void Engine::cache_prepare(const std::vector<uint32_t>& prompt, const std::vector<uint64_t>* img_fp,
                           size_t live_reuse, size_t live_match) {
    if (!cache_active()) return;
    auto prefix_matches = [&](const std::vector<uint32_t>& ids, const std::vector<uint64_t>& img) -> size_t {
        const size_t n = ids.size();
        if (n == 0 || n >= prompt.size()) return 0;
        for (size_t i = 0; i < n; ++i) {
            if (ids[i] != prompt[i]) return 0;
            const uint64_t a = (img_fp && i < img_fp->size()) ? (*img_fp)[i] : 0;
            const uint64_t b = i < img.size() ? img[i] : 0;
            if (a != b) return 0;
        }
        return n;
    };

    CacheEntry* target = nullptr;
    int target_ckpt = -1;
    bool target_live = false;
    size_t best_pos = 0;
    for (auto& up : cache_entries_) {
        CacheEntry& e = *up;
        const bool is_live = (e.uid == live_uid_);
        if (e.parked && !is_live && e.live_len > 0) {
            const size_t p = prefix_matches(e.live_ids, e.live_img);
            if (p > best_pos) {
                best_pos = p;
                target = &e;
                target_ckpt = -1;
                target_live = true;
            }
        }
        if (e.parked || is_live) {
            for (int ci = 0; ci < (int) e.ckpts.size(); ++ci) {
                const auto& c = e.ckpts[(size_t) ci];
                if (c.ids.size() >= prompt.size()) continue;
                const size_t p = prefix_matches(c.ids, c.img);
                if (p > best_pos) {
                    best_pos = p;
                    target = &e;
                    target_ckpt = ci;
                    target_live = false;
                }
            }
        }
    }

    // The disk tier: its metadata index is matched the same way; the deepest match is loaded into RAM (moving the
    // file back into the cache) before the restore below. A RAM match at least as deep wins without touching disk.
    if (cache_opt_.disk_enabled()) {
        size_t disk_best = 0, disk_index = 0;
        bool disk_live = false;
        int disk_ckpt = -1;
        for (size_t di = 0; di < cache_disk_.size(); ++di) {
            const DiskEntry& de = cache_disk_[di];
            if (de.live_len > 0) {
                const size_t p = prefix_matches(de.live_ids, de.live_img);
                if (p > disk_best) {
                    disk_best = p;
                    disk_index = di;
                    disk_live = true;
                    disk_ckpt = -1;
                }
            }
            for (int ci = 0; ci < (int) de.ckpts.size(); ++ci) {
                const auto& c = de.ckpts[(size_t) ci];
                if (c.ids.size() >= prompt.size()) continue;
                const size_t p = prefix_matches(c.ids, c.img);
                if (p > disk_best) {
                    disk_best = p;
                    disk_index = di;
                    disk_live = false;
                    disk_ckpt = ci;
                }
            }
        }
        if (disk_best > live_reuse && disk_best > best_pos) {
            CacheEntry* loaded = nullptr;
            if (cache_disk_load(disk_index, loaded)) {
                target = loaded;
                target_live = disk_live;
                target_ckpt = disk_ckpt;
                best_pos = disk_best;
                if (std::getenv("GL_TRACE_CACHE") != nullptr)
                    std::fprintf(stderr, "glimmer-tp2: cache disk match pos=%zu live=%d ckpt=%d\n", disk_best,
                                 (int) disk_live, disk_ckpt);
            }
        }
    }

    bool restored = false;
    if (target && best_pos > live_reuse) {
        const uint64_t old_live = live_uid_;
        if (cache_len_ > 0) cache_park_live();
        CacheEntry* t = cache_entry(target->uid);
        if (t && t->parked) {
            const HostKv* ring = nullptr;
            std::vector<uint32_t> ids;
            std::vector<uint64_t> img;
            if (target_live) {
                ring = &t->live_ring;
                ids = t->live_ids;
                img = t->live_img;
            } else if (target_ckpt >= 0 && target_ckpt < (int) t->ckpts.size()) {
                ring = &t->ckpts[(size_t) target_ckpt].ring;
                ids = t->ckpts[(size_t) target_ckpt].ids;
                img = t->ckpts[(size_t) target_ckpt].img;
            }
            if (ring && !ids.empty() && ids.size() < prompt.size()) {
                const size_t pos = ids.size();
                // A checkpoint earlier than the entry's own live end is a fork: keep the parked branch and give
                // the new branch its own entry. A restore of the exact live end reuses the entry itself.
                const bool fork = t->live_len > pos;
                CacheEntry* ne = nullptr;
                if (fork) {
                    ne = cache_new_entry();
                    for (const auto& c : t->ckpts)
                        if (c.ids.size() <= pos) ne->ckpts.push_back(c);
                    cache_prune_entry(*ne);
                }
                cache_restore_full((int64_t) pos, t->full);
                cache_restore_ring((int64_t) pos, *ring);
                cache_ids_ = std::move(ids);
                cache_img_ = std::move(img);
                cache_len_ = pos;
                cache_draft_ = false;
                if (fork) {
                    live_uid_ = ne->uid;
                } else {
                    live_uid_ = t->uid;
                    t->parked = false;
                    t->full.clear();
                    t->live_ring.clear();
                    t->live_ids.clear();
                    t->live_img.clear();
                    t->live_len = 0;
                    t->ckpts.erase(std::remove_if(t->ckpts.begin(), t->ckpts.end(),
                                                  [pos](const CacheCheckpoint& c) { return c.ids.size() > pos; }),
                                   t->ckpts.end());
                }
                if (std::getenv("GL_TRACE_CACHE") != nullptr)
                    std::fprintf(stderr, "glimmer-tp2: cache restore pos=%zu fork=%d live_reuse=%zu live_match=%zu\n",
                                 pos, (int) fork, live_reuse, live_match);
                ++cache_stats_.restored;
                restored = true;
            }
        }
        if (!restored) {
            // Restoring could not be done (e.g., the outgoing conversation was below --conversation-cache-min-tokens):
            // if the live state is still on the device, keep using it; otherwise start afresh.
            if (live_uid_ != 0 && cache_len_ > 0) {
                CacheEntry* le = cache_entry(live_uid_);
                if (le && le->parked && live_uid_ == old_live) {
                    le->parked = false;
                    le->full.clear();
                    le->live_ring.clear();
                    le->live_ids.clear();
                    le->live_img.clear();
                    le->live_len = 0;
                }
            }
        }
    }

    if (!restored) {
        const bool old_live = cache_len_ > 0;
        const bool full_cover = old_live && live_match == cache_len_;
        if (!old_live) {
            if (live_uid_ != 0) {
                CacheEntry* e = cache_entry(live_uid_);
                if (!e || !e->parked) {
                    const uint64_t uid = live_uid_;
                    cache_entries_.erase(std::remove_if(cache_entries_.begin(), cache_entries_.end(),
                                                        [uid](const std::unique_ptr<CacheEntry>& p) {
                                                            return p->uid == uid;
                                                        }),
                                         cache_entries_.end());
                }
                live_uid_ = 0;
            }
        } else if (!full_cover || live_reuse == 0) {
            // This prompt overwrites part of the live conversation (a fork, an edit, another conversation sharing a
            // prefix, or one the sliding ring can no longer continue). Park that conversation first, then make a
            // new cache entry the branch this request continues; with `live_reuse > 0` the device's shared prefix
            // stays as this branch's starting K/V.
            CacheEntry* old = cache_entry(live_uid_);
            cache_park_live();
            CacheEntry* old_parked = old;
            if (live_reuse == 0) {
                cache_ids_.clear();
                cache_img_.clear();
                cache_len_ = 0;
                cache_draft_ = false;
            }
            live_uid_ = 0;
            CacheEntry* ne = cache_new_entry();
            live_uid_ = ne->uid;
            if (old_parked && old_parked->parked) {
                for (const auto& c : old_parked->ckpts)
                    if (c.ids.size() <= live_match) ne->ckpts.push_back(c);
                cache_prune_entry(*ne);
            }
        } else {
            // Full cover: the live conversation goes on; drop any checkpoint beyond the shared prefix.
            if (CacheEntry* e = cache_entry(live_uid_)) {
                e->ckpts.erase(std::remove_if(e->ckpts.begin(), e->ckpts.end(),
                                              [live_match](const CacheCheckpoint& c) {
                                                  return c.ids.size() > live_match;
                                              }),
                               e->ckpts.end());
            }
        }
    }

    // The live conversation needs an entry to carry its checkpoints.
    if (live_uid_ == 0 || !cache_entry(live_uid_)) {
        CacheEntry* e = cache_new_entry();
        live_uid_ = e->uid;
    }
    cache_enforce_limits();
}

GenOut Engine::generate(const std::vector<uint32_t>& prompt, const std::vector<int>& img_row_of_pos,
                        const std::vector<float>& img_emb, int max_new, const Sampling& samp,
                        const std::function<bool(uint32_t)>& emit, std::atomic<bool>* cancel,
                        basalt::program::grammar::Guard* grammar, const std::vector<uint64_t>* img_fp,
                        const std::function<void(long long)>& on_reused) {
    GenOut out;
    out.prompt_tokens = (long long) prompt.size();
    // If this request stops before its prompt is fully read, the K/V would be half the old conversation and half
    // this one: drop it, so the next request reads its whole prompt again instead of continuing a torn state.
    struct PrefixGuard {
        Engine* e;
        bool keep = false;
        ~PrefixGuard() {
            if (!keep) e->drop_prefix_cache();
        }
    } prefix_guard{this};
    std::vector<uint32_t> seq = prompt;
    const bool has_pen = (samp.rep != 1.f || samp.freq != 0.f || samp.pres != 0.f);
    const bool grammar_on = grammar != nullptr && grammar->on();
    const bool greedy_pure = !(samp.temperature > 0.f) && !has_pen && !grammar_on;
    const bool fast_cand = (samp.temperature > 0.f) && !has_pen && !(samp.top_k > 256) && !grammar_on;
    // Prefix reuse: the server sends the whole prompt every turn. The previous request's K/V may still be on the
    // device, and the conversation cache keeps the K/V of earlier conversations and their checkpoints; the deepest
    // matching source is restored here (parking the outgoing conversation first if it must move out of VRAM).
    size_t live_match = 0;
    const size_t live_reuse = live_prefix_reuse(prompt, img_fp, &live_match);
    if (cache_active()) cache_prepare(prompt, img_fp, live_reuse, live_match);
    // Recompute from the state now on the device: the live conversation, or the restored cache image.
    const size_t kSlidingKeep = (size_t) pf_rows() + 64;
    size_t match = 0;
    const size_t reuse = live_prefix_reuse(prompt, img_fp, &match);
    const bool from_cache = reuse > 0;
    bool use_draft = has_draft_ && spec_ > 0 && (greedy_pure || fast_cand) && !grammar_on;
    size_t p = reuse;
    // The drafter's ring holds a 2048-token window. Its first draft at the prompt's end reaches back to
    // `lo = prompt - window + 1`; keys before `reuse` are the cached ones (from `reuse` on the suffix is read
    // again). When the drafter's cached keys are not known to cover [lo, reuse), read again from `lo` (target
    // K/V before it is still reused) so its window is rebuilt too; without room in the sliding ring, go without
    // drafts this once rather than read the whole prompt.
    if (use_draft && from_cache) {
        const size_t win = (size_t) std::max(0, d_window_);
        const size_t lo = prompt.size() > win ? prompt.size() - win + 1 : 0;
        if (lo < reuse) {
            const bool old_ok = cache_draft_ && cache_len_ > 0 &&
                                (long long) (cache_len_ - 1) - (long long) lo < (long long) d_window_ + 64;
            if (!old_ok) {
                if (cache_len_ - lo <= kSlidingKeep) {
                    // Re-reading the window to rebuild the drafter costs prefill; keeping the cached prefix and
                    // going without drafts this request is better for a short reply.
                    const size_t drop = reuse > lo ? reuse - lo : 0;
                    if ((long long) drop <= (long long) max_new * 28) p = lo;
                    else use_draft = false;
                } else {
                    use_draft = false;
                }
            }
        }
    }
    out.reused = (long long) p;
    if (std::getenv("GL_TRACE_CACHE") != nullptr)
        std::fprintf(stderr, "glimmer-tp2: prefix match=%zu reuse=%zu read=%zu prompt=%zu cache=%zu draft=%d/%d\n",
                     match, reuse, p, prompt.size(), cache_len_, (int) cache_draft_, (int) use_draft);
    if (on_reused) on_reused((long long) p);
    // Checkpoints taken while this read goes on: the system prompt's end (root, pinned), the last two turn
    // starts (the ends of completed messages), the prompt's own end (its last token is always read by the next
    // request) and optional strides inside a long prompt. Their full-layer cells come from the conversation's
    // parked image; only the sliding rings are captured here.
    std::vector<CacheCheckpoint> new_ckpts;
    struct CkPlan { size_t pos; int kind; };
    std::vector<CkPlan> plans;
    if (cache_active() && cache_opt_.prompt_cache > 0) {
        CacheEntry* ae = cache_entry(live_uid_);
        const size_t n = prompt.size();
        auto entry_has = [&](size_t q) {
            if (!ae) return false;
            for (const auto& c : ae->ckpts) {
                if (c.ids.size() != q) continue;
                if (!std::equal(c.ids.begin(), c.ids.end(), prompt.begin())) continue;
                bool same_img = true;
                for (size_t i = 0; i < q; ++i) {
                    const uint64_t a = (img_fp && i < img_fp->size()) ? (*img_fp)[i] : 0;
                    const uint64_t b = i < c.img.size() ? c.img[i] : 0;
                    if (a != b) {
                        same_img = false;
                        break;
                    }
                }
                if (same_img) return true;
            }
            return false;
        };
        std::vector<CkPlan> raw;
        size_t root_pos = 0;
        bool root_ok = false;
        for (size_t i = 0; i < n; ++i)
            if (prompt[i] == eot_id_) {
                root_pos = i + 1;
                root_ok = true;
                break;
            }
        if (root_ok && cache_opt_.prompt_root > 0 && root_pos >= (size_t) cache_opt_.prompt_root && root_pos > 0 &&
            root_pos < n)
            raw.push_back({root_pos, 1});
        std::vector<size_t> starts;
        for (size_t i = 1; i < n; ++i)
            if (prompt[i] == start_id_) starts.push_back(i);
        const size_t take_turns = std::min<size_t>(2, starts.size());
        for (size_t j = starts.size() - take_turns; j < starts.size(); ++j) {
            const size_t q = starts[j];
            if (q > 0 && q < n) raw.push_back({q, 0});
        }
        if (n >= 2) raw.push_back({n - 1, 0});
        if (cache_opt_.prompt_every > 0 && n >= 2) {
            const int64_t every = cache_opt_.prompt_every;
            const int64_t half = every / 2 + every % 2;
            const int64_t last = (int64_t) n - 1;
            const int64_t root_i = root_ok ? (int64_t) root_pos : -1;
            int count = 0;
            for (int64_t q = (last - half) / every * every; q > 0 && q >= half && count < 4; q -= every) {
                if (root_i >= 0 && std::llabs(q - root_i) < half) continue;
                if (q < last) {
                    raw.push_back({(size_t) q, 2});
                    ++count;
                }
            }
        }
        auto rank_kind = [](int k) { return k == 1 ? 0 : (k == 0 ? 1 : 2); };
        std::sort(raw.begin(), raw.end(), [&](const CkPlan& a, const CkPlan& b) {
            if (a.pos != b.pos) return a.pos < b.pos;
            return rank_kind(a.kind) < rank_kind(b.kind);
        });
        for (size_t i = 0; i < raw.size(); ++i) {
            if (i && raw[i].pos == raw[i - 1].pos) continue;
            if (raw[i].pos <= p || raw[i].pos >= n) continue;
            if (entry_has(raw[i].pos)) continue;
            plans.push_back(raw[i]);
        }
    }
    size_t plan_i = 0;
    auto capture_due = [&](size_t covered) {
        while (plan_i < plans.size() && plans[plan_i].pos <= covered) {
            const CkPlan& pl = plans[plan_i++];
            const size_t q = pl.pos;
            CacheCheckpoint c;
            c.kind = pl.kind;
            c.ids.assign(prompt.begin(), prompt.begin() + (std::ptrdiff_t) q);
            c.img.assign(q, 0);
            if (img_fp) {
                const size_t m = std::min(q, img_fp->size());
                for (size_t i = 0; i < m; ++i) c.img[i] = (*img_fp)[i];
            }
            c.stamp = ++cache_clock_;
            cache_save_ring((int64_t) q, c.ring);
            new_ckpts.push_back(std::move(c));
        }
    };
    const bool prof = std::getenv("GL_PROFILE") != nullptr;
    auto tp_now = []() { return std::chrono::steady_clock::now(); };
    double t_prefill = 0, t_draft = 0, t_verify = 0, t_commit = 0, t_decode_single = 0;
    long long n_windows = 0, n_draft_tokens = 0, n_single = 0;
    auto prof_start = tp_now();
    // prefill
    int last_rows = 0;
    std::vector<float> logits;
    std::vector<uint32_t> picks;
    std::vector<CandDist> cands;
    while (p < prompt.size()) {
        if (cancel && cancel->load()) { out.finish = "cancel"; return out; }
        const size_t rem = prompt.size() - p;
        static const int pf_min = []() {
            const char* e = std::getenv("GL_PF_MIN_ROWS");
            return e ? std::atoi(e) : kPfMinRows;
        }();
        if (rem >= (size_t) pf_min) {
            const int rows = (int) std::min<size_t>(pf_rows(), rem);
            std::vector<uint32_t> ids((size_t) rows);
            std::vector<const float*> ip((size_t) rows, nullptr);
            for (int i = 0; i < rows; ++i) {
                const size_t pos = p + (size_t) i;
                ids[(size_t) i] = prompt[pos];
                if (pos < img_row_of_pos.size() && img_row_of_pos[pos] >= 0)
                    ip[(size_t) i] = img_emb.data() + (size_t) img_row_of_pos[pos] * E_;
            }
            const bool last = (p + (size_t) rows == prompt.size());
            prefill_chunk(ids.data(), ip.data(), rows, (int) p, use_draft, last, logits,
                          (last && greedy_pure) ? &picks : nullptr);
            if (use_draft) commit_dacc_prefill((int) p, rows);
            last_rows = last ? 1 : 0;
            p += (size_t) rows;
            capture_due(p);
        } else {
            const int rows = (int) std::min<size_t>(kMaxT, rem);
            std::vector<uint32_t> ids((size_t) rows);
            std::vector<const float*> ip((size_t) rows, nullptr);
            for (int i = 0; i < rows; ++i) {
                const size_t pos = p + (size_t) i;
                ids[(size_t) i] = prompt[pos];
                if (pos < img_row_of_pos.size() && img_row_of_pos[pos] >= 0)
                    ip[(size_t) i] = img_emb.data() + (size_t) img_row_of_pos[pos] * E_;
            }
            const bool last = (p + (size_t) rows == prompt.size());
            forward_chunk(ids.data(), ip.data(), rows, (int) p, last, use_draft, logits,
                          (last && greedy_pure) ? &picks : nullptr,
                          (last && fast_cand) ? &cands : nullptr, &samp);
            if (use_draft) drafter_commit((int) p, rows);
            if (last) last_rows = rows;
            p += (size_t) rows;
            capture_due(p);
        }
    }
    capture_due(p);
    if (prof) t_prefill += std::chrono::duration<double, std::milli>(tp_now() - prof_start).count();
    std::mt19937_64 rng(samp.has_seed ? samp.seed : (uint64_t) std::random_device{}());
    std::vector<float> work;
    int processed = (int) prompt.size();
    auto sample_cand = [&](const CandDist& cd, int exclude_id = -1) -> uint32_t {
        double tot = 0.0;
        for (const auto& kv : cd.probs) if ((int) kv.first != exclude_id) tot += kv.second;
        if (tot <= 0.0) return cd.probs[0].first;
        std::uniform_real_distribution<double> dist(0.0, tot);
        double r = dist(rng), acc = 0.0;
        uint32_t last_ok = cd.probs[0].first;
        for (const auto& kv : cd.probs) {
            if ((int) kv.first == exclude_id) continue;
            last_ok = kv.first;
            acc += kv.second;
            if (r <= acc) return kv.first;
        }
        return last_ok;
    };
    auto grammar_sample = [&](const float* row, uint32_t& token) -> bool {
        auto draw = [&](const uint32_t* mask, size_t words, int32_t& t) -> bool {
            bool ok = false;
            const uint32_t v = sample_row(row, seq, samp, rng, work, mask, words, &ok);
            if (!ok) return false;
            t = (int32_t) v;
            return true;
        };
        auto logits_fn = [&](std::vector<float>& out_logits) {
            out_logits.assign(row, row + vocab_);
            return true;
        };
        int32_t t = 0;
        const auto verdict = grammar->redraw({}, draw, logits_fn, t);
        if (verdict == basalt::program::grammar::Redraw::dead ||
            verdict == basalt::program::grammar::Redraw::failed)
            return false;
        token = (uint32_t) t;
        return true;
    };
    // first token from the last prompt chunk logits
    uint32_t cur = 0;
    if (grammar_on) {
        if (!grammar_sample(logits.data() + (size_t) (last_rows - 1) * vocab_, cur)) {
            out.finish = "error";
            return out;
        }
    } else {
        cur = greedy_pure
            ? picks.back()
            : (fast_cand && !cands.empty()
               ? sample_cand(cands.back())
               : sample_row(logits.data() + (size_t) (last_rows - 1) * vocab_, seq, samp, rng, work));
    }
    bool need_emit = true;
    long long max_new64 = max_new;
    auto finish_token = [&](uint32_t t, bool& stop, bool& length) -> bool {
        if (t == eos_id_ || t == eot_id_) {
            if (!emit(t)) { out.finish = "cancel"; return false; }
            out.finish = "stop";
            stop = true;
            return false;
        }
        if (out.generated >= max_new64) { out.finish = "length"; length = true; return false; }
        if (!emit(t)) { out.finish = "cancel"; return false; }
        out.generated++;
        seq.push_back(t);
        if (out.generated >= max_new64) { out.finish = "length"; length = true; return false; }
        return true;
    };
    static const float env_min_jp = []() {
        const char* e = std::getenv("GL_DRAFT_MIN_JOINT_P");
        return e ? std::strtof(e, nullptr) : -1.0f;
    }();
    const float eff_min_jp = env_min_jp >= 0.f ? env_min_jp : draft_min_joint_p_;
    const int max_spec = std::min(15, spec_ > 0 ? spec_ : 15);
    int cur_spec = std::min(max_spec, 3);
    int full_streak = 0, low_streak = 0;
    const bool adapt_spec = use_draft && std::getenv("GL_NO_ADAPT_SPEC") == nullptr;
    if (!adapt_spec) cur_spec = max_spec;
    const bool use_lookup = !std::getenv("GL_NO_LOOKUP") && lookup_ngram_ > 0 && lookup_drafts_ > 0 && (greedy_pure || fast_cand) && !grammar_on;
    const int lk_max = std::min(15, lookup_drafts_);
    LookupCursor lk_cursor;
    LookupIndex lk_index;
    long long lk_rounds = 0, lk_draft_tokens = 0, lk_accepted = 0;
    while (true) {
        if (cancel && cancel->load()) { out.finish = "cancel"; break; }
        if (need_emit) {
            (void) 0;
            if (cur == eos_id_ || cur == eot_id_) {
                if (!emit(cur)) { out.finish = "cancel"; break; }
                out.finish = "stop";
                break;
            }
            if (out.generated >= max_new64) { out.finish = "length"; break; }
            if (!emit(cur)) { out.finish = "cancel"; break; }
            out.generated++;
            seq.push_back(cur);
            if (out.generated >= max_new64) { out.finish = "length"; break; }
            need_emit = false;
        }
        const int pos = processed;
        if (use_draft || use_lookup) {
            uint32_t drafts[15];
            int nd = 0;
            bool from_lookup = false;
            if (use_lookup) {
                nd = lookup_draft(seq, lookup_ngram_, lk_max, drafts, lk_cursor, &lk_index);
                if (nd > 0) from_lookup = true;
            }
            if (nd == 0 && use_draft) {
                auto t0 = tp_now();
                nd = drafter_draft(cur, pos, drafts, cur_spec, adapt_spec ? eff_min_jp : 0.f);
                if (use_lookup && nd > 0 && nd < lk_max) {
                    nd = extend_copy(seq, drafts, nd, lookup_ngram_, lk_max);
                }
                if (prof) t_draft += std::chrono::duration<double, std::milli>(tp_now() - t0).count();
            }
            if (nd > 0) {
                std::vector<uint32_t> win((size_t) (1 + nd));
                win[0] = cur;
                for (int i = 0; i < nd; ++i) win[(size_t) (1 + i)] = drafts[i];
                auto tv = tp_now();
                forward_chunk(win.data(), nullptr, 1 + nd, pos, true, use_draft, logits,
                              greedy_pure ? &picks : nullptr, fast_cand ? &cands : nullptr, &samp);
                if (prof) { t_verify += std::chrono::duration<double, std::milli>(tp_now() - tv).count(); n_windows++; n_draft_tokens += nd; }
                int acc = 0;
                uint32_t next_cur = 0;
                if (greedy_pure) {
                    while (acc < nd) {
                        if (picks[(size_t) acc] != drafts[acc]) break;
                        acc++;
                    }
                    next_cur = picks[(size_t) acc];
                } else if (fast_cand && (int) cands.size() == 1 + nd) {
                    bool rejected = false;
                    while (acc < nd) {
                        const CandDist& cd = cands[(size_t) acc];
                        float pd = 0.f;
                        for (const auto& kv : cd.probs)
                            if (kv.first == drafts[acc]) { pd = kv.second; break; }
                        std::uniform_real_distribution<double> u01(0.0, 1.0);
                        if (u01(rng) < (double) pd) {
                            acc++;
                        } else {
                            next_cur = sample_cand(cd, (int) drafts[acc]);
                            rejected = true;
                            break;
                        }
                    }
                    if (!rejected) next_cur = sample_cand(cands[(size_t) acc]);
                } else {
                    while (acc < nd) {
                        const uint32_t pick = argmax_row(logits.data() + (size_t) acc * vocab_);
                        if (pick != drafts[acc]) break;
                        acc++;
                    }
                    next_cur = sample_row(logits.data() + (size_t) acc * vocab_, seq, samp, rng, work);
                }
                out.accepted += (unsigned) acc;
                out.offered += (unsigned) nd;
                if (from_lookup) {
                    ++lk_rounds;
                    lk_draft_tokens += nd;
                    lk_accepted += acc;
                } else if (adapt_spec) {
                    if (acc == nd) {
                        low_streak = 0;
                        full_streak++;
                        if (cur_spec < 3) { cur_spec = std::min(max_spec, 3); full_streak = 0; }
                        else if (cur_spec == 3 && max_spec >= 5 && full_streak >= 1) { cur_spec = std::min(max_spec, 5); full_streak = 0; }
                        else if (cur_spec == 5 && max_spec >= 7 && (nd >= 5 || full_streak >= 2)) { cur_spec = std::min(max_spec, 7); full_streak = 0; }
                    } else {
                        full_streak = 0;
                        if (cur_spec > 3) {
                            if (acc < 3) cur_spec = 3;
                            else if (cur_spec == 7 && acc < 5) cur_spec = 5;
                        } else if (cur_spec == 3) {
                            if (acc == 0) { if (++low_streak >= 2) { cur_spec = std::min(max_spec, 2); low_streak = 0; } }
                            else low_streak = 0;
                        }
                    }
                }
                // emit accepted drafts
                bool aborted = false;
                for (int i = 0; i < acc; ++i) {
                    if (cancel && cancel->load()) { out.finish = "cancel"; aborted = true; break; }
                    bool stop = false, length = false;
                    if (!finish_token(drafts[i], stop, length)) { out.finish = stop ? "stop" : (length ? "length" : out.finish); aborted = true; break; }
                }
                if (aborted) break;
                cur = next_cur;
                // commit KV + drafter context for anchor plus accepted drafts
                const int keep = 1 + acc;
                processed = pos + keep;
                auto tc = tp_now();
                if (use_draft) drafter_commit(pos, keep);
                if (prof) t_commit += std::chrono::duration<double, std::milli>(tp_now() - tc).count();
                need_emit = true;
                continue;
            }
        }
        auto ts = tp_now();
        forward_chunk(&cur, nullptr, 1, pos, true, use_draft, logits, greedy_pure ? &picks : nullptr,
                      fast_cand ? &cands : nullptr, &samp);
        if (use_draft) drafter_commit(pos, 1);
        processed = pos + 1;
        if (grammar_on) {
            if (!grammar_sample(logits.data(), cur)) { out.finish = "error"; break; }
        } else {
            cur = greedy_pure
                ? picks[0]
                : (fast_cand && !cands.empty() ? sample_cand(cands[0]) : sample_row(logits.data(), seq, samp, rng, work));
        }
        if (prof) { t_decode_single += std::chrono::duration<double, std::milli>(tp_now() - ts).count(); n_single++; }
        need_emit = true;
    }
    if (prof) {
        std::fprintf(stderr,
                     "[gl-profile] prefill=%.1fms draft=%.1fms verify=%.1fms commit=%.1fms single=%.1fms "
                     "windows=%lld draft_tokens=%lld single_n=%lld accepted=%u offered=%u "
                     "lookup_rounds=%lld lookup_acc=%lld/%lld\n",
                     t_prefill, t_draft, t_verify, t_commit, t_decode_single, n_windows, n_draft_tokens, n_single,
                     out.accepted, out.offered, lk_rounds, lk_accepted, lk_draft_tokens);
    }
    // Retain what this conversation's K/V now covers for its next request.
    const size_t kept = std::min<size_t>((size_t) processed, seq.size());
    cache_len_ = kept;
    cache_ids_.assign(seq.begin(), seq.begin() + (std::ptrdiff_t) kept);
    cache_img_.assign(kept, 0);
    if (img_fp) {
        const size_t n = std::min<size_t>(img_fp->size(), kept);
        for (size_t i = 0; i < n; ++i) cache_img_[i] = (*img_fp)[i];
    }
    cache_draft_ = use_draft;
    if (cache_active()) cache_finish(new_ckpts);
    prefix_guard.keep = true;
    return out;
}

}  // namespace gl
