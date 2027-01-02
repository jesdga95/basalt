// Self-contained DFlash2 Drafter + Bridge for basalt-tp2 (Qwen4-35B-A3B, N=2048, sm_75).
// Reads a DF2P v1 pack (tools/dflash2_gguf_pack.py), tiles Q4_0 / Q8_0 matrices onto GPU,
// captures per-(n_new) CUDA graphs for context update + 5-layer causal block forward +
// Q4_0 / Q8_0 split draft head + top-16 + bilinear candidate selector walk.
#include "df2_bridge.hpp"
#include "df2_kernels.cuh"
#include "kernels.hpp"
#include "model.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace fnx::df2 {

using namespace fnx::df2k;

namespace {

struct TensorEntry {
    std::string name, dtype;
    int64_t rows = 0, cols = 0;
    uint64_t off = 0, bytes = 0;
};

struct Drafter {
    int device = -1;
    int N = 0, L = 0, NH = 0, NKV = 0, HD = 0, I = 0, window = 0, group = 0, rank = 0, top_k = 16, mask_tok = 0;
    bool causal = false;
    float theta = 0.0f, eps = 1e-6f;
    int64_t vocab = 0;
    std::vector<int> taps;

    uint8_t* blob = nullptr;
    uint64_t blob_bytes = 0;
    bool owns_blob = true;
    std::unordered_map<std::string, TensorEntry> tmap;
    int sel_cb_type = 0; // 0=bf16, 1=q4_0, 2=q8_0

    // Draft head (shared from Bridge)
    Q4S head_q4{};
    Q8S head_q8{};
    bool head_is_q4 = false;
    const int32_t* dvocab = nullptr;
    int64_t n_dvocab = 0;
    float* mask_dev = nullptr; // [N] on device: mask token embedding (row 1..7)
    uint8_t* h_anchor_q8 = nullptr; // pinned host Q8_0 anchor row [N / 32 * 34]
    uint8_t* d_anchor_q8 = nullptr; // device Q8_0 anchor row [N / 32 * 34]
    const uint8_t* tok_embd_q8 = nullptr;
    size_t tok_embd_rb = 0;
    int tok_vocab = 0;

    // Per-lane buffers
    cudaStream_t cs = nullptr;
    cudaStream_t cs2 = nullptr;
    cudaEvent_t ev_fork = nullptr, ev_join = nullptr, ev_hs0 = nullptr, ev_hs1 = nullptr;
    std::vector<__half*> kring, vring;
    int64_t* tag = nullptr;
    int32_t* d_epoch = nullptr;
    int32_t epoch = 1;
    int64_t ring_pos = 0;

    float* landing = nullptr;
    double* rope_inv = nullptr;
    float* rt_ctx = nullptr;
    float* fcy = nullptr;
    float* hctx = nullptr;
    float* kc = nullptr;
    float* vc = nullptr;
    float* h = nullptr;
    float* xn = nullptr;
    float* dyn = nullptr;
    float* q = nullptr;
    float* qn = nullptr;
    float* k = nullptr;
    float* kn = nullptr;
    float* v = nullptr;
    float* kblk = nullptr;
    float* ao = nullptr;
    float* gate = nullptr;
    float* up = nullptr;
    float* mlp = nullptr;
    float* part = nullptr;
    float* fn = nullptr;
    float* logits = nullptr;
    float* topval = nullptr;
    int32_t* toptok = nullptr;
    uint32_t* topscratch = nullptr;
    float* hsel = nullptr;
    int8_t* xqp = nullptr;
    float* xdp = nullptr;
    int8_t* xqc = nullptr;
    float* xdc = nullptr;
    uint8_t* xq_head = nullptr; // [kDrafts][q8_1_bytes(N)] for Q4S/Q8S draft head
    int32_t* d_meta = nullptr; // [32] device
    int32_t* m_meta = nullptr; // [32] host pinned mapped
    int32_t* h_out_tok = nullptr;
    float* h_out_prob = nullptr;
    int32_t* d_out_tok = nullptr;
    float* d_out_prob = nullptr;

    cudaGraphExec_t exec[kRows + 1] = {};
    cudaGraphExec_t early_exec[kRows + 1] = {};
    bool early_ready = false;
    int early_n = 0;
    int64_t early_pos0 = 0;
    uint64_t vram = 0;
    double ms_gpu = 0.0;
    long rounds = 0;
    int max_drafts = kDrafts;

    ~Drafter() {
        if (device >= 0) cudaSetDevice(device);
        for (int i = 0; i <= kRows; ++i)
            if (exec[i]) cudaGraphExecDestroy(exec[i]);
        for (int i = 0; i <= kRows; ++i)
            if (early_exec[i]) cudaGraphExecDestroy(early_exec[i]);
        auto fr = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        for (__half*& p : kring) fr(p);
        for (__half*& p : vring) fr(p);
        fr(tag); fr(d_epoch); fr(landing); fr(rope_inv); fr(rt_ctx); fr(fcy); fr(hctx);
        fr(kc); fr(vc); fr(h); fr(xn); fr(dyn); fr(q); fr(qn); fr(k); fr(kn); fr(v); fr(kblk);
        fr(ao); fr(gate); fr(up); fr(mlp); fr(part); fr(fn); fr(logits); fr(topval); fr(toptok);
        fr(topscratch); fr(hsel); fr(xqp); fr(xdp); fr(xqc); fr(xdc); fr(xq_head); fr(d_meta);
        fr(d_out_tok); fr(d_out_prob); fr(d_anchor_q8);
        if (m_meta) cudaFreeHost(m_meta);
        if (h_out_tok) cudaFreeHost(h_out_tok);
        if (h_out_prob) cudaFreeHost(h_out_prob);
        if (h_anchor_q8) cudaFreeHost(h_anchor_q8);
        if (owns_blob && blob) cudaFree(blob);
        if (ev_fork) cudaEventDestroy(ev_fork);
        if (ev_join) cudaEventDestroy(ev_join);
        if (ev_hs0) cudaEventDestroy(ev_hs0);
        if (ev_hs1) cudaEventDestroy(ev_hs1);
        if (cs) cudaStreamDestroy(cs);
        if (cs2) cudaStreamDestroy(cs2);
    }

    const TensorEntry& find(const std::string& name) const {
        auto it = tmap.find(name);
        if (it == tmap.end()) throw std::runtime_error("dflash2: missing tensor " + name);
        return it->second;
    }
    const void* ptr(const std::string& name) const { return blob + find(name).off; }
    const float* f32(const std::string& name) const { return reinterpret_cast<const float*>(ptr(name)); }
    Df2Mat mat(const std::string& name, float* y) const {
        const TensorEntry& t = find(name);
        return Df2Mat{ptr(name), y, (int) t.rows, t.dtype == "q4_0"};
    }

    bool alloc_lane(std::string& err) {
        if (cudaSetDevice(device) != cudaSuccess) { err = "dflash2: cudaSetDevice failed"; return false; }
        auto dev = [&](auto** p, size_t cnt) {
            using T = std::remove_pointer_t<std::remove_reference_t<decltype(*p)>>;
            size_t b = cnt * sizeof(T);
            if (cudaMalloc((void**) p, b) != cudaSuccess) return false;
            vram += b;
            return true;
        };
        if (cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking) != cudaSuccess ||
            cudaStreamCreateWithFlags(&cs2, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_hs0, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_hs1, cudaEventDisableTiming) != cudaSuccess) {
            err = "dflash2: stream/event create failed";
            return false;
        }
        kring.assign((size_t) L, nullptr);
        vring.assign((size_t) L, nullptr);
        for (int l = 0; l < L; ++l) {
            if (!dev(&kring[l], (size_t) kRing * NKV * HD) || !dev(&vring[l], (size_t) kRing * NKV * HD)) {
                err = "dflash2: ring alloc failed"; return false;
            }
        }
        const int AQ = NH * HD, KV = NKV * HD, groups = N / group;
        const size_t tap_w = (size_t) taps.size() * (size_t) N;
        const int n_kvg = NKV * ((NH / NKV) / 4);
        const size_t max_q = std::max<size_t>(tap_w, (size_t) std::max({N, AQ, I}));
        if (!dev(&tag, kRing) || !dev(&d_epoch, 1) ||
            !dev(&landing, (size_t) kRows * tap_w) ||
            !dev(&rope_inv, 64) || !dev(&rt_ctx, (size_t) 2 * kRows * 2 * 64) ||
            !dev(&fcy, (size_t) kRows * N) || !dev(&hctx, (size_t) kRows * N) ||
            !dev(&kc, (size_t) kRows * KV) || !dev(&vc, (size_t) kRows * KV) ||
            !dev(&h, (size_t) kRows * N) || !dev(&xn, (size_t) kRows * N) ||
            !dev(&dyn, (size_t) 2 * kRows * 4 * groups) ||
            !dev(&q, (size_t) kRows * AQ) || !dev(&qn, (size_t) kRows * AQ) ||
            !dev(&k, (size_t) kRows * KV) || !dev(&kn, (size_t) kRows * KV) || !dev(&v, (size_t) kRows * KV) ||
            !dev(&kblk, (size_t) kRows * KV) || !dev(&ao, (size_t) kRows * N) ||
            !dev(&gate, (size_t) kRows * I) || !dev(&up, (size_t) kRows * I) || !dev(&mlp, (size_t) kRows * N) ||
            !dev(&part, (size_t) kDf2MaxChunks * n_kvg * 32 * 130) ||
            !dev(&fn, (size_t) kRows * N) ||
            !dev(&logits, (size_t) kDrafts * std::max<int64_t>(n_dvocab, 1)) ||
            !dev(&topval, (size_t) kDrafts * kDf2TopK) || !dev(&toptok, (size_t) kDrafts * kDf2TopK) ||
            !dev(&topscratch, (size_t) kDrafts * kDf2TopBlocks * kDf2TopK * 2) ||
            !dev(&hsel, (size_t) kDrafts * rank) ||
            !dev(&xqp, (size_t) kRows * max_q) || !dev(&xdp, (size_t) kRows * (max_q / 32)) ||
            !dev(&xqc, (size_t) kRows * tap_w) || !dev(&xdc, (size_t) kRows * (tap_w / 32)) ||
            !dev(&xq_head, (size_t) kDrafts * q8_1_bytes(N)) ||
            !dev(&d_anchor_q8, (size_t) (N / 32) * 34) ||
            !dev(&d_meta, 32) || !dev(&d_out_tok, kDrafts) || !dev(&d_out_prob, kDrafts)) {
            err = "dflash2: scratch alloc failed";
            return false;
        }
        if (cudaHostAlloc((void**) &m_meta, 32 * 4, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
            cudaHostAlloc((void**) &h_out_tok, kDrafts * 4, cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc((void**) &h_out_prob, kDrafts * 4, cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc((void**) &h_anchor_q8, (size_t) (N / 32) * 34, cudaHostAllocDefault) != cudaSuccess) {
            err = "dflash2: host alloc failed";
            return false;
        }
        cudaMemset(tag, 0, (size_t) kRing * 8);
        cudaMemcpy(d_epoch, &epoch, 4, cudaMemcpyHostToDevice);
        df2_rope_inv(theta, rope_inv, cs);
        cudaStreamSynchronize(cs);
        return true;
    }

    bool load_pack(const std::string& path, int dev_id, std::string& err) {
        device = dev_id;
        if (cudaSetDevice(device) != cudaSuccess) { err = "dflash2: cudaSetDevice failed"; return false; }
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) { err = "dflash2: cannot open " + path; return false; }
        struct Closer { std::FILE* f; ~Closer() { std::fclose(f); } } closer{f};
        uint32_t hdr[3];
        if (std::fread(hdr, 4, 3, f) != 3 || std::memcmp(hdr, "DF2P", 4) != 0 || hdr[1] != 1) {
            err = "dflash2: " + path + " is not DF2P v1";
            return false;
        }
        std::string index(hdr[2], ' ');
        if (std::fread(index.data(), 1, hdr[2], f) != hdr[2]) { err = "dflash2: truncated index"; return false; }
        const long data_off = 12 + (long) hdr[2];
        uint64_t total = 0;
        for (size_t i = 0; i < index.size();) {
            size_t j = index.find('\n', i);
            if (j == std::string::npos) break;
            std::string line = index.substr(i, j - i);
            i = j + 1;
            char a[256], b[64], c[256];
            long long v1, v2, v3, v4;
            if (std::sscanf(line.c_str(), "cfg %63s %255s", b, c) == 2) {
                std::string k = b;
                if (k == "hidden") N = std::atoi(c);
                else if (k == "layers") L = std::atoi(c);
                else if (k == "heads") NH = std::atoi(c);
                else if (k == "kv_heads") NKV = std::atoi(c);
                else if (k == "head_dim") HD = std::atoi(c);
                else if (k == "inter") I = std::atoi(c);
                else if (k == "window") window = std::atoi(c);
                else if (k == "causal") causal = std::atoi(c) != 0;
                else if (k == "rope_theta") theta = (float) std::atof(c);
                else if (k == "eps") eps = (float) std::atof(c);
                else if (k == "conv_group") group = std::atoi(c);
                else if (k == "rank") rank = std::atoi(c);
                else if (k == "top_k") top_k = std::atoi(c);
                else if (k == "mask_token") mask_tok = std::atoi(c);
                else if (k == "vocab") vocab = std::atoll(c);
                else if (k == "taps") {
                    taps.clear();
                    for (const char* q = c; *q;) {
                        taps.push_back(std::atoi(q));
                        while (*q && *q != ',') ++q;
                        if (*q == ',') ++q;
                    }
                }
            } else if (std::sscanf(line.c_str(), "t %255s %63s %lld %lld %lld %lld", a, b, &v1, &v2, &v3, &v4) == 6) {
                TensorEntry te{a, b, v1, v2, (uint64_t) v3, (uint64_t) v4};
                tmap[te.name] = te;
                total = std::max(total, te.off + te.bytes);
            }
        }
        if (tmap.empty() || N != fnx::N || HD != kDf2Hd || rank != 256 || NKV < 1 || (NH / NKV) % 4 != 0 || L < 1 || window > kRing) {
            err = "dflash2: incompatible drafter geometry (N=" + std::to_string(N) + " HD=" + std::to_string(HD) +
                  " NH=" + std::to_string(NH) + " NKV=" + std::to_string(NKV) + " rank=" + std::to_string(rank) +
                  " L=" + std::to_string(L) + " win=" + std::to_string(window) + " tensors=" + std::to_string(tmap.size()) + ")";
            return false;
        }
        const std::string& cbt = find("candidate_selector.predecessor_codebook").dtype;
        sel_cb_type = (cbt == "q4_0") ? 1 : (cbt == "q8_0") ? 2 : 0;

        if (cudaMalloc((void**) &blob, total) != cudaSuccess) {
            err = "dflash2: pack does not fit in VRAM (" + std::to_string(total >> 20) + " MiB)";
            return false;
        }
        blob_bytes = total;
        vram += total;
        uint64_t max_b = 0;
        for (const auto& kv : tmap) max_b = std::max(max_b, kv.second.bytes);
        std::vector<uint8_t> hbuf(max_b);
        uint8_t* tmp = nullptr;
        if (cudaMalloc((void**) &tmp, max_b) != cudaSuccess) { err = "dflash2: upload scratch alloc failed"; return false; }
        struct TmpFree { uint8_t* p; ~TmpFree() { cudaFree(p); } } tf{tmp};
        for (const auto& kv : tmap) {
            const TensorEntry& t = kv.second;
            fseeko(f, data_off + (off_t) t.off, SEEK_SET);
            if (std::fread(hbuf.data(), 1, t.bytes, f) != t.bytes) { err = "dflash2: pack truncated"; return false; }
            bool is_cb = t.name.find("_codebook") != std::string::npos;
            if (!is_cb && t.dtype == "q8_0") {
                if (cudaMemcpy(tmp, hbuf.data(), t.bytes, cudaMemcpyHostToDevice) != cudaSuccess) { err = "dflash2: copy failed"; return false; }
                df2_q8_tile(tmp, blob + t.off, blob + t.off + (uint64_t) t.rows * (uint64_t) t.cols, (int) t.cols, (t.rows * t.cols) / 32, nullptr);
            } else if (!is_cb && t.dtype == "q4_0") {
                if (cudaMemcpy(tmp, hbuf.data(), t.bytes, cudaMemcpyHostToDevice) != cudaSuccess) { err = "dflash2: copy failed"; return false; }
                df2_q4_tile(tmp, blob + t.off, blob + t.off + (uint64_t) t.rows * (uint64_t) t.cols / 2, (int) t.cols, (t.rows * t.cols) / 32, nullptr);
            } else {
                if (cudaMemcpy(blob + t.off, hbuf.data(), t.bytes, cudaMemcpyHostToDevice) != cudaSuccess) { err = "dflash2: upload failed"; return false; }
            }
        }
        cudaDeviceSynchronize();
        return true;
    }

    bool init_from_parent(const Drafter& parent, std::string& err) {
        device = parent.device;
        N = parent.N; L = parent.L; NH = parent.NH; NKV = parent.NKV; HD = parent.HD; I = parent.I;
        window = parent.window; group = parent.group; rank = parent.rank; top_k = parent.top_k;
        mask_tok = parent.mask_tok; causal = parent.causal; theta = parent.theta; eps = parent.eps;
        vocab = parent.vocab; taps = parent.taps;
        blob = parent.blob; blob_bytes = parent.blob_bytes; owns_blob = false;
        tmap = parent.tmap; sel_cb_type = parent.sel_cb_type;
        head_q4 = parent.head_q4; head_q8 = parent.head_q8; head_is_q4 = parent.head_is_q4;
        dvocab = parent.dvocab; n_dvocab = parent.n_dvocab;
        mask_dev = parent.mask_dev;
        tok_embd_q8 = parent.tok_embd_q8;
        tok_embd_rb = parent.tok_embd_rb;
        tok_vocab = parent.tok_vocab;
        return alloc_lane(err);
    }

    void context_sync(const float* taps_dev, int64_t n, int64_t pos0) {
        if (n <= 0) return;
        cudaSetDevice(device);
        const int64_t K = (int64_t) taps.size() * N;
        for (int64_t p = 0; p < n; p += kRows) {
            const int T = (int) std::min<int64_t>(kRows, n - p);
            df2_iota_pos(d_meta, (int32_t) (pos0 + p), T, cs);
            df2_rope_table_inv(d_meta, T, rope_inv, rt_ctx, cs);
            df2_quant_rows(taps_dev + (size_t) p * K, (int) K, T, xqc, xdc, cs);
            {
                const Df2Mat m = mat("fc.weight", fcy);
                df2_gemm(&m, 1, xqc, xdc, (int) K, T, cs);
            }
            df2_rms_quant(fcy, f32("hidden_norm.weight"), nullptr, T, N, eps, xqp, xdp, cs);
            for (int l = 0; l < L; ++l) {
                std::string lp = "layers." + std::to_string(l) + ".";
                Df2Mat ms[2] = {mat(lp + "self_attn.k_proj.weight", kc), mat(lp + "self_attn.v_proj.weight", vc)};
                df2_gemm(ms, 2, xqp, xdp, N, T, cs);
                df2_kv_ring(kc, vc, f32(lp + "self_attn.k_norm.weight"), d_meta, rt_ctx, kring[l], vring[l],
                            kRing, T, NKV, eps, cs, tag, d_epoch);
            }
        }
        cudaStreamSynchronize(cs);
        ring_pos = pos0 + n;
    }

    bool record_context(int n, cudaStream_t s) {
        if (n <= 0) return true;
        const int K = (int) taps.size() * N;
        df2_quant_rows(landing, K, n, xqc, xdc, s);
        {
            const Df2Mat m = mat("fc.weight", fcy);
            df2_gemm(&m, 1, xqc, xdc, K, n, s);
        }
        df2_rms_quant(fcy, f32("hidden_norm.weight"), nullptr, n, N, eps, xqc, xdc, s);
        for (int l = 0; l < L; ++l) {
            std::string lp = "layers." + std::to_string(l) + ".";
            Df2Mat ms[2] = {mat(lp + "self_attn.k_proj.weight", kc), mat(lp + "self_attn.v_proj.weight", vc)};
            df2_gemm(ms, 2, xqc, xdc, N, n, s);
            df2_kv_ring(kc, vc, f32(lp + "self_attn.k_norm.weight"), d_meta, rt_ctx, kring[l], vring[l],
                        kRing, n, NKV, eps, s, tag, d_epoch);
        }
        return true;
    }

    bool capture_early(int n, std::string& err) {
        if (early_exec[n] || n <= 0 || n > kRows) return true;
        if (cudaStreamBeginCapture(cs2, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            err = "dflash2: early begin capture failed";
            return false;
        }
        copy_i32_from_mapped(d_meta, m_meta, n, cs2);
        df2_rope_table_inv(d_meta, n, rope_inv, rt_ctx, cs2);
        record_context(n, cs2);
        cudaGraph_t graph = nullptr;
        const cudaError_t ce = cudaStreamEndCapture(cs2, &graph);
        if (ce != cudaSuccess || cudaGraphInstantiate(&early_exec[n], graph, 0) != cudaSuccess) {
            if (graph) cudaGraphDestroy(graph);
            err = std::string("dflash2: early capture failed: ") + cudaGetErrorString(ce);
            return false;
        }
        cudaGraphDestroy(graph);
        cudaGraphUpload(early_exec[n], cs2);
        cudaStreamSynchronize(cs2);
        return true;
    }

    bool capture(int n, std::string& err) {
        if (exec[n]) return true;
        const int B = kRows, AQ = NH * HD, groups = N / group;
        const int dyn_stride = 4 * groups;
        float* dyn_a = dyn;
        float* dyn_m = dyn + (size_t) B * dyn_stride;
        const int gqa = NH / NKV;
        const int32_t* anchor_pos = d_meta + 16;
        const int32_t* anchor_tok = d_meta + 17;
        const float* rt_blk = rt_ctx + kRows * 2 * 64;

        if (cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            err = "dflash2: begin capture failed";
            return false;
        }
        copy_i32_from_mapped(d_meta, m_meta, 18, cs);
        df2_rope_table_inv(d_meta, 16, rope_inv, rt_ctx, cs);

        if (n > 0) {
            cudaEventRecord(ev_fork, cs);
            cudaStreamWaitEvent(cs2, ev_fork, 0);
            record_context(n, cs2);
            cudaEventRecord(ev_join, cs2);
        }

        // Front of block on cs
        df2_init_h_q8(d_anchor_q8, mask_dev, h, N, B, cs);
        df2_rms_quant(h, f32("layers.0.input_layernorm.weight"), xn, B, N, eps, xqp, xdp, cs);
        for (int l = 0; l < L; ++l) {
            std::string lp = "layers." + std::to_string(l) + ".";
            const float* base_a = f32(lp + "attention_conv.base_kernel");
            const float* base_m = f32(lp + "mlp_conv.base_kernel");
            {
                Df2Mat ma = mat(lp + "attention_conv.kernel_projection.weight", dyn_a);
                df2_gemm(&ma, 1, xqp, xdp, N, B, cs);
            }
            df2_conv_quant(xn, dyn_a, dyn_stride, base_a, B, N, group, xqp, xdp, cs);
            {
                Df2Mat ms[3] = {mat(lp + "self_attn.q_proj.weight", q),
                                mat(lp + "self_attn.k_proj.weight", k),
                                mat(lp + "self_attn.v_proj.weight", v)};
                df2_gemm(ms, 3, xqp, xdp, N, B, cs);
            }
            df2_norm_rope_qk(q, k, f32(lp + "self_attn.q_norm.weight"), f32(lp + "self_attn.k_norm.weight"),
                             rt_blk, qn, kblk, B, NH, NKV, eps, cs);
            if (l == 0 && n > 0) cudaStreamWaitEvent(cs, ev_join, 0);

            df2_attention(qn, kring[l], vring[l], kblk, v, anchor_pos, kRing, window, NKV, gqa, causal,
                          part, xqp, xdp, cs, tag, d_epoch);
            {
                Df2Mat mo = mat(lp + "self_attn.o_proj.weight", ao);
                df2_gemm(&mo, 1, xqp, xdp, AQ, B, cs);
            }
            df2_conv_rms_quant(ao, dyn_a + 2 * groups, dyn_stride, base_a + 2 * N, h,
                               f32(lp + "post_attention_layernorm.weight"), xn, B, N, group, eps, xqp, xdp, cs);
            {
                Df2Mat mm = mat(lp + "mlp_conv.kernel_projection.weight", dyn_m);
                df2_gemm(&mm, 1, xqp, xdp, N, B, cs);
            }
            df2_conv_quant(xn, dyn_m, dyn_stride, base_m, B, N, group, xqp, xdp, cs);
            {
                Df2Mat mg[2] = {mat(lp + "mlp.gate_proj.weight", gate), mat(lp + "mlp.up_proj.weight", up)};
                df2_gemm(mg, 2, xqp, xdp, N, B, cs);
            }
            df2_swiglu_quant(gate, up, B, I, xqp, xdp, cs);
            {
                Df2Mat md = mat(lp + "mlp.down_proj.weight", mlp);
                df2_gemm(&md, 1, xqp, xdp, I, B, cs);
            }
            const std::string next_gamma = (l + 1 < L)
                ? ("layers." + std::to_string(l + 1) + ".input_layernorm.weight")
                : std::string("norm.weight");
            df2_conv_rms_quant(mlp, dyn_m + 2 * groups, dyn_stride, base_m + 2 * N, h, f32(next_gamma),
                               (l + 1 < L) ? xn : fn, B, N, group, eps, xqp, xdp, cs);
        }

        // Selector hidden projection on cs2 while head logits + topk run on cs!
        df2_quant_rows(fn + N, N, max_drafts, xqp, xdp, cs);
        cudaEventRecord(ev_hs0, cs);
        cudaStreamWaitEvent(cs2, ev_hs0, 0);
        {
            Df2Mat mh = mat("candidate_selector.hidden_projection.weight", hsel);
            df2_gemm(&mh, 1, xqp, xdp, N, max_drafts, cs2);
        }
        cudaEventRecord(ev_hs1, cs2);

        // Draft head logits via basalt-tp2's native k_q4s / k_q8s on cs!
        quantize_q8_1(fn + N, xq_head, N, max_drafts, cs);
        if (head_is_q4) q4s_gemv(head_q4, (int) n_dvocab, N, xq_head, logits, (int) n_dvocab, max_drafts, cs);
        else q8s_gemv(head_q8, (int) n_dvocab, N, xq_head, logits, (int) n_dvocab, max_drafts, cs);
        df2_topk(logits, (int) n_dvocab, dvocab, max_drafts, topscratch, topval, toptok, cs);

        cudaStreamWaitEvent(cs, ev_hs1, 0);
        df2_select(hsel, topval, toptok, ptr("candidate_selector.predecessor_codebook"),
                   ptr("candidate_selector.successor_codebook"), rank, max_drafts,
                   anchor_tok, d_out_tok, d_out_prob, cs, sel_cb_type);
        cudaMemcpyAsync(h_out_tok, d_out_tok, (size_t) max_drafts * 4, cudaMemcpyDeviceToHost, cs);
        cudaMemcpyAsync(h_out_prob, d_out_prob, (size_t) max_drafts * 4, cudaMemcpyDeviceToHost, cs);

        cudaGraph_t graph = nullptr;
        const cudaError_t ce = cudaStreamEndCapture(cs, &graph);
        if (ce != cudaSuccess || cudaGraphInstantiate(&exec[n], graph, 0) != cudaSuccess) {
            if (graph) cudaGraphDestroy(graph);
            err = std::string("dflash2: capture failed: ") + cudaGetErrorString(ce);
            return false;
        }
        cudaGraphDestroy(graph);
        cudaGraphUpload(exec[n], cs);
        cudaStreamSynchronize(cs);
        return true;
    }

    bool launch_early(const float* taps_dev, int n, int64_t pos0, cudaEvent_t taps_ev, std::string& err) {
        early_ready = false;
        if (n <= 0 || n > kRows) return true;
        cudaSetDevice(device);
        if (!early_exec[n] && !capture_early(n, err)) return false;
        for (int i = 0; i < n; ++i) m_meta[i] = (int32_t) (pos0 + i);
        const size_t bytes = (size_t) n * taps.size() * (size_t) N * 4;
        if (cudaStreamWaitEvent(cs2, taps_ev, 0) != cudaSuccess ||
            cudaMemcpyAsync(landing, taps_dev, bytes, cudaMemcpyDeviceToDevice, cs2) != cudaSuccess ||
            cudaGraphLaunch(early_exec[n], cs2) != cudaSuccess ||
            cudaEventRecord(ev_join, cs2) != cudaSuccess) {
            err = "dflash2: early context launch failed";
            return false;
        }
        early_ready = true;
        early_n = n;
        early_pos0 = pos0;
        return true;
    }

    bool launch(int n_new, int64_t pos0, int anchor, std::string& err) {
        if (n_new < 0 || n_new > kRows) { err = "dflash2: n_new out of range"; return false; }
        cudaSetDevice(device);
        const int64_t anchor_pos = pos0 + n_new;
        const bool use_early = early_ready && n_new > 0 && early_n >= n_new && early_pos0 == pos0;
        early_ready = false;
        if (use_early) {
            // Context slots 0..early_n-1 were already written on cs2 during verify() tail; the first n_new rows are the
            // committed ones (a partial commit can keep fewer rows than the verify window). Wait for cs2 before cs reads
            // kring/vring; rows >= n_new are never read by the drafter (context range ends at anchor_pos).
            if (cudaStreamWaitEvent(cs, ev_join, 0) != cudaSuccess) {
                err = "dflash2: early context join failed";
                return false;
            }
            for (int i = 0; i < kRows; ++i) m_meta[i] = (int32_t) (pos0 + i);
            for (int i = 0; i < kRows; ++i) m_meta[kRows + i] = (int32_t) (anchor_pos + i);
            m_meta[16] = (int32_t) anchor_pos;
            m_meta[17] = (int32_t) anchor;
            if (!exec[0] && !capture(0, err)) return false;
            const auto t0 = std::chrono::steady_clock::now();
            if (cudaGraphLaunch(exec[0], cs) != cudaSuccess) { err = "dflash2: graph launch failed"; return false; }
            ring_pos = anchor_pos;
            ms_gpu += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            ++rounds;
            return true;
        }
        for (int i = 0; i < kRows; ++i) m_meta[i] = (int32_t) (pos0 + i);
        for (int i = 0; i < kRows; ++i) m_meta[kRows + i] = (int32_t) (anchor_pos + i);
        m_meta[16] = (int32_t) anchor_pos;
        m_meta[17] = (int32_t) anchor;
        if (!exec[n_new] && !capture(n_new, err)) return false;
        const auto t0 = std::chrono::steady_clock::now();
        if (cudaGraphLaunch(exec[n_new], cs) != cudaSuccess) { err = "dflash2: graph launch failed"; return false; }
        ring_pos = anchor_pos;
        ms_gpu += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        ++rounds;
        return true;
    }

    bool finish(int32_t* drafts, float* probs, std::string& err) {
        cudaSetDevice(device);
        if (cudaStreamSynchronize(cs) != cudaSuccess) { err = "dflash2: sync failed"; return false; }
        for (int i = 0; i < max_drafts; ++i) {
            drafts[i] = h_out_tok[i];
            probs[i] = h_out_prob[i];
        }
        return true;
    }

    void reset() {
        ring_pos = 0;
        early_ready = false;
        ++epoch;
        cudaSetDevice(device);
        cudaMemcpyAsync(d_epoch, &epoch, 4, cudaMemcpyHostToDevice, cs);
        cudaStreamSynchronize(cs);
    }
};

}  // namespace

struct Bridge::Impl {
    int device = -1;
    std::vector<std::unique_ptr<Drafter>> d;
    float* mask_dev = nullptr;
    std::vector<float> mask;
    std::function<void(int, float*)> embed;
    const uint8_t* tok_embd_q8 = nullptr;
    size_t tok_embd_rb = 0;
    int tok_vocab = 0;
    Q4S head_q4{};
    Q8S head_q8{};
    bool head_is_q4 = false;
    uint8_t* head_q_buf = nullptr;
    uint16_t* head_d_buf = nullptr;
    int32_t* dvocab = nullptr;
    uint64_t extra = 0;
    std::vector<int> taps;
    int N = 0;
};

Bridge::Bridge() : p_(new Impl) {}

Bridge::~Bridge() {
    if (!p_) return;
    if (p_->device >= 0) cudaSetDevice(p_->device);
    for (auto& dr : p_->d) dr.reset();
    if (p_->mask_dev) cudaFree(p_->mask_dev);
    if (p_->head_q_buf) cudaFree(p_->head_q_buf);
    if (p_->head_d_buf) cudaFree(p_->head_d_buf);
    if (p_->dvocab) cudaFree(p_->dvocab);
}

bool Bridge::load(const std::string& pack, int device, int lanes, const std::vector<int32_t>& vocab, const void* head_rows, size_t row_bytes,
                  int head_type, std::function<void(int, float*)> embed, const void* tok_embd_q8, size_t tok_embd_row_bytes,
                  int tok_vocab, std::string& err) {
    Impl& I = *p_;
    I.device = device;
    I.embed = std::move(embed);
    I.tok_embd_q8 = static_cast<const uint8_t*>(tok_embd_q8);
    I.tok_embd_rb = tok_embd_row_bytes;
    I.tok_vocab = tok_vocab;
    if (cudaSetDevice(device) != cudaSuccess) { err = "dflash2: cudaSetDevice failed"; return false; }

    auto parent = std::make_unique<Drafter>();
    if (!parent->load_pack(pack, device, err)) return false;
    I.N = parent->N;
    I.taps = parent->taps;

    const int n_dvocab = (int) vocab.size();
    if (cudaMalloc((void**) &I.dvocab, (size_t) n_dvocab * 4) != cudaSuccess ||
        cudaMemcpy(I.dvocab, vocab.data(), (size_t) n_dvocab * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "dflash2: draft vocab upload failed";
        return false;
    }
    I.extra += (size_t) n_dvocab * 4;

    if (head_type == T_Q4_0) {
        // head_rows is packed Q4_0 blocks [n_dvocab][nb * 18] -> split into Q4S (uint4 q + uint16 d)
        const int nb = I.N / 32;
        const size_t q_bytes = (size_t) n_dvocab * nb * 16;
        const size_t d_bytes = (size_t) n_dvocab * nb * 2;
        std::vector<uint8_t> hq(q_bytes);
        std::vector<uint16_t> hd(n_dvocab * (size_t) nb);
        const uint8_t* src = static_cast<const uint8_t*>(head_rows);
        for (int r = 0; r < n_dvocab; ++r) {
            const uint8_t* row = src + (size_t) r * row_bytes;
            for (int b = 0; b < nb; ++b) {
                std::memcpy(&hd[(size_t) r * nb + b], row + b * 18, 2);
                std::memcpy(&hq[((size_t) r * nb + b) * 16], row + b * 18 + 2, 16);
            }
        }
        if (cudaMalloc((void**) &I.head_q_buf, q_bytes) != cudaSuccess ||
            cudaMalloc((void**) &I.head_d_buf, d_bytes) != cudaSuccess ||
            cudaMemcpy(I.head_q_buf, hq.data(), q_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(I.head_d_buf, hd.data(), d_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "dflash2: Q4S draft head upload failed";
            return false;
        }
        I.head_is_q4 = true;
        I.head_q4 = Q4S{reinterpret_cast<uint4*>(I.head_q_buf), I.head_d_buf};
        I.extra += q_bytes + d_bytes;
    } else if (head_type == T_Q8_0) {
        const int nb = I.N / 32;
        const size_t q_bytes = (size_t) n_dvocab * I.N;
        const size_t d_bytes = (size_t) n_dvocab * nb * 2;
        std::vector<int8_t> hq(q_bytes);
        std::vector<uint16_t> hd(n_dvocab * (size_t) nb);
        const uint8_t* src = static_cast<const uint8_t*>(head_rows);
        for (int r = 0; r < n_dvocab; ++r) {
            const uint8_t* row = src + (size_t) r * row_bytes;
            for (int b = 0; b < nb; ++b) {
                std::memcpy(&hd[(size_t) r * nb + b], row + b * 34, 2);
                std::memcpy(&hq[(size_t) r * I.N + b * 32], row + b * 34 + 2, 32);
            }
        }
        if (cudaMalloc((void**) &I.head_q_buf, q_bytes) != cudaSuccess ||
            cudaMalloc((void**) &I.head_d_buf, d_bytes) != cudaSuccess ||
            cudaMemcpy(I.head_q_buf, hq.data(), q_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(I.head_d_buf, hd.data(), d_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "dflash2: Q8S draft head upload failed";
            return false;
        }
        I.head_is_q4 = false;
        I.head_q8 = Q8S{reinterpret_cast<int8_t*>(I.head_q_buf), I.head_d_buf};
        I.extra += q_bytes + d_bytes;
    } else {
        err = "dflash2: unsupported draft head type";
        return false;
    }

    parent->head_q4 = I.head_q4;
    parent->head_q8 = I.head_q8;
    parent->head_is_q4 = I.head_is_q4;
    parent->dvocab = I.dvocab;
    parent->n_dvocab = n_dvocab;
    parent->tok_embd_q8 = I.tok_embd_q8;
    parent->tok_embd_rb = I.tok_embd_rb;
    parent->tok_vocab = I.tok_vocab;

    I.mask.assign((size_t) parent->N, 0.0f);
    I.embed(parent->mask_tok, I.mask.data());
    if (cudaMalloc((void**) &I.mask_dev, (size_t) parent->N * 4) != cudaSuccess ||
        cudaMemcpy(I.mask_dev, I.mask.data(), (size_t) parent->N * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "dflash2: mask embedding alloc failed";
        return false;
    }
    I.extra += (size_t) parent->N * 4;
    parent->mask_dev = I.mask_dev;

    if (!parent->alloc_lane(err)) return false;
    I.d.push_back(std::move(parent));

    for (int i = 1; i < lanes; ++i) {
        auto dr = std::make_unique<Drafter>();
        if (!dr->init_from_parent(*I.d[0], err)) return false;
        I.d.push_back(std::move(dr));
    }

    std::fprintf(stderr, "fnx: dflash2 loaded (%s pack, %s head %d tokens, taps %s, %.1f MiB VRAM on card %d)\n",
                 I.d[0]->find("fc.weight").dtype.c_str(), I.head_is_q4 ? "q4_0" : "q8_0", n_dvocab,
                 [&]() {
                     std::string s;
                     for (size_t i = 0; i < I.taps.size(); ++i) s += (i ? "," : "") + std::to_string(I.taps[i]);
                     return s;
                 }().c_str(),
                 (double) vram_bytes() / 1048576.0, device);
    return true;
}

int Bridge::device() const { return p_->device; }
int Bridge::lanes() const { return (int) p_->d.size(); }
const std::vector<int>& Bridge::tap_layers() const { return p_->taps; }
uint64_t Bridge::vram_bytes() const {
    uint64_t b = p_->extra;
    for (const auto& dr : p_->d) b += dr->vram;
    return b;
}

void Bridge::tap(const float* mixed, int rows, int slot, float* out, int64_t out_stride, void* stream) {
    copy_tap(mixed, fnx::N, out + (size_t) slot * fnx::N, (int) out_stride, rows, fnx::N, stream);
}

float* Bridge::landing(int lane) const { return p_->d[(size_t) lane]->landing; }
void* Bridge::stream(int lane) const { return (void*) p_->d[(size_t) lane]->cs; }

bool Bridge::context(int lane, const float* taps_dev, int64_t n, int64_t pos0, std::string& err) {
    (void) err;
    p_->d[(size_t) lane]->early_ready = false;
    p_->d[(size_t) lane]->context_sync(taps_dev, n, pos0);
    return true;
}

bool Bridge::early_context(int lane, const float* taps_dev, int n, int64_t pos0, void* taps_ev, std::string& err) {
    return p_->d[(size_t) lane]->launch_early(taps_dev, n, pos0, static_cast<cudaEvent_t>(taps_ev), err);
}

bool Bridge::has_early_context(int lane, int n, int64_t pos0) const {
    const Drafter& dr = *p_->d[(size_t) lane];
    return dr.early_ready && n > 0 && dr.early_n >= n && dr.early_pos0 == pos0;
}

void Bridge::clear_early_context(int lane) {
    p_->d[(size_t) lane]->early_ready = false;
}

bool Bridge::launch(int lane, int n_new, int64_t pos0, int anchor, std::string& err) {
    Impl& I = *p_;
    Drafter& dr = *I.d[(size_t) lane];
    if (anchor < 0 || anchor >= I.tok_vocab) {
        err = "dflash2: anchor token out of range";
        return false;
    }
    // Copy raw Q8_0 anchor row (~2.1 KB) into pinned host buffer and async DMA to device; GPU dequantizes inside graph!
    std::memcpy(dr.h_anchor_q8, I.tok_embd_q8 + (size_t) anchor * I.tok_embd_rb, I.tok_embd_rb);
    if (cudaMemcpyAsync(dr.d_anchor_q8, dr.h_anchor_q8, I.tok_embd_rb, cudaMemcpyHostToDevice, dr.cs) != cudaSuccess) {
        err = "dflash2: anchor upload failed";
        return false;
    }
    return dr.launch(n_new, pos0, anchor, err);
}

bool Bridge::finish(int lane, int32_t* drafts, float* probs, std::string& err) {
    return p_->d[(size_t) lane]->finish(drafts, probs, err);
}
void Bridge::reset(int lane) { p_->d[(size_t) lane]->reset(); }
int64_t Bridge::ring_hi(int lane) const { return p_->d[(size_t) lane]->ring_pos; }
void Bridge::set_max_drafts(int n) {
    for (auto& dr : p_->d) dr->max_drafts = std::min(kDrafts, std::max(1, n));
}
bool Bridge::prepare(std::string& err) {
    for (auto& dr : p_->d)
        for (int n = 0; n <= kRows; ++n)
            if (!dr->capture(n, err)) return false;
    return true;
}
double Bridge::ms_gpu(int lane) const { return p_->d[(size_t) lane]->ms_gpu; }
long Bridge::rounds(int lane) const { return p_->d[(size_t) lane]->rounds; }

}  // namespace fnx::df2
