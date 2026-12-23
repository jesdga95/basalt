// src/models/qwen4exp/kernels/loop_adaptive.cu - Qwen4's adaptive gear for the shared looped adapter (see
// basalt/models/qwen4exp/kernels/loop_adaptive.hpp).
#include "basalt/models/qwen4exp/kernels/loop_adaptive.hpp"

#include "basalt/model/loop/schedule.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "basalt/models/qwen4exp/kernels/kv_k8v5.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <mutex>
#include <string>
#include <vector>

namespace basalt::kernels {

// ================================ ADAPTIVE GATE ================================

// The 4-stream Hyper-Connection unit-residual syndrome of one token.
// h is [t][hc][n_embd]; syn[t] = hc - ||sum_c u_c||^2 / hc, with u_c the unit vector of stream c (range [0, hc]).
// Launch: grid(n_tok), block(256).
__global__ void loop_hc_syndrome_kernel(const float* __restrict__ h, float* __restrict__ syn, int n_embd, int hc) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float red[256];
    float inv[8];
    const int streams = hc < 8 ? hc : 8;
    for (int c = 0; c < streams; ++c) {
        const float* row = h + ((size_t) t * (size_t) hc + (size_t) c) * (size_t) n_embd;
        float ss = 0.0f;
        for (int j = tid; j < n_embd; j += blockDim.x) ss += row[j] * row[j];
        red[tid] = ss;
        __syncthreads();
        for (int w = blockDim.x / 2; w > 0; w >>= 1) {
            if (tid < w) red[tid] += red[tid + w];
            __syncthreads();
        }
        inv[c] = 1.0f / (sqrtf(red[0]) + 1e-8f);
        __syncthreads();
    }
    float acc = 0.0f;
    for (int j = tid; j < n_embd; j += blockDim.x) {
        float sv = 0.0f;
        for (int c = 0; c < streams; ++c)
            sv += h[((size_t) t * (size_t) hc + (size_t) c) * (size_t) n_embd + (size_t) j] * inv[c];
        acc += sv * sv;
    }
    red[tid] = acc;
    __syncthreads();
    for (int w = blockDim.x / 2; w > 0; w >>= 1) {
        if (tid < w) red[tid] += red[tid + w];
        __syncthreads();
    }
    if (tid == 0) syn[t] = (float) hc - red[0] / (float) hc;
}

// Per-token pick of the pass output: R_p0 at one pass, R_p1 at two, else the last pass's rows stay.
// Launch: grid(n_tok), block(256). R, R_p0, R_p1 are [n_tok, hc_dim].
__global__ void loop_gate_select_kernel(float* __restrict__ R, const float* __restrict__ R_p0,
                                        const float* __restrict__ R_p1, const float* __restrict__ syn, float tau1,
                                        float tau2, int hc_dim, int passes) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const float* src = nullptr;
    if (syn[t] <= tau1) {
        src = R_p0 + (size_t) t * (size_t) hc_dim;
    } else if (passes >= 3 && syn[gridDim.x + t] <= tau2) {
        src = R_p1 + (size_t) t * (size_t) hc_dim;
    }
    if (src == nullptr) return;
    float* dst = R + (size_t) t * (size_t) hc_dim;
    for (int j = tid; j < hc_dim; j += blockDim.x) dst[j] = src[j];
}

namespace {

struct LoopGateStats {
    std::mutex mu;
    int64_t tokens = 0, passes_sum = 0, p1 = 0, p2 = 0, p3 = 0, calls = 0;
    std::vector<float> cal1, cal2;
};

LoopGateStats& gate_stats() {
    static LoopGateStats s;
    return s;
}

}  // namespace

void loop_gate_syndrome(const float* h, float* syn, int n_tok, int n_embd, int hc, void* stream) {
    if (n_tok <= 0 || hc <= 0 || n_embd <= 0) return;
    loop_hc_syndrome_kernel<<<(unsigned) n_tok, 256, 0, static_cast<cudaStream_t>(stream)>>>(h, syn, n_embd, hc);
}

void loop_gate_select(float* R, const float* R_p0, const float* R_p1, const float* syn, float tau1, float tau2,
                      int n_tok, int hc_dim, int passes, void* stream) {
    if (n_tok <= 0 || hc_dim <= 0 || passes < 2) return;
    loop_gate_select_kernel<<<(unsigned) n_tok, 256, 0, static_cast<cudaStream_t>(stream)>>>(R, R_p0, R_p1, syn, tau1,
                                                                                              tau2, hc_dim, passes);
}

void loop_gate_reset() {
    LoopGateStats& st = gate_stats();
    std::lock_guard<std::mutex> lock(st.mu);
    st.tokens = st.passes_sum = st.p1 = st.p2 = st.p3 = st.calls = 0;
    st.cal1.clear();
    st.cal2.clear();
}

void loop_gate_observe(const basalt::model::loop::Config& c, const float* syn, int n_tok) {
    if (!c.adaptive || n_tok <= 0 || (c.cal_dump.empty() && c.stats_path.empty())) return;
    std::vector<float> h((size_t) 2 * (size_t) n_tok);
    if (cudaMemcpy(h.data(), syn, h.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return;
    LoopGateStats& st = gate_stats();
    std::lock_guard<std::mutex> lock(st.mu);
    for (int t = 0; t < n_tok; ++t) {
        const float s1 = h[(size_t) t], s2 = h[(size_t) n_tok + (size_t) t];
        const int pass = c.decide_pass(s1, s2);
        ++st.tokens;
        st.passes_sum += pass;
        if (pass <= 1) ++st.p1;
        else if (pass == 2) ++st.p2;
        else ++st.p3;
        if (!c.cal_dump.empty() && st.cal1.size() < 20000) {
            st.cal1.push_back(s1);
            st.cal2.push_back(s2);
        }
    }
    ++st.calls;
    if (!c.cal_dump.empty()) {
        std::string txt = "{\"s1\":[";
        const auto app = [&](const std::vector<float>& v, std::string& out) {
            char buf[32];
            for (size_t i = 0; i < v.size(); ++i) {
                std::snprintf(buf, sizeof buf, "%s%.6g", i ? "," : "", (double) v[i]);
                out += buf;
            }
        };
        app(st.cal1, txt);
        txt += "],\"s2\":[";
        app(st.cal2, txt);
        txt += "]}";
        std::ofstream(c.cal_dump, std::ios::trunc) << txt;
    }
    if (!c.stats_path.empty()) {
        char buf[512];
        std::snprintf(buf, sizeof buf,
                      "{ \"tokens\": %lld, \"passes_sum\": %lld, \"p1\": %lld, \"p2\": %lld, \"p3\": %lld, "
                      "\"calls\": %lld, \"mean_passes\": %.4f }",
                      (long long) st.tokens, (long long) st.passes_sum, (long long) st.p1, (long long) st.p2,
                      (long long) st.p3, (long long) st.calls,
                      st.tokens > 0 ? (double) st.passes_sum / (double) st.tokens : 0.0);
        std::ofstream(c.stats_path, std::ios::trunc) << buf << "\n";
    }
}

// ================================ THE 1x CACHE: STATE IMAGE ================================

namespace {

constexpr int kSnapDense = 0;   // a slot of the image (dense)
constexpr int kSnapBlock = 1;   // the block's own page (identity: the host copy, or a ring)
constexpr int kSnapTable = 2;   // the page table's physical page

struct LoopQsaSnapEntry {
    const uint8_t* src = nullptr;
    uint8_t* dst = nullptr;
    uint64_t page_bytes = 0;
    uint64_t src_stride = 0;   // bytes per page on the source side
    uint64_t dst_stride = 0;   // bytes per page on the destination side
    int src_kind = kSnapDense;
    int dst_kind = kSnapDense;
};

struct LoopQsaSnapArgs {
    LoopQsaSnapEntry e[8];
    int n = 0;
    const int32_t* page_table = nullptr;
    int64_t slots = 0;
    int64_t cell0 = 0;
    const int32_t* steps = nullptr;
    int step_stride = 0;
    int64_t page_size = 4;
    int64_t n_blocks = 0;   // the state's pages: a block past them has no page (nor a page-table entry)
    const float* tail_src = nullptr;
    float* tail_dst = nullptr;
    int64_t tail_floats = 0;
    // the indexer's pooled rows: the state's row is the block (its rows `state_stride` floats apart), the image's is
    // the slot (`pooled_floats` apart); `capture` says which side is the source
    const float* pooled_src = nullptr;
    float* pooled_dst = nullptr;
    int64_t state_stride = 0;
    int64_t pooled_floats = 0;
    int64_t pooled_rows = 0;
    bool capture = true;
    const int32_t* bpos_src = nullptr;
    int32_t* bpos_dst = nullptr;
};

__device__ __forceinline__ int64_t loop_snap_page(int kind, int64_t block, int64_t slot, const int32_t* table) {
    if (kind == kSnapDense) return slot;
    if (kind == kSnapBlock) return block;
    return table != nullptr ? (int64_t) table[block] : block;
}

// One block of the image per thread block; the image's slot s holds the block at the first token's block + s.
__global__ void loop_qsa_snap_kernel(const LoopQsaSnapArgs a) {
    const int64_t s = blockIdx.x;
    if (s >= a.slots) return;
    const int64_t first = a.steps != nullptr ? (int64_t) a.steps[kStepPos] : a.cell0;
    const int64_t block = first / a.page_size + s;
    for (int k = 0; k < a.n && block < a.n_blocks; ++k) {
        const LoopQsaSnapEntry& e = a.e[k];
        if (e.src == nullptr || e.dst == nullptr || e.page_bytes == 0) continue;
        const int64_t sp = loop_snap_page(e.src_kind, block, s, a.page_table);
        const int64_t dp = loop_snap_page(e.dst_kind, block, s, a.page_table);
        if (sp < 0 || dp < 0) continue;
        const uint8_t* src = e.src + (size_t) sp * (size_t) e.src_stride;
        uint8_t* dst = e.dst + (size_t) dp * (size_t) e.dst_stride;
        for (uint64_t off = threadIdx.x; off < e.page_bytes; off += blockDim.x) dst[off] = src[off];
    }
    if (s == 0) {
        if (a.tail_src != nullptr)
            for (int64_t j = threadIdx.x; j < a.tail_floats; j += blockDim.x) a.tail_dst[j] = a.tail_src[j];
        if (a.bpos_src != nullptr && threadIdx.x == 0) *a.bpos_dst = *a.bpos_src;
    }
    if (a.pooled_src != nullptr && block < a.pooled_rows) {
        const size_t state_row = (size_t) block * (size_t) a.state_stride, image_row = (size_t) s * (size_t) a.pooled_floats;
        const float* src = a.pooled_src + (a.capture ? state_row : image_row);
        float* dst = a.pooled_dst + (a.capture ? image_row : state_row);
        for (int64_t j = threadIdx.x; j < a.pooled_floats; j += blockDim.x) dst[j] = src[j];
    }
}

// The per-page arrays of a QSA state, by format: read side, write side and each page's bytes.
struct QsaSnapLayout {
    int n = 0;
    const void* rd[4] = {};
    void* wr[4] = {};
    uint64_t page[4] = {};
};

QsaShapes snap_shapes(const core::ModelGeometry& g) {
    QsaShapes s = qsa_real_shapes();
    s.n_head = g.n_head;
    s.n_head_kv = g.n_head_kv;
    s.head_dim = g.head_dim;
    s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    s.idx_top_k = g.idx_top_k;
    s.idx_block = g.idx_block;
    s.n_rot = g.n_rot;
    return s;
}

QsaSnapLayout snap_layout(const core::QsaState& st, const core::ModelGeometry& g) {
    QsaSnapLayout l;
    const auto s = snap_shapes(g);
    const uint64_t pr = (uint64_t) s.n_head_kv * (uint64_t) s.page_size;
    const uint64_t code = pr * (uint64_t) s.head_dim;
    const uint64_t scale = pr * (uint64_t) (s.head_dim / KV_Q8_GROUP) * 2;
    const uint64_t q4 = pr * kv_q4_bytes_per_head((int) s.head_dim);
    const uint64_t k80 = pr * kv_k8v5_key_bytes_per_head((int) s.head_dim);
    const uint64_t q51 = pr * kv_k8v5_value_bytes_per_head((int) s.head_dim);
    const bool host = st.kv_mode != 0;
    if (st.kv_hybrid) {
        auto set = [&](int i, const void* rd, void* wr, uint64_t page) { l.rd[i] = rd; l.wr[i] = wr; l.page[i] = page; };
        l.n = 3;
        set(0, host ? st.host.k_q : (const void*) st.k_q, (void*) st.k_q, code);
        set(1, host ? st.host.k_scale : (const void*) st.k_scale, (void*) st.k_scale, scale);
        set(2, host ? st.host.v_q4 : (const void*) st.v_q4, (void*) st.v_q4, q4);
    } else if (st.kv_k8v5) {
        auto set = [&](int i, const void* rd, void* wr, uint64_t page) { l.rd[i] = rd; l.wr[i] = wr; l.page[i] = page; };
        l.n = 2;
        set(0, host ? st.host.k_q80 : (const void*) st.k_q80, (void*) st.k_q80, k80);
        set(1, host ? st.host.v_q51 : (const void*) st.v_q51, (void*) st.v_q51, q51);
    } else if (st.kv_q4) {
        auto set = [&](int i, const void* rd, void* wr, uint64_t page) { l.rd[i] = rd; l.wr[i] = wr; l.page[i] = page; };
        l.n = 2;
        set(0, host ? st.host.k_q4 : (const void*) st.k_q4, (void*) st.k_q4, q4);
        set(1, host ? st.host.v_q4 : (const void*) st.v_q4, (void*) st.v_q4, q4);
    } else if (st.kv_int8) {
        auto set = [&](int i, const void* rd, void* wr, uint64_t page) { l.rd[i] = rd; l.wr[i] = wr; l.page[i] = page; };
        l.n = 4;
        set(0, host ? st.host.k_q : (const void*) st.k_q, (void*) st.k_q, code);
        set(1, host ? st.host.v_q : (const void*) st.v_q, (void*) st.v_q, code);
        set(2, host ? st.host.k_scale : (const void*) st.k_scale, (void*) st.k_scale, scale);
        set(3, host ? st.host.v_scale : (const void*) st.v_scale, (void*) st.v_scale, scale);
    } else {
        auto set = [&](int i, const void* rd, void* wr, uint64_t page) { l.rd[i] = rd; l.wr[i] = wr; l.page[i] = page; };
        l.n = 2;
        set(0, host ? st.host.k_pool : (const void*) st.k_pool, (void*) st.k_pool, code * 2);
        set(1, host ? st.host.v_pool : (const void*) st.v_pool, (void*) st.v_pool, code * 2);
    }
    return l;
}

uint64_t qsa_image_bytes(const core::QsaState& st, const core::ModelGeometry& g, int64_t max_tok) {
    if (st.max_cells <= 0) return 0;
    const auto s = snap_shapes(g);
    const QsaSnapLayout l = snap_layout(st, g);
    const int64_t slots = max_tok / std::max<int64_t>(s.page_size, 1) + 2;
    uint64_t page = 0;
    for (int i = 0; i < l.n; ++i) page += l.page[i];
    return (uint64_t) slots * page + (uint64_t) (s.idx_block - 1) * (uint64_t) s.idx_dim * 4 +
            (uint64_t) slots * (uint64_t) s.idx_dim * 4 + 4;
}

}  // namespace

LoopStateImage loop_state_image_bytes(const core::ModelGeometry& g, const core::SessionState& ss,
                                     const basalt::model::loop::Config& c, int64_t layer_lo, int64_t layer_hi,
                                     int64_t max_tok) {
    LoopStateImage out;
    const int64_t I = std::max<int64_t>(g.qsa_interval, 1);
    const int64_t lo = std::max<int64_t>(layer_lo, c.core_lb), hi = std::min<int64_t>(layer_hi, c.core_le);
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * (uint64_t) g.ssm_v_heads * (uint64_t) g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (uint64_t) (g.ssm_d_conv - 1);
    for (int64_t l = std::max<int64_t>(lo, 0); l < std::min<int64_t>(hi, g.n_layers); ++l) {
        if ((l % I) == (I - 1)) out.qsa += qsa_image_bytes(ss.qsa_states[l / I], g, max_tok);
        else out.gdn += gdn_floats * 4;
    }
    return out;
}

namespace {

bool loop_state_copy(const core::SessionState& ss, const core::ModelGeometry& g, const basalt::model::loop::Config& c,
                     int64_t layer_lo, int64_t layer_hi, int64_t cell0, const int32_t* steps, int step_stride,
                     int n_tok, int64_t max_tok, void* gdn_img, void* qsa_img, bool capture, cudaStream_t cs,
                     std::string& err) {
    if (n_tok <= 0) return true;
    const int64_t I = std::max<int64_t>(g.qsa_interval, 1);
    const int64_t lo = std::max<int64_t>(layer_lo, c.core_lb), hi = std::min<int64_t>(layer_hi, c.core_le);
    const auto s = snap_shapes(g);
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * (uint64_t) g.ssm_v_heads * (uint64_t) g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (uint64_t) (g.ssm_d_conv - 1);
    uint8_t* gimg = static_cast<uint8_t*>(gdn_img);
    int gi = 0;
    for (int64_t l = std::max<int64_t>(lo, 0); l < std::min<int64_t>(hi, g.n_layers); ++l) {
        if ((l % I) == (I - 1)) continue;
        const int64_t ord = l - l / I;
        const size_t row = (size_t) (ord - ss.gdn_ord0);
        void* row_p = (void*) (ss.gdn_state + row * gdn_floats);
        void* img_p = gimg + (size_t) gi * gdn_floats * 4;
        const cudaError_t e = cudaMemcpyAsync(capture ? img_p : row_p, capture ? row_p : img_p, gdn_floats * 4,
                                             cudaMemcpyDeviceToDevice, cs);
        if (e != cudaSuccess) { err = std::string("loop cache: GDN snapshot copy: ") + cudaGetErrorString(e); return false; }
        ++gi;
    }
    uint8_t* qimg = static_cast<uint8_t*>(qsa_img);
    const int64_t max_slots = max_tok / std::max<int64_t>(s.page_size, 1) + 2;
    const int64_t want = steps != nullptr ? std::min<int64_t>(max_slots, n_tok + 2)
                                          : std::min<int64_t>(max_slots, (cell0 % s.page_size + n_tok + s.page_size - 1) / s.page_size);
    for (int64_t l = std::max<int64_t>(lo, 0); l < std::min<int64_t>(hi, g.n_layers); ++l) {
        if ((l % I) != (I - 1)) continue;
        const core::QsaState& st = ss.qsa_states[l / I];
        const uint64_t bytes = qsa_image_bytes(st, g, max_tok);
        if (st.max_cells <= 0) continue;
        LoopQsaSnapArgs a{};
        a.page_table = st.page_table;
        a.slots = want;
        a.cell0 = cell0;
        a.steps = steps;
        a.step_stride = step_stride;
        a.page_size = std::max<int64_t>(s.page_size, 1);
        a.n_blocks = st.n_pages > 0 ? st.n_pages : INT64_MAX;
        a.capture = capture;
        const QsaSnapLayout lay = snap_layout(st, g);
        uint64_t arr_off = 0;
        for (int i = 0; i < lay.n; ++i) {
            LoopQsaSnapEntry& e = a.e[a.n++];
            e.page_bytes = lay.page[i];
            if (capture) {
                e.src = (const uint8_t*) lay.rd[i];
                e.dst = qimg + arr_off;
                e.src_kind = st.kv_mode == 0 ? kSnapTable : kSnapBlock;
                e.src_stride = lay.page[i];   // page_mul is in the identity table's entries, not in the stride
                e.dst_kind = kSnapDense;
                e.dst_stride = lay.page[i];
            } else {
                e.src = qimg + arr_off;
                e.src_kind = kSnapDense;
                e.src_stride = lay.page[i];
                e.dst_kind = st.kv_mode == 0 ? kSnapTable : kSnapBlock;
                // streamed: the host copy, by block, is the authority the capture read; VRAM holds only the slots
                e.dst = (uint8_t*) (st.kv_mode == 0 ? lay.wr[i] : const_cast<void*>(lay.rd[i]));
                e.dst_stride = lay.page[i];
                if (st.kv_mode != 0 && lay.wr[i] != nullptr && a.n < 8) {   // the resident slot is stale too
                    LoopQsaSnapEntry& sl = a.e[a.n++];
                    sl.page_bytes = lay.page[i];
                    sl.src = qimg + arr_off;
                    sl.src_kind = kSnapDense;
                    sl.src_stride = lay.page[i];
                    sl.dst = (uint8_t*) lay.wr[i];
                    sl.dst_kind = kSnapTable;
                    sl.dst_stride = lay.page[i];
                }
            }
            arr_off += (uint64_t) max_slots * lay.page[i];
        }
        const float* img_tail = (const float*) (qimg + arr_off);
        const uint64_t tail_off = (uint64_t) (s.idx_block - 1) * (uint64_t) s.idx_dim;
        const float* img_pooled = img_tail + tail_off;
        const int32_t* img_bpos = (const int32_t*) (img_pooled + (uint64_t) max_slots * (uint64_t) s.idx_dim);
        if (capture) {
            a.tail_src = st.idx_tail; a.tail_dst = const_cast<float*>(img_tail);
            a.pooled_src = st.idx_pooled; a.pooled_dst = const_cast<float*>(img_pooled);
            a.pooled_rows = st.idx_pooled_rows;
            a.bpos_src = st.idx_block_pos; a.bpos_dst = const_cast<int32_t*>(img_bpos);
        } else {
            a.tail_src = img_tail; a.tail_dst = st.idx_tail;
            a.pooled_src = img_pooled; a.pooled_dst = st.idx_pooled;
            a.pooled_rows = st.idx_pooled_rows;
            a.bpos_src = img_bpos; a.bpos_dst = st.idx_block_pos;
        }
        a.tail_floats = tail_off;
        a.state_stride = st.idx_pooled_stride;
        a.pooled_floats = s.idx_dim;
        const unsigned grid = (unsigned) std::max<int64_t>(want, 1);
        loop_qsa_snap_kernel<<<grid, 128, 0, cs>>>(a);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { err = std::string("loop cache: QSA snapshot kernel: ") + cudaGetErrorString(e); return false; }
        qimg += bytes;
    }
    return true;
}

}  // namespace

bool loop_state_capture(const core::SessionState& ss, const core::ModelGeometry& g, const basalt::model::loop::Config& c,
                        int64_t layer_lo, int64_t layer_hi, int64_t cell0, const int32_t* steps, int step_stride,
                        int n_tok, int64_t max_tok, void* gdn_img, void* qsa_img, void* stream, std::string& err) {
    return loop_state_copy(ss, g, c, layer_lo, layer_hi, cell0, steps, step_stride, n_tok, max_tok, gdn_img, qsa_img, true,
                           static_cast<cudaStream_t>(stream), err);
}

bool loop_state_restore(const core::SessionState& ss, const core::ModelGeometry& g, const basalt::model::loop::Config& c,
                        int64_t layer_lo, int64_t layer_hi, int64_t cell0, const int32_t* steps, int step_stride,
                        int n_tok, int64_t max_tok, const void* gdn_img, const void* qsa_img, void* stream,
                        std::string& err) {
    return loop_state_copy(ss, g, c, layer_lo, layer_hi, cell0, steps, step_stride, n_tok, max_tok,
                           const_cast<void*>(gdn_img), const_cast<void*>(qsa_img), false,
                           static_cast<cudaStream_t>(stream), err);
}

}  // namespace basalt::kernels
