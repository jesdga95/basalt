// prefill_qsa_lora_parity_test - the ENGINE's QSA half with the looped adapter's LoRAs, on synthetic weights:
// the numbers `Prefill::Run::Chunk::qsa` puts into the attention's rows and into `bo`, against a reference
// built from the same uploaded rows and the same int8 weight copies.
//
// What the kernel-level `qsa_prompt_lora_parity` cannot see is the composition inside `qsa.cpp`: `dense_proj`'s
// int8 products into the FP32 staging, the delta landing AFTER each projection through `lora()`, the single
// `r_narrow` into the BF16 pointers the attention and the hyper-connection read, and for the out projection the
// widening of the attention's FP16 rows (`loop_f16_rows`) feeding both the product's input and the delta, then
// narrowed once and copied into `bo`. The reference mirrors each contract as the kernels state it: the int8
// product is `q = rint(x / (amax / 127))` clamped to +-127 with the sum exact in int32, scaled once as
// `(float) sum * s_token * s_row` (prefill/i8_gemm.hpp); the delta is the `fmaf` chain in 256-wide chunks from 0,
// the chunks added in order, then onto the projected row (model/loop/kernels.cu:9); the narrowing is the `bf()`
// round-to-nearest-even bit trick (kernels_body.inc:18). Q and V are compared before any norm or rope touches
// them; `bo` is checked against the engine's own `attn_h` rows, so nothing here models the attention itself -
// it proves the staged route lands the right bits, not what the attention did with them.
//
// `bo` is compared in BOTH row layouts: `bo` is `N` wide where the hyper-connection reads it (`bo[t * N + d]`,
// kernels_body_hc.inc:608) and `check_all` gives `attn_output.weight` `n_embd` output rows, while the staged
// branch narrows and copies `T * ZV` elements with `lora()`'s row stride `ZV` - so the test reports the bad rows
// of each layout and is red only when neither matches, which says in one run whether the staging is right or
// the two widths disagree.
//
// Cases: the adapter with a LoRA on every target of one visit (the staged route selected), the same adapter with
// no LoRAs (the un-staged route: `StoreBF16`, no delta), and the same staged chunk at half the width, whose
// overlapping rows must match the wide run bitwise. Counters per case: bad rows and 1-ULP rows for q, v and bo,
// the worst ULP distance, the rows a delta moved, the widened rows against a host widen.
// The geometry is small (4 layers, layer 3 the QSA one), the weights synthetic int8 planes plus BF16 residency,
// the session and its QSA state from `session_init`, the chunk's input rows uploaded by hand.
// Needs a CUDA device (exit 77 without) and VRAM: it is a GPU test.
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/shape.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "basalt/models/qwen4exp/loop_hooks.hpp"
#include "basalt/model/loop/checkpoint.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/prefill/i8_gemm.hpp"
#include "models/qwen4exp/prefill/run.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

namespace {
namespace cpu = basalt::kernels::cpu;
namespace i8 = basalt::prefill::i8;
using basalt::core::LayerView;
using basalt::core::LoopAdapter;
using basalt::core::ModelGeometry;
using basalt::core::SessionState;
using basalt::core::WeightKind;
using basalt::core::WeightRef;
using basalt::core::WeightTable;
using basalt::prefill::Prefill;

constexpr int64_t LAYERS = 4, LAYER = 3, NEXP = 16, CHUNK = 256, CTX = 1024, RANK = 16;
constexpr int kNvfp4 = 40;
constexpr int kSets = 4;   // the sets the schedule references: (pass - 1) * core_len + i = 0..3 (passes=2, core_len=4, coda=0)

// the round-to-nearest-even narrow the engine's bf() does (kernels_body.inc:18)
uint16_t bfr(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
uint16_t hfr(float f) {
    const __half h = __float2half_rn(f);
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}
// GCC's -Werror=class-memaccess refuses to memcpy INTO a `__half` (its `__x` is protected, and the
// default constructor is not trivial), so the bits go through CUDA's own bit-preserving converters;
// the repo already does this in src/kernels/cuda/dequant_bf16.cu:21 and exl3_dequant.cuh:88
float hfv(uint16_t u) { return __half2float(__ushort_as_half(u)); }

void fill(std::vector<float>& v, uint64_t seed, float lo, float hi) {
    uint64_t s = seed * 2654435761ull + 1024u;
    for (float& x : v) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        x = lo + (hi - lo) * ((float) ((s >> 11) & 0xFFFFu) / 65536.f);
    }
}

// the pack's layout, process-wide (the Stager and the ring slots are sized from it at construction)
bool load_layout(int embd, int ff, std::string& err) {
    std::ostringstream t;
    t << "# experts v6: test\n";
    uint64_t off = 0;
    for (int64_t l = 0; l < LAYERS; ++l) {
        cpu::NativeFmt f;
        if (!cpu::native_fmt(kNvfp4, kNvfp4, embd, ff, f, err)) return false;
        t << l << ' ' << kNvfp4 << ' ' << kNvfp4 << ' ' << off << ' ' << f.bytes << '\n';
        off += f.bytes * NEXP;
    }
    return cpu::expert_layout_load_text(t.str(), LAYERS, NEXP, err, embd, ff);
}

// the plane accessors i8_gemm.hpp does not export: the codes are the plane itself, the rows are 16-byte
// padded, the scales follow. The test asserts this layout against plane_scales() at run time, so a
// disagreement between the two is a failed check rather than a wrong reference.
int64_t pld(int64_t cols) { return (cols + 15) / 16 * 16; }
const int8_t* pcodes(const void* plane) { return (const int8_t*) plane; }

// quantize `rows` rows of `cols` floats into an i8 plane exactly as i8_gemm's quantize does:
// s = amax / 127 over the row, q = rint(x / s) clamped to +-127, the codes 16-byte padded then the scales
void quant_rows(const std::vector<float>& x, int64_t rows, int64_t cols, void* plane) {
    const int64_t ld = pld(cols);
    int8_t* codes = (int8_t*) plane;
    float* scales = i8::plane_scales(plane, rows, cols);
    for (int64_t r = 0; r < rows; ++r) {
        float amax = 0.f;
        for (int64_t c = 0; c < cols; ++c) amax = std::max(amax, std::fabs(x[(size_t) r * cols + c]));
        // i8_rows.cuh:22-26: the stored scale is amax / 127, the code is rint of the value TIMES the
        // reciprocal 127 / amax - not of a division - and __float2int_rn rounds to nearest even, as
        // nearbyint does. The two forms differ in FP32, which is why the mirror uses the product.
        scales[r] = amax / 127.0f;
        const float inv = amax > 0.f ? 127.0f / amax : 0.f;
        for (int64_t c = 0; c < cols; ++c) {
            const float q = std::nearbyintf(x[(size_t) r * cols + c] * inv);
            codes[(size_t) r * ld + c] = (int8_t) std::max(-127.f, std::min(127.f, q));
        }
        for (int64_t c = cols; c < ld; ++c) codes[(size_t) r * ld + c] = 0;
    }
}

// one projection as the int8 product does it: the exact int32 sum of the two int8 planes, then
// ((float) sum * s_token) * s_row, stored FP32
void i8_product(const int8_t* xcodes, int64_t xld, const float* xscales, const int8_t* wcodes, int64_t wld,
                const float* wscales, int64_t T, int64_t K, int64_t Nout, std::vector<float>& y) {
    y.assign((size_t) T * Nout, 0.f);
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t o = 0; o < Nout; ++o) {
            long long sum = 0;
            for (int64_t c = 0; c < K; ++c)
                sum += (long long) xcodes[(size_t) t * xld + c] * (long long) wcodes[(size_t) o * wld + c];
            y[(size_t) t * Nout + o] = (float) sum * xscales[t] * wscales[o];
        }
    }
}

// a LoRA delta as loop_lora_rows does it: the A rows are fmaf chains of 256-wide chunks from 0, the chunks
// added in order; the out row is an fmaf chain over the rank added onto y with one FP32 add
void lora_delta(const float* a, const float* b, const std::vector<float>& x, int64_t T, int64_t in, int64_t out,
                int64_t rank, const std::vector<float>& y, std::vector<float>& y_out) {
    y_out = y;
    std::vector<float> ar((size_t) rank);
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t k = 0; k < rank; ++k) {
            float total = 0.f;
            for (int64_t c0 = 0; c0 < in; c0 += 256) {
                float chunk = 0.f;
                const int64_t c1 = std::min<int64_t>(in, c0 + 256);
                for (int64_t c = c0; c < c1; ++c)
                    chunk = std::fmaf(x[(size_t) t * in + c], a[(size_t) k * in + c], chunk);
                total = total + chunk;
            }
            ar[(size_t) k] = total;
        }
        for (int64_t o = 0; o < out; ++o) {
            float acc = 0.f;
            for (int64_t k = 0; k < rank; ++k) acc = std::fmaf(b[(size_t) o * rank + k], ar[(size_t) k], acc);
            y_out[(size_t) t * out + o] = y_out[(size_t) t * out + o] + acc;
        }
    }
}

// the ULP distance of two BF16 values read as ints, across the exponent zero
int ulp_dist(uint16_t a, uint16_t b) {
    const int sa = (a >> 15) & 1, sb = (b >> 15) & 1;
    if (sa == sb) return std::abs((int) (a & 0x7fffu) - (int) (b & 0x7fffu));
    return (int) (a & 0x7fffu) + (int) (b & 0x7fffu) + 1;
}
// compare a host reference (floats, row-major `refld` wide) against the engine's BF16 rows read with row
// stride `gotld`: counts the bad rows, the 1- and 2-ULP ones and the worst distance
void compare_narrow(const std::vector<float>& ref, int64_t refld, const std::vector<uint16_t>& got, int64_t gotld,
                    int64_t T, int64_t n, int64_t& bad, int64_t& ulp1, int64_t& ulp2, int64_t& worst) {
    bad = ulp1 = ulp2 = 0; worst = 0;
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t o = 0; o < n; ++o) {
            const uint16_t want = bfr(ref[(size_t) t * refld + o]);
            const uint16_t have = got[(size_t) t * gotld + o];
            if (want == have) continue;
            ++bad;
            const int d = ulp_dist(want, have);
            if (d == 1) ++ulp1;
            else if (d == 2) ++ulp2;
            if (d > worst) worst = d;
        }
    }
}
}  // namespace

// the row builder, in the befriending class's namespace, as tests/core/layout_check_test.cpp does it
namespace basalt::core {
struct WeightTableFixture {
    static WeightRef* row(WeightTable& t, const std::string& name) { return &t.table_[name]; }
};
}  // namespace basalt::core

namespace basalt::prefill {

struct PrefillQsaLoraParityTest {
    static int run() {
        int ndev = 0;
        if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
            std::printf("no CUDA device: skipped\n");
            std::setvbuf(stdout, nullptr, _IONBF, 0);   // a segfault must still show the last stage
            return 77;
        }
        std::string err;
        ModelGeometry g;
        // The kernels read the ACTIVE shape (prefill/common.hpp:36, sync_dims copies shape.hpp's active row
        // into N, ZV, NH), so the geometry must BE that row rather than a hand-picked width: Qwen4-35B-A3B's,
        // the one whose n_head is 8 * n_head_kv, which is what selects the BF16 (staged) QSA kernels.
        basalt::models::qwen4exp::active_shape_index_ref() = basalt::models::qwen4exp::kA3bShape;
        g.n_layers = LAYERS;
        g.n_embd = 2048; g.n_head = 16; g.n_head_kv = 2; g.head_dim = 256;
        g.ssm_v_heads = 32; g.ssm_conv_channels = 8192; g.ssm_value_dim = 4096;   // 128 * 32, 2*128*16 + 128*32
        g.n_ff = 512; g.hc_lr = 256;
        g.n_expert = NEXP;
        if (!load_layout((int) g.n_embd, (int) g.n_ff, err)) {
            std::printf("FAIL: layout: %s\n", err.c_str());
            return 1;
        }
        const int64_t N = g.n_embd, ZV = g.n_head * g.head_dim, KVH = g.n_head_kv * g.head_dim;
        const int64_t IDXD = g.idx_key_dim, IDXQ = 4 * IDXD;
        // the ten tensors `Chunk::qsa` reads, host first: the int8 planes the products use and the resident
        // BF16 / FP32 forms. The six projections are int8; the four norms are FP32 vectors.
        const char* names[10] = {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                                 "indexer.k_proj.weight", "indexer.q_proj.weight", "attn_q_norm.weight",
                                 "attn_k_norm.weight", "indexer.q_norm.weight", "indexer.k_norm.weight"};
        const int64_t outw[10] = {2 * ZV, KVH, KVH, N, IDXD, IDXQ, 1, 1, 1, 1};   ///< ne1: the output rows
        const int64_t inw[10] = {N, N, N, ZV, N, N, g.head_dim, g.head_dim, IDXD, IDXD};   ///< ne0: the input width
        WeightTable wt;
        std::vector<void*> dev;   // [2 * i] the resident form, [2 * i + 1] the int8 plane (projections only)
        std::vector<std::vector<float>> val(10);
        std::vector<std::vector<int8_t>> codes(10);
        std::vector<std::vector<uint16_t>> bfh(10);
        for (int i = 0; i < 10; ++i) {
            const int64_t n = inw[i] * outw[i];
            val[i].resize((size_t) n);
            if (i < 6) { fill(val[i], 61u + 11u * (uint64_t) i, -0.02f, 0.02f); codes[i].assign(i8::plane_bytes(outw[i], inw[i]), 0); quant_rows(val[i], outw[i], inw[i], codes[i].data()); }
            else { for (float& x : val[i]) x = 1.f; }
            bfh[i].resize((size_t) n);
            for (int64_t k = 0; k < n; ++k) bfh[i][(size_t) k] = bfr(val[i][(size_t) k]);
            void* dbf = nullptr; void* di8 = nullptr;
            const size_t nres = i < 6 ? bfh[i].size() * 2 : val[i].size() * 4;
            if (cudaMalloc(&dbf, nres) != cudaSuccess ||
                (i < 6 && cudaMalloc(&di8, codes[i].size()) != cudaSuccess)) {
                std::printf("FAIL: weight device buffers: %s\n", cudaGetErrorString(cudaGetLastError()));
                return 1;
            }
            const bool ok = cudaMemcpy(dbf, i < 6 ? (const void*) bfh[i].data() : (const void*) val[i].data(),
                                       nres, cudaMemcpyHostToDevice) == cudaSuccess &&
                            (i >= 6 || cudaMemcpy(di8, codes[i].data(), codes[i].size(), cudaMemcpyHostToDevice) == cudaSuccess);
            if (!ok) { std::printf("FAIL: weight upload\n"); return 1; }
            dev.push_back(dbf);
            if (i < 6) dev.push_back(di8);
            WeightRef& r = *basalt::core::WeightTableFixture::row(wt, "blk." + std::to_string(LAYER) + "." + names[i]);
            r.ne0 = inw[i]; r.ne1 = outw[i]; r.elements = (uint64_t) inw[i] * outw[i];
            r.kind = i < 6 ? WeightKind::Bf16InF32 : WeightKind::F32;
            r.bytes = (uint64_t) r.elements * (i < 6 ? 2u : 4u);
            r.data = dbf;
            if (i < 6) { r.i8 = di8; r.i8_scales = i8::plane_scales(di8, outw[i], inw[i]); }
        }
        int64_t checks = 0, fails = 0;
        std::vector<uint16_t> wide_q, wide_v, wide_b;   // case 0's rows, for the width and no-LoRA cases
    void* sbuf = nullptr;   // hoisted above the case loop: destroyed after each body, so the
    cudaStream_t cs = nullptr;   // engine's release() (which syncs the init stream) sees it alive
        for (int case_i : {0, 1, 2}) {   // case 0 first: the order experiment that localized
            // `invalid resource handle` to a previous case's cleanup (Prefill::release() syncing a
            // destroyed `cs`); the engine checkpoints named it, the teardown order fixed it
            // the adapter: every target of one visit's set, as prefill_layout_test attaches them; the widths
            // mirror loop/hooks.cpp:30-33. Case 1 keeps the adapter and drops its LoRAs.
            basalt::model::loop::Checkpoint ck;
            basalt::model::loop::Config& lc = ck.cfg;
            lc.passes = 2; lc.n_layers = LAYERS; lc.core_lb = 0; lc.core_le = LAYERS; lc.coda = 0; lc.n_slots = 1;
            ck.gs.resize(lc.passes - 1);   // gs and gm are per pass ([pass - 1]), not per set (checkpoint.hpp:59)
            ck.gm.resize(lc.passes - 1);
            const int64_t in_of[basalt::core::kLoopTargets] = {N, N, N, N, g.ssm_value_dim, N, N, N, ZV, N, N, N, g.n_ff};
            const int64_t out_of[basalt::core::kLoopTargets] = {g.ssm_conv_channels, g.ssm_value_dim, g.ssm_v_heads,
                g.ssm_v_heads, N, 2 * ZV, KVH, KVH, N, NEXP, g.n_ff, g.n_ff, N};
            if (case_i != 1)
                for (int set = 0; set < kSets; ++set)
                    for (int t = 0; t < basalt::core::kLoopTargets; ++t) {
                        basalt::model::loop::HostLora h;
                        h.set = set; h.target = t; h.rank = RANK;
                        h.a.assign((size_t) RANK * in_of[t], 0.f);
                        h.b.assign((size_t) out_of[t] * RANK, 0.f);
                        fill(h.a, 71u + 7u * (uint64_t) t + 101u * (uint64_t) set, -0.02f, 0.02f);
                        fill(h.b, 97u + 7u * (uint64_t) t + 101u * (uint64_t) set, -0.02f, 0.02f);
                        ck.loras.push_back(std::move(h));
                    }
            // the host copies the reference uses: the LoRA of a set and target, as uploaded
            auto host_a = [&](int set, int target) -> const float* {
                for (const auto& h : ck.loras) if (h.set == set && h.target == target) return h.a.data();
                return nullptr;
            };
            auto host_b = [&](int set, int target) -> const float* {
                for (const auto& h : ck.loras) if (h.set == set && h.target == target) return h.b.data();
                return nullptr;
            };
            LoopAdapter loop;
            if (!loop.upload(ck, err)) { std::printf("FAIL: loop adapter: %s\n", err.c_str()); return 1; }
            {   // inner scope: Prefill / ExpertCache / LoopAdapter destruct at its close, below,
                // while cs is still alive, so release()'s stream syncs hit a live stream
            const int64_t chunk = case_i == 2 ? CHUNK / 2 : CHUNK;   // the width-invariance case runs half
            const uint64_t sbytes = basalt::core::session_bytes(g, CTX, g.n_expert_used, 0, LAYERS, &loop);
            sbuf = nullptr;
            if (cudaMalloc(&sbuf, (size_t) sbytes) != cudaSuccess) {
                std::printf("FAIL: the session arena (%lld B): %s\n", (long long) sbytes,
                            cudaGetErrorString(cudaGetLastError()));
                return 1;
            }
            SessionState ss;
            if (basalt::core::session_init(g, CTX, g.n_expert_used, sbuf, ss, 0, LAYERS, &loop) == 0) {
                std::printf("FAIL: session_init\n"); return 1;
            }
            ss.loop = loop.on() ? &loop : nullptr;
            ss.k = g.n_expert_used;
            // the cache and the residency map: qsa runs no experts, but init sizes its ring from the layout
            basalt::core::ExpertCache cache;
            const int64_t blob = (int64_t) cpu::expert_layout().max_blob;
            if (!cache.open(1, LAYERS, NEXP, blob, err)) { std::printf("FAIL: cache: %s\n", err.c_str()); return 1; }
            std::vector<int32_t> host_res((size_t) LAYERS * NEXP, -1);
            cs = nullptr;
            if (cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking) != cudaSuccess) {
                std::printf("FAIL: the stream\n"); return 1;
            }
            // the chunk's input rows, uploaded by hand into the engine's own buffers: FP16 for the int8
            // products and the FP32 image the deltas read. The PLE stays off, so no token_embd tensor is read.
            std::vector<float> xin((size_t) chunk * N);
            fill(xin, 31u, -1.f, 1.f);
            std::vector<uint16_t> xh((size_t) chunk * N);
            std::vector<float> xf((size_t) chunk * N);
            for (size_t i = 0; i < xh.size(); ++i) { xh[i] = hfr(xin[i]); xf[i] = hfv(xh[i]); }
            std::vector<float> emb_rows((size_t) CTX * N, 0.f);
            std::vector<const float*> row_ptr((size_t) CTX);
            for (int64_t p = 0; p < CTX; ++p) row_ptr[(size_t) p] = emb_rows.data() + (size_t) p * N;
            std::vector<int64_t> tokens((size_t) chunk, 7);
            Prefill p;
            p.embd_rows = row_ptr.data();
            if (!p.init(wt, g, ss, nullptr, &cache, host_res.data(), chunk, (void*) cs, err, nullptr, 0)) {
                std::printf("FAIL: init: %s\n", err.c_str()); return 1;
            }
            const bool lora_route = p.impl_->qsa_staging;
            const bool o_staged = p.impl_->bo_f32 != nullptr;
            Prefill::Run r(p, tokens.data(), chunk, 0, err);
            // the shapes Run::execute() copies in; qsa's kernels read them, so they must be set by hand
            r.s.n_head = g.n_head; r.s.n_head_kv = g.n_head_kv; r.s.head_dim = g.head_dim;
            r.s.idx_n_head = g.idx_q_heads; r.s.idx_dim = IDXD; r.s.idx_block = g.idx_block;
            r.s.idx_top_k = g.idx_top_k; r.s.n_rot = g.n_rot;   // what Run::execute() copies in (run.cpp:26-28);
            // page_size stays the shape the member starts from (kernels/qsa.hpp:112), which execute() leaves alone
            Prefill::Run::Chunk ch(r, 0);
            ch.steps = basalt::core::loop_steps(g, ss.loop, ch.LB, ch.LE);
            // the visit that has a LoRA set is the one the staged route proves: the base visit carries
            // lora = -1 (schedule.cpp only sets a visit's lora in the core's extra passes and the coda,
            // and coda = 0 here), so the base visit would run the staged route with no delta at all.
            size_t visit = 0;
            while (visit < ch.steps.size() && !(ch.steps[visit].layer == LAYER && ch.steps[visit].lora >= 0)) ++visit;
            if (visit == ch.steps.size()) { std::printf("FAIL: no visit of layer %lld with a LoRA set\n", (long long) LAYER); return 1; }
            ch.cur = &ch.steps[visit];
            if (ch.cur->qsa_slot < 0 || ch.cur->qsa_slot >= (int64_t) ss.qsa_alloc) {
                std::printf("FAIL: the visit's QSA slot %lld is outside the session's %lld\n",
                            (long long) ch.cur->qsa_slot, (long long) ss.qsa_alloc);
                return 1;
            }
            if (!ch.inputs()) { std::printf("FAIL: inputs: %s\n", err.c_str()); return 1; }
            Prefill::Impl& m = ch.m;
            if (cudaMemcpyAsync(m.mixed_h, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice, cs) != cudaSuccess ||
                cudaMemcpyAsync(m.mixed, xf.data(), xf.size() * 4, cudaMemcpyHostToDevice, cs) != cudaSuccess) {
                std::printf("FAIL: the input rows\n"); return 1;
            }
            m.mixed32_ok = true;
            if (cudaStreamSynchronize(cs) != cudaSuccess) { std::printf("FAIL: row upload sync\n"); return 1; }
            const LayerView v(wt, LAYER);
            err.clear();
            const bool ran = ch.qsa(v);
            if (!ran || cudaStreamSynchronize(cs) != cudaSuccess) {
                std::printf("FAIL: qsa: %s / %s\n", err.c_str(), cudaGetErrorString(cudaGetLastError()));
                return 1;
            }
            // what the engine wrote: the narrowed q and v, the out rows, the attention's FP16 rows and,
            // when staged, their widened image
            std::vector<uint16_t> qf((size_t) chunk * 2 * ZV), vb((size_t) chunk * KVH), bo((size_t) chunk * ZV),
                ah((size_t) chunk * ZV);
            std::vector<float> ahf32((size_t) chunk * ZV);
            bool dl_ok = true, bo_wide_ok = true;
            // each copy named, so a failed one says which engine pointer it was
            const struct { const char* what; const void* src; void* dst; size_t bytes; } copies[6] = {
                {"Qfb", m.Qfb, qf.data(), qf.size() * 2}, {"Vb", m.Vb, vb.data(), vb.size() * 2},
                // bo is N wide where the hyper-connection reads it, so read T * N rows; the ZV-wide copy
                // the staged branch makes reaches past that, which is what the second guard below measures
                {"bo", m.bo, bo.data(), (size_t) chunk * N * 2},
                {"bo_wide", m.bo, bo.data(), o_staged ? bo.size() * 2 : 0},
                {"attn_h", m.attn_h, ah.data(), ah.size() * 2},
                {"attn_h_f32", o_staged ? (const void*) m.attn_h_f32 : ahf32.data(), ahf32.data(),
                 o_staged ? ahf32.size() * 4 : 0},
            };
            for (const auto& c : copies) {
                if (!c.bytes) continue;
                if (cudaMemcpy(c.dst, c.src, c.bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
                    if (c.what[0] == 'b' && c.what[1] == 'o' && c.what[2] == '_') {
                        bo_wide_ok = false;   // the probe: the ZV-wide copy did not land
                        cudaGetLastError();   // clear it, the run continues
                        continue;
                    }
                    dl_ok = false;
                    break;
                }
            }
            if (!dl_ok) { std::printf("FAIL: readback\n"); return 1; }
            // the reference, from the same int8 copies and the same rows
            std::vector<int8_t> xplane((size_t) i8::plane_bytes(chunk, N), 0);
            quant_rows(xf, chunk, N, xplane.data());
            const int8_t* xc = pcodes(xplane.data());
            const float* xs = i8::plane_scales(xplane.data(), chunk, N);
            std::vector<std::vector<float>> proj(4);
            for (int i = 0; i < 3; ++i)
                i8_product(xc, pld(N), xs, pcodes(codes[i].data()), pld(inw[i]),
                           i8::plane_scales(codes[i].data(), outw[i], inw[i]), chunk, inw[i], outw[i], proj[i]);
            // the attention's rows feed the out product as FP16, quantized the way i8_gemm quantizes them
            std::vector<float> ahf((size_t) chunk * ZV);
            for (size_t i = 0; i < ahf.size(); ++i) ahf[i] = hfv(ah[i]);
            std::vector<int8_t> ahplane((size_t) i8::plane_bytes(chunk, ZV), 0);
            quant_rows(ahf, chunk, ZV, ahplane.data());
            i8_product(pcodes(ahplane.data()), pld(ZV), i8::plane_scales(ahplane.data(), chunk, ZV),
                       pcodes(codes[3].data()), pld(inw[3]), i8::plane_scales(codes[3].data(), outw[3], inw[3]),
                       chunk, ZV, N, proj[3]);
            // the deltas, from the same host values the adapter uploaded: q and v read the FP32 input rows,
            // the out delta the widened attention rows (or their FP16 values when not staged)
            const bool dl = case_i != 1;
            const int lora_set = (int) ch.cur->lora;   // the visit's set: the engine's Adapter::lora reads the same index
            std::vector<float> ref_qf = proj[0], ref_vb = proj[2], ref_bo = proj[3];
            if (dl) {
                std::vector<float> tmp;
                lora_delta(host_a(lora_set, basalt::core::kLoopQ), host_b(lora_set, basalt::core::kLoopQ), xf, chunk, N, 2 * ZV,
                           RANK, proj[0], tmp); ref_qf = std::move(tmp);
                lora_delta(host_a(lora_set, basalt::core::kLoopV), host_b(lora_set, basalt::core::kLoopV), xf, chunk, N, KVH,
                           RANK, proj[2], tmp); ref_vb = std::move(tmp);
                std::vector<float> ahw = o_staged ? ahf32 : ahf;
                lora_delta(host_a(lora_set, basalt::core::kLoopO), host_b(lora_set, basalt::core::kLoopO), ahw, chunk, ZV, N,
                           RANK, proj[3], tmp); ref_bo = std::move(tmp);
            }
            int64_t bq, bq1, bv, bv1, bb, bb1, bworst, bb2, bb2u, bw2, d1 = 0, d2 = 0, d3 = 0, d4 = 0;
            // the plane layout the reference assumes: the scales sit right after the padded codes
            if (i8::plane_scales(xplane.data(), chunk, N) != (float*) ((uint8_t*) xplane.data() + pld(N) * chunk)) {
                std::printf("FAIL: the i8 plane layout differs from the reference's assumption\n");
                return 1;
            }
            compare_narrow(ref_qf, 2 * ZV, qf, 2 * ZV, chunk, 2 * ZV, bq, bq1, d1, d2);
            compare_narrow(ref_vb, KVH, vb, KVH, chunk, KVH, bv, bv1, d3, d4);
            compare_narrow(ref_bo, N, bo, N, chunk, N, bb, bb1, d1, bworst);
            if (bo_wide_ok) compare_narrow(ref_bo, N, bo, ZV, chunk, N, bb2, bb2u, d2, bw2);   // the other stride
            else { bb2 = -1; }
            ++checks;
            const int64_t bq_ = bq, bq1_ = bq1, bv_ = bv, bv1_ = bv1, bb_ = bb, bb1_ = bb1, bworst_ = bworst;
            int64_t widen_bad = 0;
            if (o_staged) {   // the widened rows must equal a host widen, element for element
                for (int64_t i = 0; i < chunk * ZV; ++i)
                    if (ahf32[(size_t) i] != hfv(ah[(size_t) i])) ++widen_bad;
                ++checks;
            }
            const bool red = bq_ || bq1_ || bv_ || bv1_ || (bb_ && bb2) || widen_bad;   // bo red only if both layouts fail
            ++checks;
            fails += red ? 1 : 0;
            std::printf("  case %d chunk=%lld lora_route=%d o_staged=%d  q bad=%lld ulp1=%lld  v bad=%lld ulp1=%lld"
                        "  bo bad(N)=%lld ulp1=%lld bad(ZV)=%lld worst_ulp=%lld  widen_bad=%lld %s\n",
                        case_i, (long long) chunk, (int) lora_route, (int) o_staged,
                        (long long) bq_, (long long) bq1_, (long long) bv_, (long long) bv1_,
                        (long long) bb_, (long long) bb1_, (long long) bb2, (long long) bworst_,
                        (long long) widen_bad, red ? "FAIL" : "");
            if (case_i == 0) { wide_q = qf; wide_v = vb; wide_b = bo; }
            if (case_i == 1 && !wide_q.empty()) {   // a LoRA-free run must move exactly the rows a delta touched
                int64_t moved_q = 0, moved_v = 0, moved_b = 0;
                for (size_t i = 0; i < wide_q.size(); ++i) if (wide_q[i] != qf[i]) ++moved_q;
                for (size_t i = 0; i < wide_v.size(); ++i) if (wide_v[i] != vb[i]) ++moved_v;
                for (size_t i = 0; i < wide_b.size(); ++i) if (wide_b[i] != bo[i]) ++moved_b;
                ++checks;
                const bool nothing = moved_q == 0 && moved_v == 0 && moved_b == 0;
                fails += nothing ? 1 : 0;
                std::printf("  case 1 (no LoRAs) rows a delta moved: q=%lld v=%lld bo=%lld %s\n",
                            (long long) moved_q, (long long) moved_v, (long long) moved_b, nothing ? "FAIL" : "");
            }
            if (case_i == 2 && !wide_q.empty()) {   // half the width, the same first rows, bitwise
                int64_t dif_q = 0, dif_v = 0, dif_b = 0;
                // bo's own rows are chunk * N (what the hyper-connection reads, bo[t * N + d]); the
                // rest of the ZV-wide vector is the copy tail / the next case's readback, not a row
                const size_t hq = (size_t) chunk * 2 * ZV, hv = (size_t) chunk * KVH, hb = (size_t) chunk * N;
                for (size_t i = 0; i < hq; ++i) if (wide_q[i] != qf[i]) ++dif_q;
                for (size_t i = 0; i < hv; ++i) if (wide_v[i] != vb[i]) ++dif_v;
                for (size_t i = 0; i < hb; ++i) if (wide_b[i] != bo[i]) ++dif_b;
                ++checks;
                const bool bad_width = dif_q || dif_v || dif_b;
                fails += bad_width ? 1 : 0;
                std::printf("  case 2 width %lld vs %lld: q=%lld v=%lld bo=%lld rows differ %s\n",
                            (long long) chunk, (long long) CHUNK, (long long) dif_q, (long long) dif_v,
                            (long long) dif_b, bad_width ? "FAIL" : "");
            }
            cudaStreamSynchronize(cs);
            // Prefill::release() synchronizes the stream it was init'd with, so the engine's device
            // objects must go first: run 3 showed `invalid resource handle` was this test destroying
            // `cs` before the dtors ran (the checkpoint inside Prefill::release() named it:
            // `prefill release: the syncs`), not anything the engine did inside the chunk
            p.release();
            cache.close();   // Adapter::release is private; its destructor was proven clean
            }   // Prefill / ExpertCache / LoopAdapter destruct here, cs still alive
            cudaStreamSynchronize(cs);
            cudaStreamDestroy(cs);
            if (sbuf) cudaFree(sbuf);
            sbuf = nullptr;
        }
        std::printf("CHECKS %lld FAILED %lld\n", (long long) checks, (long long) fails);
        std::printf("%s\n", fails ? "FAILED" : "PASS");
        return fails ? 1 : 0;
    }
};

}  // namespace basalt::prefill

int main() {
    return basalt::prefill::PrefillQsaLoraParityTest::run();
}
