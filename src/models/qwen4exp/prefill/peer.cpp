#include "basalt/core/device.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/ram_load.hpp"
#include "state.hpp"
#include "layout.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace basalt::prefill {
using namespace detail;

namespace {

// Nominal pinned host<->device DMA efficiency relative to raw NVML PCIe link line rate (matches load/helpers.cpp).
constexpr double kNvmlCopyShare = 0.9;

struct DevSlab {
    uint8_t* ptr = nullptr;
    size_t cap = 0;
    size_t used = 0;
    cudaStream_t stream = nullptr;

    bool alloc(size_t bytes, cudaStream_t cs) {
        free();
        if (cudaMalloc((void**) &ptr, bytes) != cudaSuccess) {
            cudaGetLastError();
            ptr = nullptr;
            return false;
        }
        // Zero asynchronously on the probe stream so non-blocking streams never race with stream 0.
        if (cudaMemsetAsync(ptr, 0, bytes, cs) != cudaSuccess) {
            cudaGetLastError();
            cudaFree(ptr);
            ptr = nullptr;
            return false;
        }
        cap = bytes;
        used = 0;
        stream = cs;
        return true;
    }

    template <typename T>
    T* take(size_t bytes) {
        const size_t off = al256(used);
        const size_t end = off + al256(bytes);
        assert(end <= cap && "DevSlab::take overflow");
        if (end > cap) return nullptr;
        used = end;
        return reinterpret_cast<T*>(ptr + off);
    }

    void free() {
        if (ptr) {
            if (stream) (void) cudaStreamSynchronize(stream);
            cudaFree(ptr);
            ptr = nullptr;
            (void) cudaGetLastError();
        }
        cap = used = 0;
        stream = nullptr;
    }

    ~DevSlab() { free(); }
};

struct EventPair {
    cudaEvent_t a = nullptr, b = nullptr;
    bool init() {
        if (cudaEventCreate(&a) != cudaSuccess || cudaEventCreate(&b) != cudaSuccess) {
            cudaGetLastError();
            destroy();
            return false;
        }
        return true;
    }
    void destroy() {
        if (a) { cudaEventDestroy(a); a = nullptr; }
        if (b) { cudaEventDestroy(b); b = nullptr; }
    }
    ~EventPair() { destroy(); }
};

double median3(double x0, double x1, double x2) {
    std::array<double, 3> v{x0, x1, x2};
    std::sort(v.begin(), v.end());
    return v[1];
}

struct AffineFit {
    double a = 0.0;
    double b = 0.0;
    double fixed = 0.0;
};

// Warm up and time three points (n_small, r_small), (n_big, r_small), (n_big, r_big), validating monotonicity and
// plausible physical bounds before fitting `t(n, r) = fixed + n * a + (n * r) * b`.
template <typename RunFn>
bool fit_affine_3pt(RunFn&& run_once, int n_small, int n_big, int r_small, int r_big, AffineFit& out) {
    if (n_big <= n_small || r_big <= r_small) return false;
    double dummy = 0.0;
    for (int w = 0; w < 2; ++w)
        if (!run_once(n_big, r_big, dummy)) return false;

    auto measure = [&](int n_exp, int r_per, double& med) -> bool {
        double v0 = 0.0, v1 = 0.0, v2 = 0.0;
        if (!run_once(n_exp, r_per, v0) || !run_once(n_exp, r_per, v1) || !run_once(n_exp, r_per, v2)) return false;
        med = median3(v0, v1, v2);
        return std::isfinite(med) && med >= 0.0;
    };

    double t1 = 0.0, t2 = 0.0, t3 = 0.0;
    if (!measure(n_small, r_small, t1) || !measure(n_big, r_small, t2) || !measure(n_big, r_big, t3)) return false;
    if (!(t3 > t2) || t2 < t1) return false;

    const double dr = (double) n_big * (double) (r_big - r_small);
    const double de = (double) (n_big - n_small);
    const double b = (t3 - t2) / dr;
    if (!std::isfinite(b) || b <= 0.0 || b > 1e-3) return false;
    const double a = std::max(0.0, ((t2 - t1) - de * (double) r_small * b) / de);
    if (!std::isfinite(a) || a > 1e-2) return false;
    const double fx = std::max(0.0, t1 - (double) n_small * a - (double) (n_small * r_small) * b);
    if (!std::isfinite(fx) || fx > 1e-1) return false;

    out = AffineFit{a, b, fx};
    return true;
}

struct ProbeFormat {
    bool native = false;
    int gt = -1, dt = -1, ut = -1;
    size_t up_off = 0, down_off = 0, tail = 0, bytes = 0;
    size_t gub = 0, gb = 0, ub = 0, db = 0;
    bool fp4 = false;
};

void fill_probe_format(const basalt::kernels::cpu::ExpertLayout& lay, int64_t ref_l, ProbeFormat& pf) {
    pf = ProbeFormat{};
    pf.native = lay.native;
    if (lay.native) {
        const auto& f = lay.fmt[(size_t) ref_l];
        pf.gt = f.gu_type; pf.dt = f.d_type; pf.ut = f.up_type;
        pf.up_off = f.up_off; pf.down_off = f.down_off; pf.tail = f.tail; pf.bytes = f.bytes;
    } else {
        pf.gt = pf.dt = pf.ut = 42;
        pf.bytes = (size_t) lay.blob_size(ref_l, 0);
    }
    pf.gub = mmq::gu_slot_bytes(pf.gt, pf.ut, FF, N);
    pf.gb = mmq::matrix_bytes(pf.gt, FF, N);
    pf.ub = mmq::matrix_bytes(pf.ut, FF, N);
    pf.db = mmq::matrix_bytes(pf.dt, N, FF);
    pf.fp4 = fp4_pack() && pf.native && pf.gt == GGML_TYPE_NVFP4 && pf.dt == GGML_TYPE_NVFP4 && pf.tail != 0;
}

// Pick the dominant uniform MMQ layer format across the model (preferring formats with enough blobs on both cards to
// calibrate) and collect up to 2 * MMQ_GROUP distinct resident blob pointers on each card matching that exact format.
// On mixed-format packs that also contain NVFP4 layers, additionally locate NVFP4 main-card blobs so `calibrate_main_fp4`
// measures real FP4 rates instead of mixing analytical FP4 rates with measured peer rates.
bool pick_probe_blobs(const core::ModelGeometry* g, const core::ExpertCache* cache, const int32_t* host_res,
                      core::PeerExperts& peer, ProbeFormat& pf,
                      std::vector<const uint8_t*>& peer_blobs, std::vector<const uint8_t*>& main_blobs,
                      bool& has_fp4_layers, ProbeFormat& fp4_pf, std::vector<const uint8_t*>& fp4_main_blobs) {
    has_fp4_layers = false;
    fp4_pf = ProbeFormat{};
    fp4_main_blobs.clear();
    const auto& lay = basalt::kernels::cpu::expert_layout();
    const MmqPlan& mp = mmq_plan();
    if (!mp.any || !g) return false;
    const int64_t L = g->n_layers, E = g->n_expert;
    constexpr size_t kWant = (size_t) (2 * MMQ_GROUP);

    using FmtKey = std::tuple<int, int, int, size_t, size_t, size_t, size_t>;
    struct FmtBucket {
        FmtKey key;
        int64_t layers = 0;
        size_t peer_count = 0;
        size_t main_count = 0;
        int64_t sample_layer = -1;
        bool fp4 = false;
    };
    std::vector<FmtBucket> buckets;

    auto key_of = [&](int64_t l) -> FmtKey {
        if (!lay.native) return FmtKey{42, 42, 42, 0, 0, 0, (size_t) lay.blob_size(l, 0)};
        const auto& f = lay.fmt[(size_t) l];
        return FmtKey{f.gu_type, f.d_type, f.up_type, f.up_off, f.down_off, f.tail, f.bytes};
    };

    for (int64_t l = 0; l < L; ++l) {
        if ((size_t) l >= mp.layer.size() || !mp.layer[(size_t) l]) continue;
        const bool layer_fp4 = lay.native && lay.fmt[(size_t) l].gu_type == GGML_TYPE_NVFP4 &&
                               lay.fmt[(size_t) l].d_type == GGML_TYPE_NVFP4 && lay.fmt[(size_t) l].tail != 0;
        if (layer_fp4) has_fp4_layers = true;
        if (lay.native && lay.has_per_expert(l)) continue;
        const FmtKey key = key_of(l);
        size_t p_here = 0, m_here = 0;
        for (int32_t e = 0; e < E; ++e) {
            if (peer.has(l, e) && peer.slot_ptr(l, e) != nullptr) ++p_here;
            if (host_res && cache) {
                const int32_t slot = host_res[(size_t) l * (size_t) E + (size_t) e];
                if (slot >= 0 && slot < cache->slots() && cache->device_slot(slot) != nullptr) ++m_here;
            }
        }
        auto it = std::find_if(buckets.begin(), buckets.end(), [&](const FmtBucket& b) { return b.key == key; });
        if (it == buckets.end()) {
            buckets.push_back(FmtBucket{key, 1, p_here, m_here, l, layer_fp4});
        } else {
            ++it->layers;
            it->peer_count += p_here;
            it->main_count += m_here;
        }
    }
    if (buckets.empty()) return false;

    const FmtBucket* best = nullptr;
    const FmtBucket* best_fp4 = nullptr;
    for (const FmtBucket& b : buckets) {
        if (b.fp4 && b.main_count >= kWant && (best_fp4 == nullptr || b.layers > best_fp4->layers))
            best_fp4 = &b;
        if (b.peer_count == 0 || b.main_count == 0) continue;
        if (best == nullptr) { best = &b; continue; }
        const bool b_enough = b.peer_count >= kWant && b.main_count >= kWant;
        const bool best_enough = best->peer_count >= kWant && best->main_count >= kWant;
        if (b_enough != best_enough ? b_enough : b.layers > best->layers) best = &b;
    }
    if (best == nullptr || best->peer_count < kWant || best->main_count < kWant) return false;

    fill_probe_format(lay, best->sample_layer, pf);

    for (int64_t l = 0; l < L && (peer_blobs.size() < kWant || main_blobs.size() < kWant); ++l) {
        if ((size_t) l >= mp.layer.size() || !mp.layer[(size_t) l]) continue;
        if (lay.native && lay.has_per_expert(l)) continue;
        if (key_of(l) != best->key) continue;
        for (int32_t e = 0; e < E; ++e) {
            if (peer_blobs.size() < kWant && peer.has(l, e)) {
                if (const uint8_t* p = peer.slot_ptr(l, e)) peer_blobs.push_back(p);
            }
            if (main_blobs.size() < kWant && host_res && cache) {
                const int32_t slot = host_res[(size_t) l * (size_t) E + (size_t) e];
                if (slot >= 0 && slot < cache->slots()) {
                    if (const uint8_t* p = cache->device_slot(slot)) main_blobs.push_back(p);
                }
            }
            if (peer_blobs.size() >= kWant && main_blobs.size() >= kWant) break;
        }
    }
    if (peer_blobs.size() < kWant || main_blobs.size() < kWant) return false;

    if (has_fp4_layers) {
        if (pf.fp4) {
            fp4_pf = pf;
            fp4_main_blobs = main_blobs;
        } else if (best_fp4 != nullptr) {
            fill_probe_format(lay, best_fp4->sample_layer, fp4_pf);
            for (int64_t l = 0; l < L && fp4_main_blobs.size() < kWant; ++l) {
                if ((size_t) l >= mp.layer.size() || !mp.layer[(size_t) l]) continue;
                if (lay.native && lay.has_per_expert(l)) continue;
                if (key_of(l) != best_fp4->key) continue;
                for (int32_t e = 0; e < E && fp4_main_blobs.size() < kWant; ++e) {
                    const int32_t slot = host_res[(size_t) l * (size_t) E + (size_t) e];
                    if (slot >= 0 && slot < cache->slots()) {
                        if (const uint8_t* p = cache->device_slot(slot)) fp4_main_blobs.push_back(p);
                    }
                }
            }
        }
    }
    return true;
}

// Measure PeerShare end-to-end affine rates on real peer-resident blobs using CUDA events on `cs` and temporary
// scratch on the primary card (leaving borrowed xcache slots untouched).
bool calibrate_peer_share(PeerPrefill& pp, cudaStream_t cs, const ProbeFormat& pf,
                          const std::vector<const uint8_t*>& peer_blobs, int T_probe, int r_small, int r_big,
                          PeerRates& out) {
    const int n_small = MMQ_GROUP;
    int n_big = std::min<int>((int) peer_blobs.size(), (int) (pp.cap_rows / r_big));
    n_big = (n_big / MMQ_GROUP) * MMQ_GROUP;
    if (n_big < 2 * MMQ_GROUP) return false;

    const size_t x_bytes = (size_t) T_probe * (size_t) N * sizeof(float);
    const size_t dst_bytes = (size_t) (n_big * r_big) * (size_t) N * sizeof(float);
    DevSlab slab;
    if (!slab.alloc(al256(x_bytes) + al256(dst_bytes) + 512, cs)) return false;
    float* x_dev = slab.take<float>(x_bytes);
    float* dst_dev = slab.take<float>(dst_bytes);
    if (!x_dev || !dst_dev) return false;

    EventPair ev;
    if (!ev.init()) return false;

    std::vector<int32_t> tok((size_t) r_big);
    for (int i = 0; i < r_big; ++i) tok[(size_t) i] = i % T_probe;

    const size_t down_at = peer_down_at(mmq_plan());
    mmq::SwigluForm form;
    form.scale_gu = pf.gt == GGML_TYPE_NVFP4;
    form.scale_down = pf.dt == GGML_TYPE_NVFP4;

    PeerShare::Layer L;
    L.gu_type = pf.gt;
    L.d_type = pf.dt;
    L.up_type = pf.ut;
    L.up_at = pf.gb;
    L.gu_stride = pf.gub;
    L.down_off = down_at;
    L.d_stride = pf.db;
    L.stage = [pf, down_at](const std::vector<std::pair<const uint8_t*, bool>>& blobs, uint8_t* grp, void* stream) {
        uint8_t* grp_d = grp + down_at;
        for (size_t q = 0; q < blobs.size(); ++q) {
            const uint8_t* bd = blobs[q].first;
            if (pf.native)
                mmq::gather_native(bd, bd + pf.up_off, pf.gb, bd + pf.down_off, pf.db, grp + q * pf.gub,
                                   grp_d + q * pf.db, stream, pf.tail ? bd + pf.bytes - pf.tail : nullptr,
                                   grp_scales(grp_d) + 4 * q, pf.ub);
            else
                mmq::gather_q2(bd, grp + q * pf.gub, grp_d + q * pf.db, stream);
        }
        cudaMemsetAsync(grp + blobs.size() * pf.gub, 0, MMQ_TAIL, (cudaStream_t) stream);
        cudaMemsetAsync(grp_d + blobs.size() * pf.db, 0, MMQ_TAIL, (cudaStream_t) stream);
    };
    L.act = [pf, down_at, form](const float* gu, float* h, const PeerShare::Launch& lv, void* stream) {
        const float* sc = pf.native && pf.tail ? grp_scales((uint8_t*) lv.stage + down_at) + 4 * lv.q0 : nullptr;
        mmq::swiglu(gu, h, lv.rows, FF, !pf.native, stream, sc, lv.bounds, lv.n, form);
    };

    auto run_once = [&](int n_exp, int r_per, double& out_s) -> bool {
        std::vector<PeerShare::Expert> ex;
        ex.reserve((size_t) n_exp);
        int g0 = 0;
        int64_t gr = 0;
        for (int j = 0; j < n_exp; ++j) {
            PeerShare::Expert x;
            x.blob = peer_blobs[(size_t) j];
            x.on_peer = true;
            x.tok = tok.data();
            x.n = r_per;
            x.group = j == 0 || j - g0 == MMQ_GROUP || gr + r_per > pp.G;
            if (x.group) { g0 = j; gr = 0; }
            gr += r_per;
            ex.push_back(x);
        }
        std::string perr;
        if (cudaEventRecord(ev.a, cs) != cudaSuccess) { cudaGetLastError(); return false; }
        if (!pp.share->run(L, x_dev, T_probe, ex, dst_dev, cs, perr)) {
            std::string jerr;
            (void) pp.share->join(cs, jerr);
            cudaGetLastError();
            return false;
        }
        if (!pp.share->join(cs, perr)) { cudaGetLastError(); return false; }
        if (cudaEventRecord(ev.b, cs) != cudaSuccess || cudaEventSynchronize(ev.b) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, ev.a, ev.b) != cudaSuccess) { cudaGetLastError(); return false; }
        out_s = (double) ms * 1e-3;
        return true;
    };

    AffineFit fit;
    if (!fit_affine_3pt(run_once, n_small, n_big, r_small, r_big, fit)) return false;
    out.peer_mmq_a = fit.a;
    out.peer_mmq_b = fit.b;
    out.peer_fixed = fit.fixed;
    out.probe_act_bytes = (double) peer_act_payload_bytes(T_probe, N);
    return true;
}

// Measure main GPU NVFP4 grouped GEMM throughput (`fp4::run_group`, matching `compute_fp4`), probing across a
// 128-row GEMM block boundary (1 tile / 1 block vs 3 tiles / 2 blocks) while reusing a single-group `dm` buffer.
bool calibrate_main_fp4(cudaStream_t cs, const ProbeFormat& pf, const std::vector<const uint8_t*>& main_blobs,
                        int T_probe, int r_small, int r_big, PeerRates& out) {
    if (!pf.fp4) return false;
    const int n_small = MMQ_GROUP;
    const int n_big = ((int) main_blobs.size() / MMQ_GROUP) * MMQ_GROUP;
    if (n_big < 2 * MMQ_GROUP) return false;

    const int64_t group_rows = (int64_t) MMQ_GROUP * r_big;
    const size_t x_b = (size_t) T_probe * (size_t) N * sizeof(float);
    const size_t a4x_b = fp4::token_bytes(T_probe, N);
    const size_t gsx_b = (size_t) T_probe * sizeof(float);
    const size_t h_b = (size_t) group_rows * (size_t) FF * sizeof(float);
    const size_t dm_b = (size_t) group_rows * (size_t) N * sizeof(float);
    const size_t a4h_b = fp4::a4_bytes(group_rows, FF, MMQ_GROUP);
    const size_t gsh_b = fp4::scale_count(group_rows, MMQ_GROUP) * sizeof(float);
    const size_t tab_b = (size_t) (MMQ_GROUP + 1) * sizeof(int32_t);
    const size_t ids_b = (size_t) group_rows * sizeof(int32_t);

    DevSlab slab;
    const size_t total = al256(x_b) + al256(a4x_b) + al256(gsx_b) + al256(h_b) + al256(dm_b) + al256(a4h_b) +
                         al256(gsh_b) + 3 * al256(tab_b) + al256(ids_b) + 512;
    if (!slab.alloc(total, cs)) return false;

    float* x_dev = slab.take<float>(x_b);
    uint8_t* a4x = slab.take<uint8_t>(a4x_b);
    float* gsx = slab.take<float>(gsx_b);
    float* h_dev = slab.take<float>(h_b);
    float* dm_dev = slab.take<float>(dm_b);
    uint8_t* a4h = slab.take<uint8_t>(a4h_b);
    float* gsh = slab.take<float>(gsh_b);
    int32_t* toh = slab.take<int32_t>(tab_b);
    int32_t* rel = slab.take<int32_t>(tab_b);
    int32_t* bounds_dev = slab.take<int32_t>(tab_b);
    int32_t* ids_dev = slab.take<int32_t>(ids_b);
    if (!x_dev || !a4x || !gsx || !h_dev || !dm_dev || !a4h || !gsh || !toh || !rel || !bounds_dev || !ids_dev)
        return false;

    EventPair ev;
    if (!ev.init()) return false;

    fp4::quantize_tokens(x_dev, T_probe, N, N, a4x, gsx, cs);

    std::vector<int32_t> bounds_h((size_t) (MMQ_GROUP + 1));
    std::vector<int32_t> ids_h((size_t) group_rows);

    auto run_once = [&](int n_exp, int r_per, double& out_s) -> bool {
        for (int i = 0; i <= MMQ_GROUP; ++i) bounds_h[(size_t) i] = i * r_per;
        for (int e = 0; e < MMQ_GROUP; ++e)
            for (int r = 0; r < r_per; ++r) ids_h[(size_t) (e * r_per + r)] = r % T_probe;
        if (cudaMemcpyAsync(bounds_dev, bounds_h.data(), tab_b, cudaMemcpyHostToDevice, cs) != cudaSuccess ||
            cudaMemcpyAsync(ids_dev, ids_h.data(), (size_t) (MMQ_GROUP * r_per) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, cs) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        if (cudaEventRecord(ev.a, cs) != cudaSuccess) { cudaGetLastError(); return false; }
        for (int j0 = 0; j0 < n_exp; j0 += MMQ_GROUP) {
            fp4::Group fg;
            fg.n = MMQ_GROUP;
            for (int q = 0; q < MMQ_GROUP; ++q) fg.blob[q] = main_blobs[(size_t) (j0 + q)];
            fg.bounds_host = bounds_h.data();
            fg.bounds_dev = bounds_dev;
            fg.ids = ids_dev;
            fg.a4x = a4x;
            fg.gsx = gsx;
            fg.tokens = T_probe;
            fg.down_off = pf.down_off;
            fg.tail_off = pf.bytes - pf.tail;
            fg.h = h_dev;
            fg.dm = dm_dev;
            fg.n_embd = (int) N;
            fg.ff = (int) FF;
            fg.a4h = a4h;
            fg.gsh = gsh;
            fg.toh = toh;
            fg.rel = rel;
            fp4::run_group(fg, (int64_t) MMQ_GROUP * r_per, cs);
        }
        if (cudaEventRecord(ev.b, cs) != cudaSuccess || cudaEventSynchronize(ev.b) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, ev.a, ev.b) != cudaSuccess) { cudaGetLastError(); return false; }
        out_s = (double) ms * 1e-3;
        return true;
    };

    AffineFit fit;
    if (!fit_affine_3pt(run_once, n_small, n_big, r_small, r_big, fit)) return false;
    out.main_fp4_a = fit.a;
    out.main_fp4_b = fit.b;
    return true;
}

// Measure main GPU MMQ grouped expert throughput matching `compute_mmq` (using `in_place` `mmq::point_group` whenever
// production does, and a dedicated local scale buffer so `grp_scales(grp_d)`'s `d_max` offset cannot go out of bounds).
bool calibrate_main_mmq(cudaStream_t cs, std::unique_ptr<mmq::Context>& mmq_ctx, const ProbeFormat& pf,
                        const std::vector<const uint8_t*>& main_blobs, int r_small, int r_big, PeerRates& out) {
    const int n_small = MMQ_GROUP;
    const int n_big = ((int) main_blobs.size() / MMQ_GROUP) * MMQ_GROUP;
    if (n_big < 2 * MMQ_GROUP) return false;

    const bool in_place = pf.native && MMQ_GROUP <= mmq::kGatherGroupMax &&
                          mmq::read_past_bytes(pf.gt, N) == 0 && mmq::read_past_bytes(pf.ut, N) == 0 &&
                          mmq::read_past_bytes(pf.dt, FF) == 0;
    const int64_t group_rows = (int64_t) MMQ_GROUP * r_big;
    const size_t ptrs_b = (size_t) (3 * mmq::kGatherGroupMax) * sizeof(void*);
    const size_t grp_gu_b = in_place ? ptrs_b : (size_t) MMQ_GROUP * pf.gub + MMQ_TAIL;
    const size_t grp_d_b = in_place ? 0 : (size_t) MMQ_GROUP * pf.db + MMQ_TAIL;
    const size_t sc_b = MMQ_SCALES;
    const size_t xq_b = mmq::q8_bytes(group_rows, N);
    const size_t gu_b = (size_t) group_rows * (size_t) (2 * FF) * sizeof(float);
    const size_t h_b = (size_t) group_rows * (size_t) FF * sizeof(float);
    const size_t hq_b = mmq::q8_bytes(group_rows, FF);
    const size_t dm_b = (size_t) group_rows * (size_t) N * sizeof(float);
    const size_t rel_b = (size_t) (MMQ_GROUP + 1) * sizeof(int32_t);
    const size_t id_b = (size_t) group_rows * sizeof(int32_t);

    DevSlab slab;
    const size_t total = al256(grp_gu_b) + al256(grp_d_b) + al256(sc_b) + al256(xq_b) + al256(gu_b) + al256(h_b) +
                         al256(hq_b) + al256(dm_b) + al256(rel_b) + al256(id_b) + 1024;
    if (!slab.alloc(total, cs)) return false;

    uint8_t* grp_gu = slab.take<uint8_t>(grp_gu_b);
    uint8_t* grp_d = grp_d_b > 0 ? slab.take<uint8_t>(grp_d_b) : nullptr;
    float* scales_dev = slab.take<float>(sc_b);
    void* xq = slab.take<void>(xq_b);
    float* gu_buf = slab.take<float>(gu_b);
    float* h_buf = slab.take<float>(h_b);
    void* hq = slab.take<void>(hq_b);
    float* dm_buf = slab.take<float>(dm_b);
    int32_t* rel_dev = slab.take<int32_t>(rel_b);
    int32_t* ident_dev = slab.take<int32_t>(id_b);
    if (!grp_gu || (grp_d_b > 0 && !grp_d) || !scales_dev || !xq || !gu_buf || !h_buf || !hq || !dm_buf ||
        !rel_dev || !ident_dev)
        return false;

    std::vector<int32_t> ident_h((size_t) group_rows);
    for (int64_t i = 0; i < group_rows; ++i) ident_h[(size_t) i] = (int32_t) i;
    if (cudaMemcpyAsync(ident_dev, ident_h.data(), id_b, cudaMemcpyHostToDevice, cs) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }

    if (!mmq_ctx) mmq_ctx = std::make_unique<mmq::Context>();
    EventPair ev;
    if (!ev.init()) return false;

    mmq::SwigluForm form;
    form.scale_gu = pf.gt == GGML_TYPE_NVFP4;
    form.scale_down = pf.dt == GGML_TYPE_NVFP4;
    const bool scaled = pf.native && pf.tail != 0;
    const void** ptrs = reinterpret_cast<const void**>(grp_gu);

    std::vector<int32_t> rel_h((size_t) (MMQ_GROUP + 1));

    auto run_once = [&](int n_exp, int r_per, double& out_s) -> bool {
        for (int i = 0; i <= MMQ_GROUP; ++i) rel_h[(size_t) i] = i * r_per;
        if (cudaMemcpyAsync(rel_dev, rel_h.data(), rel_b, cudaMemcpyHostToDevice, cs) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        const int64_t nr = (int64_t) MMQ_GROUP * r_per;
        if (cudaEventRecord(ev.a, cs) != cudaSuccess) { cudaGetLastError(); return false; }
        for (int j0 = 0; j0 < n_exp; j0 += MMQ_GROUP) {
            if (in_place) {
                mmq::GatherGroup gg;
                gg.n = MMQ_GROUP;
                for (int q = 0; q < MMQ_GROUP; ++q) gg.blob[q] = main_blobs[(size_t) (j0 + q)];
                mmq::point_group(gg, pf.up_off, pf.down_off, ptrs, cs, scaled ? pf.bytes - pf.tail : 0,
                                 scaled ? scales_dev : nullptr);
            } else {
                for (int q = 0; q < MMQ_GROUP; ++q) {
                    const uint8_t* b = main_blobs[(size_t) (j0 + q)];
                    if (pf.native)
                        mmq::gather_native(b, b + pf.up_off, pf.gb, b + pf.down_off, pf.db,
                                           grp_gu + (size_t) q * pf.gub, grp_d + (size_t) q * pf.db, cs,
                                           scaled ? b + pf.bytes - pf.tail : nullptr,
                                           scaled ? scales_dev + 4 * q : nullptr, pf.ub);
                    else
                        mmq::gather_q2(b, grp_gu + (size_t) q * pf.gub, grp_d + (size_t) q * pf.db, cs);
                }
            }
            mmq::Product gu;
            gu.w = grp_gu; gu.type = pf.gt; gu.w_rows = 2 * FF; gu.w_cols = N; gu.expert_bytes = pf.gub;
            gu.n = MMQ_GROUP; gu.xq = xq; gu.bounds = rel_dev; gu.ids = ident_dev;
            gu.total_rows = nr; gu.max_rows = r_per; gu.dst = gu_buf; gu.ld_dst = 2 * FF;
            if (in_place) gu.w_ptrs = ptrs;
            if (pf.ut != pf.gt || (in_place && pf.up_off != pf.gb)) {
                gu.w_rows = FF;
                mmq_ctx->run(gu, cs);
                gu.w = grp_gu + pf.gb; gu.type = pf.ut; gu.dst = gu_buf + FF;
                if (in_place) gu.w_ptrs = ptrs + mmq::kGatherGroupMax;
            }
            mmq_ctx->run(gu, cs);
            mmq::swiglu(gu_buf, h_buf, nr, FF, !pf.native, cs, scaled ? scales_dev : nullptr, rel_dev, MMQ_GROUP,
                        form);
            mmq::quantize(h_buf, nullptr, hq, pf.dt, FF, FF, nr, cs);
            mmq::Product dn;
            dn.w = grp_d; dn.type = pf.dt; dn.w_rows = N; dn.w_cols = FF; dn.expert_bytes = pf.db;
            dn.n = MMQ_GROUP; dn.xq = hq; dn.bounds = rel_dev; dn.ids = ident_dev;
            dn.total_rows = nr; dn.max_rows = r_per; dn.dst = dm_buf; dn.ld_dst = N;
            if (in_place) dn.w_ptrs = ptrs + 2 * mmq::kGatherGroupMax;
            mmq_ctx->run(dn, cs);
        }
        if (cudaEventRecord(ev.b, cs) != cudaSuccess || cudaEventSynchronize(ev.b) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, ev.a, ev.b) != cudaSuccess) { cudaGetLastError(); return false; }
        out_s = (double) ms * 1e-3;
        return true;
    };

    AffineFit fit;
    if (!fit_affine_3pt(run_once, n_small, n_big, r_small, r_big, fit)) return false;
    out.main_mmq_a = fit.a;
    out.main_mmq_b = fit.b;
    return true;
}

}  // namespace

void Prefill::set_ring_peer(core::PeerExperts* peer) {
    impl_->ring_peer = peer != nullptr && peer->valid() ? peer : nullptr;
}

void Prefill::set_ring_remote(const int32_t* res, const core::ExpertCache* cache, int device) {
    const bool on = res != nullptr && cache != nullptr && device >= 0;
    impl_->remote_res = on ? res : nullptr;
    impl_->remote_cache = on ? cache : nullptr;
    impl_->remote_dev = on ? device : -1;
}

void Prefill::set_peer_share(bool on) { impl_->peer_share = on; }
int64_t Prefill::peer_split_defer_max() const {
    return impl_->pp ? std::min<int64_t>(impl_->pp->T_max, kPeerSplitDeferMax) : 0;
}

void Prefill::set_stage(int64_t layer_begin, int64_t layer_end, Prefill* next) {
    if (layer_end < 0 && impl_->g != nullptr) layer_end = impl_->g->n_layers;   // after init: resolved here
    stage_lb_ = layer_begin;
    stage_le_ = layer_end;
    next_ = next;
    if (layer_begin == 0) {   // the first stage reads its tokens, not rows a stage before it left
        hand_in_ = nullptr;
        rows_in_place_ = false;
    }
}

// The peer card's prompt buffers for routed-only chunks of up to `Tp` tokens in launches of up to `G` rows: the shared
// transport's dimensions, in one place so that the tier's reserve and the allocation count the same bytes.
static PeerShare::Dims share_dims(const core::ModelGeometry& g, int64_t Tp, int64_t G, const MmqPlan& mp) {
    PeerShare::Dims d;
    d.n_embd = g.n_embd;
    d.n_ff = g.n_ff;
    d.group_bytes = peer_down_at(mp) + MMQ_GROUP * mp.d_max + MMQ_TAIL + MMQ_SCALES;
    d.act_bytes = mmq::q8_bytes(Tp, g.n_embd);
    d.max_tokens = (int) Tp;
    d.max_rows = Tp * g.n_expert_used;   // no row cap: only the row tables grow with it
    d.n_expert = (int) g.n_expert;
    d.launch_experts = MMQ_GROUP;
    d.launch_rows = G;
    // one group buffer, as many as its own gathers had: the group's gather follows the last group's products
    d.stage_bufs = 1;
    d.bufs = 2;
    return d;
}

// Every routed-only chunk below `kStreamAllMinPeer` can send a balanced share of peer-resident experts; capping
// per-launch rows at `kPeerLaunchRowsMax` bounds peer scratch memory across all routed-only chunk sizes.
static int64_t peer_tokens(int64_t chunk) {
    return std::min<int64_t>(chunk, Prefill::kStreamAllMinPeer - 1);
}

static int64_t peer_launch_rows(int64_t Tp) {
    return std::min<int64_t>(Tp, kPeerLaunchRowsMax);
}

Prefill::PeerMemory Prefill::peer_memory(const core::ModelGeometry& g, int64_t chunk) {
    if (!mmq_plan().any || chunk <= 0) return {};
    const int64_t Tp = peer_tokens(chunk);
    const auto dims = share_dims(g, Tp, peer_launch_rows(Tp), mmq_plan());
    const uint64_t host = PeerShare::host_bytes(dims);
    const uint64_t mappings = core::pin_mapping_bytes(host);
    return {PeerShare::main_bytes(dims) + mappings, PeerShare::peer_bytes(dims) + mappings, host};
}

bool Prefill::set_peer(core::PeerExperts* peer, std::string& err, PeerOptions opts) {
    Impl& m = *impl_;
    if (peer == nullptr || !peer->valid()) { m.pp.reset(); return true; }
    if (!mmq_plan().any) {
        m.pp.reset();
        if (mmq_plan().mx8_any) return true;   // MXFP8 runs on CUDA0, reading peer/RAM blobs via staging
        err = "prefill peer: needs the MMQ prompt path";
        return false;
    }
    int prim = m.device;
    if (prim < 0) cudaGetDevice(&prim);
    const core::OnDevice od(prim);

    auto pp = std::make_unique<PeerPrefill>();
    pp->peer = peer;
    pp->T_max = peer_tokens(m.T_max);
    pp->G = peer_launch_rows(pp->T_max);
    pp->cap_rows = pp->T_max * K;
    pp->dev = peer->device();
    pp->share = std::make_unique<PeerShare>();
    std::string e2;
    const bool ok = pp->share->open(prim, pp->dev, share_dims(*m.g, pp->T_max, pp->G, mmq_plan()), e2);
    size_t fb = 0, tb = 0;
    {
        const core::OnDevice op(pp->dev);
        basalt::core::gpu_mem_info(&fb, &tb);
    }
    if (!ok) {
        cudaGetLastError();
        err = "prefill peer: the peer's buffers do not fit (raise --peer-reserve-mib)";
        return false;
    }

    // Seed deterministic analytical throughput rates from hardware specs (used directly under --reproducible, and as
    // all-or-nothing fallback if startup calibration cannot complete every required probe).
    const core::DeviceRates r0 = core::device_rates(prim);
    const core::DeviceRates r1 = core::device_rates(pp->dev);
    const double link0 = (opts.calibrate && opts.main_link_gbps > 0.0) ? opts.main_link_gbps * 1e9
                                                                       : r0.link_bytes * kNvmlCopyShare;
    const double link1 = (opts.calibrate && opts.peer_link_gbps > 0.0) ? opts.peer_link_gbps * 1e9
                                                                       : r1.link_bytes * kNvmlCopyShare;
    const uint64_t blob0 = (uint64_t) basalt::kernels::cpu::expert_layout().max_blob;
    pp->rates = analytical_peer_rates(link0, r0.sm_hz, link1, r1.sm_hz, fp4_pack(), N, FF, blob0);

    bool calibrated = false;
    double cal_ms = 0.0;
    if (opts.calibrate && m.cs != nullptr && pp->T_max >= 16) {
        const auto t_cal0 = Clock::now();
        ProbeFormat pf, fp4_pf;
        std::vector<const uint8_t*> peer_blobs, main_blobs, fp4_main_blobs;
        bool has_fp4_layers = false;
        if (pick_probe_blobs(m.g, m.cache, m.host_res, *peer, pf, peer_blobs, main_blobs,
                             has_fp4_layers, fp4_pf, fp4_main_blobs)) {
            const int T_probe = (int) std::min<int64_t>(64, pp->T_max);
            // Keep group counts identical between r_small and r_big even at small --prefill (pp->G < 1024).
            const int r_peer_big = std::min<int>(T_probe, (int) std::max<int64_t>(1, pp->G / MMQ_GROUP));
            const int r_small = std::min(4, r_peer_big);
            const int r_mmq_big = std::min(32, T_probe);
            // NVFP4 grouped GEMM pads to 64-row tiles in 128-row GEMM blocks, so probe 1 block (64) vs 2 blocks (192).
            const int r_fp4_small = fp4::kTileTokens;
            const int r_fp4_big = 3 * fp4::kTileTokens;
            // Probe main FP4 whenever any MMQ layer uses NVFP4 (including mixed-format packs where another quant dominates).
            const bool need_fp4 = has_fp4_layers && m.T_max >= FP4_MIN_TOKENS;
            if (r_peer_big >= 16 && r_mmq_big >= 16) {
                PeerRates cand = pp->rates;
                const bool p_ok = calibrate_peer_share(*pp, m.cs, pf, peer_blobs, T_probe, r_small, r_peer_big, cand);
                const bool f_ok = !need_fp4 || calibrate_main_fp4(m.cs, fp4_pf, fp4_main_blobs, T_probe, r_fp4_small,
                                                                  r_fp4_big, cand);
                const bool m_ok = calibrate_main_mmq(m.cs, m.mmq_ctx, pf, main_blobs, r_small, r_mmq_big, cand);
                // Commit all-or-nothing so measured and analytical rates are never mixed across cards.
                if (p_ok && f_ok && m_ok && cand.valid()) {
                    pp->rates = cand;
                    calibrated = true;
                }
            }
            (void) cudaStreamSynchronize(m.cs);
            (void) cudaGetLastError();
            cal_ms = ms_since(t_cal0);
        }
    }

    if (calibrated) {
        basalt::log::info(
            "basalt prefill",
            "peer balance calibrated in %.1f ms (links %.1f/%.1f GB/s; peer mmq %.1f us + %.2f us/row, fixed %.0f us; "
            "main fp4 %.1f us + %.2f us/row; main mmq %.1f us + %.2f us/row)",
            cal_ms, pp->rates.link0 * 1e-9, pp->rates.link1 * 1e-9,
            pp->rates.peer_mmq_a * 1e6, pp->rates.peer_mmq_b * 1e6, pp->rates.peer_fixed * 1e6,
            pp->rates.main_fp4_a * 1e6, pp->rates.main_fp4_b * 1e6,
            pp->rates.main_mmq_a * 1e6, pp->rates.main_mmq_b * 1e6);
    } else {
        basalt::log::info("basalt prefill",
                          "peer balance analytical (links %.1f/%.1f GB/s; peer mmq %.1f us + %.2f us/row; "
                          "main fp4 %.1f us + %.2f us/row; main mmq %.1f us + %.2f us/row)",
                          pp->rates.link0 * 1e-9, pp->rates.link1 * 1e-9,
                          pp->rates.peer_mmq_a * 1e6, pp->rates.peer_mmq_b * 1e6,
                          pp->rates.main_fp4_a * 1e6, pp->rates.main_fp4_b * 1e6,
                          pp->rates.main_mmq_a * 1e6, pp->rates.main_mmq_b * 1e6);
    }

    basalt::log::info("basalt prefill", "peer GPU %d computes balanced experts' rows of routed chunks up to %lld tokens "
                      "(launch_rows %lld), with compact group buffers; %zu MiB left free on it",
                      pp->dev, (long long) pp->T_max, (long long) pp->G, fb >> 20);
    m.pp = std::move(pp);
    return true;
}

}  // namespace basalt::prefill
