// tests/models/hy4flash/drafter_offload_test.cpp - the DFly2/DFly2.1 drafter on a second card against the same run on the
// head card: the weights copy the target head, each block stages the tap and gathered target rows through pinned host
// memory, and the picks, confidences and block outputs are bit-identical. Synthetic weights; exits 77 without two GPUs.
#include "basalt/core/device_copy.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/models/hy4flash/dfly_kernels.hpp"
#include "basalt/models/hy4flash/kernels.hpp"
#include "models/hy4flash/dfly.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace basalt::models::hy4flash;

namespace {

int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("%-58s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

std::mt19937 rng(4321);
float gauss(float sd = 1.f) { return std::normal_distribution<float>(0.f, sd)(rng); }
uint16_t bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    u += 0x7fffu + ((u >> 16) & 1);
    return (uint16_t) (u >> 16);
}
uint16_t f16(float x) { return basalt::kernels::f16_from_f32(x); }

void upload_bytes(int dev, void* dst, const void* src, size_t n) {
    const basalt::core::OnDevice on(dev);
    (void) basalt::core::device_copy(dst, src, n, cudaMemcpyHostToDevice);
}
template <class T>
std::vector<T> download_vec(int dev, const T* src, size_t n) {
    std::vector<T> h(n);
    const basalt::core::OnDevice on(dev);
    (void) basalt::core::device_copy(h.data(), src, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}

// One random synthetic set of drafter weights (the same bytes go to both cards).
std::map<std::string, std::vector<uint8_t>> make_spec_bytes(const DflyDims& d) {
    std::map<std::string, std::vector<uint8_t>> out;
    for (const DflySpec& s : dfly_specs(d)) {
        std::vector<uint8_t> b((size_t) s.bytes());
        const size_t n = b.size();
        if (s.f32) {
            float* f = reinterpret_cast<float*>(b.data());
            const size_t cnt = n / 4;
            const bool sink = s.name.find("sink") != std::string::npos;
            const bool gate = s.name.find("gate") != std::string::npos || s.name.find("confidence") != std::string::npos;
            for (size_t i = 0; i < cnt; ++i)
                f[i] = sink ? gauss(1.f) : gate ? gauss(0.3f) : 1.f + gauss(0.1f);
            if (s.name == "confidence_head.proj.weight")
                for (size_t i = 0; i < cnt; ++i) f[i] /= 0.3f * std::sqrt((float) cnt);
        } else if (s.q8) {
            for (size_t off = 0; off < n; off += 34) {
                const uint16_t sc = f16(0.02f);
                std::memcpy(b.data() + off, &sc, 2);
                for (size_t i = 0; i < 32; ++i) b[off + 2 + i] = (uint8_t) (int8_t) ((int) (rng() % 7) - 3);
            }
        } else if (s.q4) {
            for (size_t off = 0; off < n; off += 18) {
                const uint16_t sc = f16(0.02f);
                std::memcpy(b.data() + off, &sc, 2);
                for (size_t i = 0; i < 16; ++i) b[off + 2 + i] = (uint8_t) (rng() & 0xff);
            }
        } else {   // BF16 matrices (kv_b)
            uint16_t* v = reinterpret_cast<uint16_t*>(b.data());
            for (size_t i = 0; i < n / 2; ++i) v[i] = bf16(gauss(0.02f));
        }
        out[s.name] = std::move(b);
    }
    return out;
}

void load_weights(DflyWeights& w, int dev, const std::map<std::string, std::vector<uint8_t>>& bytes) {
    const basalt::core::OnDevice on(dev);
    for (const DflySpec& s : dfly_specs(w.dims)) upload_bytes(dev, w.slot(s.name), bytes.at(s.name).data(), bytes.at(s.name).size());
}

void run_case(bool lc) {
    DflyDims d;
    if (lc) d.lc_rank = 128;
    d.layers = 2;
    d.E = 3072;
    d.q_lora = 128;
    d.heads = 8;
    d.ffn = 192;
    d.hc_ffn = 96;
    d.vocab = 300;
    d.mask_id = 299;
    d.topk = 64;
    d.rms_eps = 1e-5f;
    d.rope_base = 1e7f;
    d.kv_layers = {0, 1};
    d.idx_layers = {0, 1};
    const int E = d.E, sel_cap = 256, ctx_rows = 200, pos = 120;
    const std::string tag = lc ? "DFly2.1" : "DFly2";

    const auto spec_bytes = make_spec_bytes(d);
    std::string err;
    DflyWeights w_main, w_off;
    bool main_alloc = false, off_alloc = false;
    {
        const basalt::core::OnDevice on(0);
        main_alloc = w_main.allocate(d, err);
    }
    check(main_alloc, tag + ": main-card weights allocate" + (main_alloc ? "" : ": " + err));
    const size_t head_bytes = (size_t) d.vocab * E / 32 * 34;
    {
        const basalt::core::OnDevice on(1);
        off_alloc = w_off.allocate(d, err, head_bytes);
    }
    check(off_alloc, tag + ": offload-card weights and head copy allocate" + (off_alloc ? "" : ": " + err));
    if (!main_alloc || !off_alloc) return;
    load_weights(w_main, 0, spec_bytes);
    load_weights(w_off, 1, spec_bytes);

    // The target Q8_0 head on the head card; the offload copy crosses through pinned host memory.
    std::vector<uint8_t> head_q8(head_bytes);
    for (size_t off = 0; off < head_q8.size(); off += 34) {
        const uint16_t sc = f16(0.02f);
        std::memcpy(head_q8.data() + off, &sc, 2);
        for (size_t i = 0; i < 32; ++i) head_q8[off + 2 + i] = (uint8_t) (int8_t) ((int) (rng() % 11) - 5);
    }
    void* dhead = nullptr;
    {
        const basalt::core::OnDevice on(0);
        check(cudaMalloc(&dhead, head_bytes) == cudaSuccess, tag + ": target head allocates");
    }
    if (!dhead) return;
    upload_bytes(0, dhead, head_q8.data(), head_bytes);
    w_main.head_q8 = dhead;
    {
        const basalt::core::OnDevice on(0);
        check(w_main.pack_screen(nullptr, err), tag + ": main-card head screen packs" + (err.empty() ? "" : ": " + err));
    }
    const bool copied = w_off.copy_head(dhead, 0, head_bytes, err);
    check(copied && w_off.head_q8 != dhead, tag + ": offload drafter copies the target head" + (copied ? "" : ": " + err));
    if (!copied) return;
    const auto copy_back = download_vec(1, static_cast<const uint8_t*>(w_off.head_q8), head_bytes);
    check(copy_back == head_q8, tag + ": offload head copy is byte-identical");
    {
        const basalt::core::OnDevice on(1);
        check(w_off.pack_screen(nullptr, err), tag + ": offload head screen packs" + (err.empty() ? "" : ": " + err));
    }

    // Target caches, tap row and selection on the head card.
    std::vector<uint16_t> cache0((size_t) ctx_rows * kDflyRowWidth), cache1 = cache0;
    for (uint16_t& x : cache0) x = f16(gauss(1.f));
    for (uint16_t& x : cache1) x = f16(gauss(1.f));
    uint16_t* dcache[2] = {};
    std::vector<int32_t> cells;
    for (int i = 0; i < 37; ++i) cells.push_back((int32_t) (rng() % pos));
    cells.push_back(pos - 1);
    int32_t* dcells = nullptr;
    float* dhid = nullptr;
    {
        const basalt::core::OnDevice on(0);
        check(cudaMalloc(&dcache[0], cache0.size() * 2) == cudaSuccess &&
                  cudaMalloc(&dcache[1], cache1.size() * 2) == cudaSuccess &&
                  cudaMalloc(&dcells, cells.size() * 4) == cudaSuccess &&
                  cudaMalloc(&dhid, (size_t) E * 4) == cudaSuccess,
              tag + ": target state allocates");
    }
    if (!dcache[0] || !dcache[1] || !dcells || !dhid) return;
    upload_bytes(0, dcache[0], cache0.data(), cache0.size() * 2);
    upload_bytes(0, dcache[1], cache1.data(), cache1.size() * 2);
    upload_bytes(0, dcells, cells.data(), cells.size() * 4);
    std::vector<float> hid(E);
    for (float& x : hid) x = gauss(1.f);
    upload_bytes(0, dhid, hid.data(), (size_t) E * 4);
    std::unique_ptr<DflyTap> tap;
    {
        const basalt::core::OnDevice on(0);
        tap = DflyTap::create(d, sel_cap, err);
    }
    check(tap != nullptr, tag + ": tap creates on the head card" + (tap ? "" : ": " + err));
    if (!tap) return;
    {
        const basalt::core::OnDevice on(0);
        tap->begin_window(pos - 1);
        tap->hidden(0, dhid, nullptr);
        tap->selection(0, 0, dcells, (int) cells.size(), nullptr);
        tap->selection(1, 0, nullptr, -1, nullptr);
    }
    check(tap->source_row(pos) == 0, tag + ": tap has the source row");

    std::vector<float> embed((size_t) d.vocab * E);
    for (float& x : embed) x = gauss(1.f);
    auto make_env = [&](const DflyWeights* w, int dev) {
        DflyRunner::Env e;
        e.w = w;
        e.device = dev;
        e.main_device = 0;
        e.sel_cap = sel_cap;
        e.row = KvRow::Fp16;
        e.embed = [&](int32_t t, float* o) {
            if (t < 0 || t >= d.vocab) return false;
            std::memcpy(o, embed.data() + (size_t) t * E, (size_t) E * 4);
            return true;
        };
        return e;
    };
    auto main_run = DflyRunner::create(make_env(&w_main, 0), err);
    check(main_run != nullptr, tag + ": main-card runner creates" + (main_run ? "" : ": " + err));
    auto off_run = DflyRunner::create(make_env(&w_off, 1), err);
    check(off_run != nullptr, tag + ": offload runner creates" + (off_run ? "" : ": " + err));
    if (!main_run || !off_run) return;

    cudaStream_t head_st = nullptr;
    {
        const basalt::core::OnDevice on(0);
        check(cudaStreamCreateWithFlags(&head_st, cudaStreamNonBlocking) == cudaSuccess, tag + ": head stream creates");
    }
    std::vector<const void*> caches = {dcache[0], dcache[1]};
    const int32_t anchor = 17;
    bool all_ok = true;
    for (int n = 1; n <= d.max_drafts(); ++n) {
        std::string e1, e2;
        const bool b1 = main_run->begin(anchor, pos, n, *tap, 0, caches.data(), head_st, e1);
        const bool b2 = off_run->begin(anchor, pos, n, *tap, 0, caches.data(), head_st, e2);
        if (!b1 || !b2) {
            std::printf("%s n=%d begin failed: %s / %s\n", tag.c_str(), n, e1.c_str(), e2.c_str());
            all_ok = false;
            break;
        }
        int32_t ids1[kDflyMaxDrafts], ids2[kDflyMaxDrafts];
        float conf1[kDflyMaxDrafts], conf2[kDflyMaxDrafts];
        int made1 = 0, made2 = 0;
        const bool f1 = main_run->finish(ids1, conf1, made1, head_st, e1);
        const bool f2 = off_run->finish(ids2, conf2, made2, head_st, e2);
        if (!f1 || !f2 || made1 != made2 || made1 != n) {
            std::printf("%s n=%d finish failed: %s / %s made %d / %d\n", tag.c_str(), n, e1.c_str(), e2.c_str(), made1, made2);
            all_ok = false;
            break;
        }
        if (std::memcmp(ids1, ids2, (size_t) n * 4) != 0 || std::memcmp(conf1, conf2, (size_t) n * 4) != 0) {
            std::printf("%s n=%d picks or confidences differ\n", tag.c_str(), n);
            all_ok = false;
            break;
        }
        const int R = d.query_rows(n);
        std::vector<float> z1((size_t) R * E), z2((size_t) R * E);
        main_run->copy_block(z1.data(), R, head_st);
        off_run->copy_block(z2.data(), R, head_st);
        if (std::memcmp(z1.data(), z2.data(), z1.size() * 4) != 0) {
            std::printf("%s n=%d block outputs differ\n", tag.c_str(), n);
            all_ok = false;
            break;
        }
    }
    check(all_ok, tag + ": every block matches the head-card run bit for bit");
    // Also exercise the early-stop path through need() on both runners.
    {
        const int n = d.max_drafts();
        std::string e1, e2;
        const bool b1 = main_run->begin(anchor, pos, n, *tap, 0, caches.data(), head_st, e1);
        const bool b2 = off_run->begin(anchor, pos, n, *tap, 0, caches.data(), head_st, e2);
        int32_t ids1[kDflyMaxDrafts], ids2[kDflyMaxDrafts];
        float conf1[kDflyMaxDrafts], conf2[kDflyMaxDrafts];
        int made1 = 0, made2 = 0;
        const auto stop_early = [n](const float*, int j) { return j < n - 1; };
        const bool f1 = b1 && main_run->finish(ids1, conf1, made1, head_st, e1, {}, stop_early);
        const bool f2 = b2 && off_run->finish(ids2, conf2, made2, head_st, e2, {}, stop_early);
        check(f1 && f2 && made1 == made2 && made1 == n - 1 &&
                  std::memcmp(ids1, ids2, (size_t) made1 * 4) == 0 &&
                  std::memcmp(conf1, conf2, (size_t) made1 * 4) == 0,
              tag + ": early-stop path matches bit for bit");
    }
    main_run.reset();
    off_run.reset();
    tap.reset();
    {
        const basalt::core::OnDevice on(0);
        if (head_st) cudaStreamDestroy(head_st);
        cudaFree(dcache[0]);
        cudaFree(dcache[1]);
        cudaFree(dcells);
        cudaFree(dhid);
        cudaFree(dhead);
    }
    cudaDeviceSynchronize();
    check(cudaGetLastError() == cudaSuccess, tag + ": CUDA error state clean");
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 2) {
        std::printf("hy4flash_drafter_offload_test: needs two GPUs\n");
        return 77;
    }
    (void) cudaGetLastError();
    run_case(false);
    run_case(true);
    {   // the load-time per-slot reservation helper
        const basalt::core::OnDevice on(0);
        std::string err;
        std::vector<void*> held;
        const bool got = dfly_reserve_scratch(0, 4096, 2, held, err) && held.size() == 2;
        check(got, "reserve scratch holds one chunk per slot");
        dfly_release_scratch(0, held);
        check(held.empty() && cudaGetLastError() == cudaSuccess, "release scratch frees the chunks cleanly");
    }
    if (g_fail) std::printf("hy4flash_drafter_offload_test: %d failures\n", g_fail);
    return g_fail ? 1 : 0;
}