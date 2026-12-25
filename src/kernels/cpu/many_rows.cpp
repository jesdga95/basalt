// src/kernels/cpu/many_rows.cpp - lab: ManyRows over the pool's threads, on the kernel of iq1s_many.hpp.
#include "basalt/kernels/cpu/many_rows.hpp"

#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"
#include "basalt/platform/memory.hpp"

#include "iq1s_many.hpp"

#include <atomic>
#include <functional>

namespace basalt::kernels::cpu {
namespace {

/// The format of a ggml type, and whether there is one.
bool form_of(int type, many::Form& f) {
    f = type == 29 ? many::Form::iq1m : type == 16 ? many::Form::iq2xxs : many::Form::iq1s;
    return type == 19 || type == 29 || type == 16;
}
const uint64_t* grid_of(many::Form f) { return f == many::Form::iq2xxs ? iq2xxs_grid : iq1s_grid; }

/// 64-byte aligned room that only grows.
template <class T>
struct Room {
    T* p = nullptr;
    size_t n = 0;
    T* get(size_t want) {
        if (want > n) {
            platform::free_aligned(p);
            n = want + want / 4;
            p = static_cast<T*>(platform::alloc_aligned(n * sizeof(T), 64));
        }
        return p;
    }
    ~Room() { platform::free_aligned(p); }
};

}  // namespace

struct ManyRows::Impl {
    Room<uint8_t> xq, hq;
    Room<float> h;

    // `n` tasks over the pool's parked workers and this thread; back when all are done. A worker finishes the task it took, also when another batch calls the pool away: this thread takes what is left
    struct Work {
        const std::function<void(int, many::Scratch&, std::vector<float>&)>* fn;
        int n;
        std::atomic<int> next{0};
        void go(const std::atomic<bool>* stop) {
            thread_local std::unique_ptr<many::Scratch> k;
            thread_local std::vector<float> sums;
            if (!k) k = std::make_unique<many::Scratch>();
            for (int t; (stop == nullptr || !stop->load(std::memory_order_relaxed)) && (t = next.fetch_add(1, std::memory_order_relaxed)) < n;) (*fn)(t, *k, sums);
        }
    };
    static void all(ExpertPool& pool, int n, const std::function<void(int, many::Scratch&, std::vector<float>&)>& fn) {
        Work w{&fn, n};
        if (n > 1) pool.idle_start([](void* c, int, int, const std::atomic<bool>& stop) { static_cast<Work*>(c)->go(&stop); }, &w);
        w.go(nullptr);
        if (n > 1) pool.idle_finish(&w);
    }
};

ManyRows::ManyRows() : i_(std::make_unique<Impl>()) {}
ManyRows::~ManyRows() = default;

bool ManyRows::fits(const NativeFmt& f) {
    static const bool cpu = cpu_avx512_ok();
    many::Form g, d;
    return cpu && form_of(f.gu_type, g) && form_of(f.d_type, d) && (f.up_type < 0 || f.up_type == f.gu_type) && f.tail == 0 && f.gate_softcap <= 0.f && f.up_softcap <= 0.f && !f.gelu && f.relu2_cap <= 0.f && !f.down_sectors &&
           f.n_embd % many::kBlock == 0 && f.n_ff % many::kBlock == 0 && f.gu_row == (size_t) (f.n_embd / many::kBlock) * many::block_bytes(g) && f.d_row == (size_t) (f.n_ff / many::kBlock) * many::block_bytes(d);
}

void ManyRows::run(const NativeFmt& f, const std::vector<Expert>& experts, int k, const float* x, int T, const float* w, bool sum, float* out, ExpertPool& pool) {
    const int64_t N = f.n_embd, F = f.n_ff;
    many::Form gu, down;
    (void) form_of(f.gu_type, gu), (void) form_of(f.d_type, down);
    const size_t xb = many::row_bytes(N), hb = many::row_bytes(F);
    std::vector<int> first;   // each expert's first pair
    int pairs = 0;
    for (const Expert& e : experts) first.push_back(pairs), pairs += (int) e.pairs.size();
    if (pairs == 0) return;
    std::vector<uint8_t> asked((size_t) T, 0);
    for (const Expert& e : experts)
        for (int32_t p : e.pairs) asked[(size_t) (p / k)] = 1;
    uint8_t* const xq = i_->xq.get((size_t) T * xb);
    float* const h = i_->h.get((size_t) pairs * (size_t) F);
    uint8_t* const hq = i_->hq.get((size_t) pairs * hb);
    constexpr int kSome = 16;
    Impl::all(pool, (T + kSome - 1) / kSome, [&](int j, many::Scratch&, std::vector<float>&) {
        for (int t = j * kSome; t < std::min(T, (j + 1) * kSome); ++t)
            if (asked[(size_t) t]) many::pack_row(x + (size_t) t * (size_t) N, N, xq + (size_t) t * xb);
    });
    // gate and up: a strip of the rows of a few experts a task, so that a thread knows what it reads next
    const int strips = (int) ((F + many::kStrip - 1) / many::kStrip);
    constexpr int kFew = 4;
    const int groups = ((int) experts.size() + kFew - 1) / kFew;
    Impl::all(pool, groups * strips, [&](int j, many::Scratch& s, std::vector<float>& sums) {
        const int r0 = j % strips * many::kStrip, r1 = std::min<int>((int) F, r0 + many::kStrip);
        const size_t e0 = (size_t) (j / strips) * kFew, e1 = std::min(experts.size(), e0 + kFew), at = (size_t) r0 * f.gu_row, bytes = (size_t) (r1 - r0) * f.gu_row;
        std::vector<const uint8_t*> y;
        std::vector<float*> to;
        for (size_t e = e0; e < e1; ++e) {
            const int n = (int) experts[e].pairs.size();
            const size_t stride = ((size_t) n + 15) & ~(size_t) 15;
            sums.resize(std::max(sums.size(), 2 * many::kStrip * stride));
            y.resize((size_t) n), to.resize((size_t) n);
            for (int i = 0; i < n; ++i) y[(size_t) i] = xq + (size_t) (experts[e].pairs[(size_t) i] / k) * xb, to[(size_t) i] = h + (size_t) (first[e] + i) * (size_t) F;
            many::Ahead next;
            if (e + 1 < e1) next.p[0] = experts[e + 1].blob + at, next.p[1] = next.p[0] + f.up_off, next.left[0] = next.left[1] = bytes;
            many::strip(gu, experts[e].blob, f.up_off, 2, f.gu_row, N, grid_of(gu), y.data(), n, r0, r1, sums.data(), stride, s, next);
            many::glu(sums.data(), sums.data() + many::kStrip * stride, stride, n, r0, r1, f.swiglu_limit, to.data());
        }
    });
    Impl::all(pool, (pairs + kSome - 1) / kSome, [&](int j, many::Scratch&, std::vector<float>&) {
        for (int i = j * kSome; i < std::min(pairs, (j + 1) * kSome); ++i) many::pack_row(h + (size_t) i * (size_t) F, F, hq + (size_t) i * hb);
    });
    // down: a strip of the outputs a task, over all experts, so that no two threads add to the same values
    constexpr int kOut = 64;
    Impl::all(pool, (int) ((N + kOut - 1) / kOut), [&](int j, many::Scratch& s, std::vector<float>& sums) {
        const int r0 = j * kOut, r1 = std::min<int>((int) N, r0 + kOut);
        if (sum)
            for (int t = 0; t < T; ++t) std::memset(out + (size_t) t * (size_t) N + r0, 0, (size_t) (r1 - r0) * 4);
        std::vector<const uint8_t*> y;
        for (size_t e = 0; e < experts.size(); ++e) {
            const int n = (int) experts[e].pairs.size();
            const size_t stride = ((size_t) n + 15) & ~(size_t) 15;
            sums.resize(std::max(sums.size(), many::kStrip * stride));
            y.resize((size_t) n);
            for (int i = 0; i < n; ++i) y[(size_t) i] = hq + (size_t) (first[e] + i) * hb;
            many::Ahead next;
            if (e + 1 < experts.size()) next.p[0] = experts[e + 1].blob + f.down_off + (size_t) r0 * f.d_row, next.left[0] = (size_t) (r1 - r0) * f.d_row;
            many::strip(down, experts[e].blob + f.down_off, 0, 1, f.d_row, F, grid_of(down), y.data(), n, r0, r1, sums.data(), stride, s, next);
            for (int i = 0; i < n; ++i) {
                const int32_t p = experts[e].pairs[(size_t) i];
                float* const o = out + (sum ? (size_t) (p / k) : (size_t) (first[e] + i)) * (size_t) N;
                if (sum) {
                    const float a = w[p];
                    for (int r = r0; r < r1; ++r) o[r] += a * sums[(size_t) (r - r0) * stride + (size_t) i];
                } else {
                    for (int r = r0; r < r1; ++r) o[r] = sums[(size_t) (r - r0) * stride + (size_t) i];
                }
            }
        }
    });
}

}  // namespace basalt::kernels::cpu
