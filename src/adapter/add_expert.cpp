// src/adapter/add_expert.cpp - vectorized and parallelized CPU expert LoRA application.
#include "add_expert_internal.hpp"
#include "steps.hpp"

#include "basalt/artifact/dequant.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/process.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#if defined(BASALT_ARCH_ARM64)
#include <arm_neon.h>
#endif

namespace basalt::adapter {
namespace detail {

namespace {

constexpr size_t kScalarOutTile = 512;

inline float load_scalar_f16(const uint8_t* base, size_t idx) {
    uint16_t u;
    std::memcpy(&u, base + idx * 2, 2);
    return fp16_to_fp32(u);
}

inline float load_scalar_bf16(const uint8_t* base, size_t idx) {
    uint16_t u;
    std::memcpy(&u, base + idx * 2, 2);
    return bf16_to_fp32(u);
}

inline float load_scalar_f32(const uint8_t* base, size_t idx) {
    float v;
    std::memcpy(&v, base + idx * 4, 4);
    return v;
}

template <size_t Unit, float (*Load1)(const uint8_t*, size_t)>
void dot_rows_scalar_impl(const uint8_t* a_expert, size_t in, float scale,
                          const float* h, size_t r0, size_t r1, float* z) {
    const size_t row_bytes = in * Unit;
    for (size_t r = r0; r < r1; ++r) {
        const uint8_t* a_row = a_expert + r * row_bytes;
        float lane[16] = {};
        for (size_t i = 0; i < in; ++i) {
            lane[i & 15u] += Load1(a_row, i) * h[i];
        }
        float sum = 0.0f;
        for (const float l : lane) sum += l;
        z[r] = sum * scale;
    }
}

template <size_t Unit, float (*Load1)(const uint8_t*, size_t)>
void axpy_cols_scalar_impl(const uint8_t* b_expert, size_t R, size_t out,
                           const float* z, size_t j0, size_t j1, float* y) {
    const size_t row_bytes = out * Unit;
    for (size_t t0 = j0; t0 < j1; t0 += kScalarOutTile) {
        const size_t t1 = std::min(t0 + kScalarOutTile, j1);
        for (size_t r = 0; r < R; ++r) {
            const uint8_t* b_row = b_expert + r * row_bytes;
            const float zr = z[r];
            for (size_t j = t0; j < t1; ++j) {
                y[j] += zr * Load1(b_row, j);
            }
        }
    }
}

#if defined(BASALT_ARCH_ARM64)

struct NeonF16 {
    static constexpr size_t kUnit = 2;

    static inline float32x4_t load4(const uint8_t* base, size_t idx) {
        uint16_t tmp[4];
        std::memcpy(tmp, base + idx * 2, sizeof(tmp));
        return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(tmp)));
    }

    static inline float load1(const uint8_t* base, size_t idx) {
        return load_scalar_f16(base, idx);
    }
};

struct NeonBF16 {
    static constexpr size_t kUnit = 2;

    static inline float32x4_t load4(const uint8_t* base, size_t idx) {
        uint16_t tmp[4];
        std::memcpy(tmp, base + idx * 2, sizeof(tmp));
        return vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vld1_u16(tmp)), 16));
    }

    static inline float load1(const uint8_t* base, size_t idx) {
        return load_scalar_bf16(base, idx);
    }
};

struct NeonF32 {
    static constexpr size_t kUnit = 4;

    static inline float32x4_t load4(const uint8_t* base, size_t idx) {
        float tmp[4];
        std::memcpy(tmp, base + idx * 4, sizeof(tmp));
        return vld1q_f32(tmp);
    }

    static inline float load1(const uint8_t* base, size_t idx) {
        return load_scalar_f32(base, idx);
    }
};

template <typename Loader>
void dot_rows_neon_impl(const uint8_t* a_expert, size_t in, float scale,
                        const float* h, size_t r0, size_t r1, float* z) {
    const size_t row_bytes = in * Loader::kUnit;
    for (size_t r = r0; r < r1; ++r) {
        const uint8_t* a_row = a_expert + r * row_bytes;
        float32x4_t c0 = vdupq_n_f32(0.0f);
        float32x4_t c1 = vdupq_n_f32(0.0f);
        float32x4_t c2 = vdupq_n_f32(0.0f);
        float32x4_t c3 = vdupq_n_f32(0.0f);
        size_t i = 0;
        for (; i + 16 <= in; i += 16) {
            c0 = vaddq_f32(c0, vmulq_f32(Loader::load4(a_row, i + 0), vld1q_f32(h + i + 0)));
            c1 = vaddq_f32(c1, vmulq_f32(Loader::load4(a_row, i + 4), vld1q_f32(h + i + 4)));
            c2 = vaddq_f32(c2, vmulq_f32(Loader::load4(a_row, i + 8), vld1q_f32(h + i + 8)));
            c3 = vaddq_f32(c3, vmulq_f32(Loader::load4(a_row, i + 12), vld1q_f32(h + i + 12)));
        }
        float lane[16];
        vst1q_f32(lane + 0, c0);
        vst1q_f32(lane + 4, c1);
        vst1q_f32(lane + 8, c2);
        vst1q_f32(lane + 12, c3);
        for (; i < in; ++i) lane[i & 15u] += Loader::load1(a_row, i) * h[i];
        float sum = 0.0f;
        for (int k = 0; k < 16; ++k) sum += lane[k];
        z[r] = sum * scale;
    }
}

template <typename Loader>
void axpy_cols_neon_impl(const uint8_t* b_expert, size_t R, size_t out,
                         const float* z, size_t j0, size_t j1, float* y) {
    const size_t row_bytes = out * Loader::kUnit;
    for (size_t t0 = j0; t0 < j1; t0 += kScalarOutTile) {
        const size_t t1 = std::min(t0 + kScalarOutTile, j1);
        size_t r = 0;
        for (; r + 4 <= R; r += 4) {
            const uint8_t* b0 = b_expert + (r + 0) * row_bytes;
            const uint8_t* b1 = b_expert + (r + 1) * row_bytes;
            const uint8_t* b2 = b_expert + (r + 2) * row_bytes;
            const uint8_t* b3 = b_expert + (r + 3) * row_bytes;
            const float z0 = z[r + 0], z1 = z[r + 1], z2 = z[r + 2], z3 = z[r + 3];
            const float32x4_t vz0 = vdupq_n_f32(z0);
            const float32x4_t vz1 = vdupq_n_f32(z1);
            const float32x4_t vz2 = vdupq_n_f32(z2);
            const float32x4_t vz3 = vdupq_n_f32(z3);
            size_t j = t0;
            for (; j + 4 <= t1; j += 4) {
                float32x4_t vy = vld1q_f32(y + j);
                vy = vaddq_f32(vy, vmulq_f32(vz0, Loader::load4(b0, j)));
                vy = vaddq_f32(vy, vmulq_f32(vz1, Loader::load4(b1, j)));
                vy = vaddq_f32(vy, vmulq_f32(vz2, Loader::load4(b2, j)));
                vy = vaddq_f32(vy, vmulq_f32(vz3, Loader::load4(b3, j)));
                vst1q_f32(y + j, vy);
            }
            for (; j < t1; ++j) {
                float yv = y[j];
                yv += z0 * Loader::load1(b0, j);
                yv += z1 * Loader::load1(b1, j);
                yv += z2 * Loader::load1(b2, j);
                yv += z3 * Loader::load1(b3, j);
                y[j] = yv;
            }
        }
        for (; r < R; ++r) {
            const uint8_t* b0 = b_expert + r * row_bytes;
            const float z0 = z[r];
            const float32x4_t vz0 = vdupq_n_f32(z0);
            size_t j = t0;
            for (; j + 4 <= t1; j += 4) {
                float32x4_t vy = vld1q_f32(y + j);
                vy = vaddq_f32(vy, vmulq_f32(vz0, Loader::load4(b0, j)));
                vst1q_f32(y + j, vy);
            }
            for (; j < t1; ++j) y[j] += z0 * Loader::load1(b0, j);
        }
    }
}

#endif  // BASALT_ARCH_ARM64

// ---- Persistent lightweight worker pool for large MoE LoRA expert applications ----
constexpr int kMaxPoolThreads = 8;
constexpr int kWorkerPauseSpins = 400;
constexpr int kWorkerYieldSpins = 4;
constexpr int kCallerPauseSpins = 256;

// Minimum elements per thread to amortize spin-wakeup (~1-2 us) and keep tiny shapes inline.
constexpr size_t kMinDotWorkPerThread = 32768;
constexpr size_t kMinAxpyWorkPerThread = 32768;
// Column block alignment (64 floats = 256 bytes = 4 cache lines) prevents false sharing on y[].
constexpr size_t kColBlockSize = 64;

// Set in a forked child via platform::register_atfork_child so it falls back to inline execution instead of deadlocking
// on inherited worker_count_ whose threads no longer exist in the child process.
std::atomic<bool> g_forked_child{false};

void on_fork_child() {
    g_forked_child.store(true, std::memory_order_release);
}

struct WorkerSlot {
    std::atomic<uint64_t> work_epoch{0};
    std::atomic<bool> sleeping{false};
    std::mutex mu;
    std::condition_variable cv;
};

struct PoolJob {
    void (*fn)(void*, size_t, size_t) = nullptr;
    void* ctx = nullptr;
    size_t units = 0;
    int n_shards = 1;
};

class AdapterPool {
public:
    AdapterPool() {
        platform::register_atfork_child(on_fork_child);
    }
    AdapterPool(const AdapterPool&) = delete;
    AdapterPool& operator=(const AdapterPool&) = delete;

    void run(size_t units, int threads, void (*fn)(void*, size_t, size_t), void* ctx) {
        const int n = std::min<int>(threads, kMaxPoolThreads);
        if (n <= 1 || units <= 1) {
            fn(ctx, 0, units);
            return;
        }
        bool expected = false;
        if (!busy_.compare_exchange_strong(expected, true, std::memory_order_acquire, std::memory_order_relaxed)) {
            // Concurrent caller: execute inline without blocking or deadlocking.
            fn(ctx, 0, units);
            return;
        }
        struct BusyGuard {
            std::atomic<bool>& flag;
            ~BusyGuard() { flag.store(false, std::memory_order_release); }
        } guard{busy_};

        const int need = n - 1;
        const int have = ensure_workers(need);
        const int active_workers = std::min(need, have);
        if (active_workers <= 0) {
            fn(ctx, 0, units);
            return;
        }
        const int actual_shards = active_workers + 1;

        job_.fn = fn;
        job_.ctx = ctx;
        job_.units = units;
        job_.n_shards = actual_shards;
        remaining_.store(active_workers, std::memory_order_release);

        for (int i = 0; i < active_workers; ++i) {
            WorkerSlot& slot = *slots_[static_cast<size_t>(i)];
            slot.work_epoch.fetch_add(1, std::memory_order_seq_cst);
            if (slot.sleeping.load(std::memory_order_seq_cst)) {
                std::lock_guard<std::mutex> lk(slot.mu);
                slot.cv.notify_one();
            }
        }

        // Caller executes shard 0 directly.
        const size_t hi0 = units / static_cast<size_t>(actual_shards);
        fn(ctx, 0, hi0);

        int spins = 0;
        while (remaining_.load(std::memory_order_acquire) != 0) {
            if (spins < kCallerPauseSpins) {
                platform::cpu_relax();
                ++spins;
            } else {
                std::this_thread::yield();
            }
        }
    }

private:
    int ensure_workers(int need) {
        while (worker_count_ < need) {
            const int id = worker_count_;
            try {
                slots_[static_cast<size_t>(id)] = std::make_unique<WorkerSlot>();
                workers_[static_cast<size_t>(id)] = std::thread([this, id] { worker_loop(id); });
                ++worker_count_;
            } catch (const std::exception&) {
                slots_[static_cast<size_t>(id)].reset();
                break;
            }
        }
        return worker_count_;
    }

    void worker_loop(int id) {
        WorkerSlot& slot = *slots_[static_cast<size_t>(id)];
        uint64_t seen = 0;
        for (;;) {
            uint64_t cur = slot.work_epoch.load(std::memory_order_acquire);
            if (cur == seen) {
                for (int s = 0; s < kWorkerPauseSpins; ++s) {
                    platform::cpu_relax();
                    cur = slot.work_epoch.load(std::memory_order_acquire);
                    if (cur != seen) break;
                }
            }
            if (cur == seen) {
                for (int y = 0; y < kWorkerYieldSpins; ++y) {
                    std::this_thread::yield();
                    cur = slot.work_epoch.load(std::memory_order_acquire);
                    if (cur != seen) break;
                }
            }
            if (cur == seen) {
                std::unique_lock<std::mutex> lk(slot.mu);
                slot.sleeping.store(true, std::memory_order_seq_cst);
                slot.cv.wait(lk, [&] {
                    cur = slot.work_epoch.load(std::memory_order_seq_cst);
                    return cur != seen;
                });
                slot.sleeping.store(false, std::memory_order_relaxed);
            }
            if (cur == seen) continue;
            seen = cur;

            const size_t shard = static_cast<size_t>(id + 1);
            const size_t n = static_cast<size_t>(job_.n_shards);
            const size_t lo = (job_.units * shard) / n;
            const size_t hi = (job_.units * (shard + 1)) / n;
            if (lo < hi) {
                job_.fn(job_.ctx, lo, hi);
            }
            remaining_.fetch_sub(1, std::memory_order_acq_rel);
        }
    }

    std::atomic<bool> busy_{false};
    int worker_count_ = 0;
    PoolJob job_;
    std::array<std::thread, kMaxPoolThreads - 1> workers_{};
    std::atomic<int> remaining_{0};
    std::array<std::unique_ptr<WorkerSlot>, kMaxPoolThreads - 1> slots_{};
};

// Leaked on purpose and never destroyed (matching src/core/trace_recorder.cpp): avoids joining threads
// during static destruction / std::exit teardown where the OS ends worker threads with the process.
AdapterPool& pool() {
    static AdapterPool* const p = new AdapterPool();
    return *p;
}

int max_pool_threads() {
    static const int hw = [] {
        const unsigned c = std::thread::hardware_concurrency();
        return std::max(1, std::min<int>(c > 0 ? static_cast<int>(c) : 1, kMaxPoolThreads));
    }();
    return hw;
}

using DotFn = void (*)(const uint8_t*, Num, size_t, float, const float*, size_t, size_t, float*);
using AxpyFn = void (*)(const uint8_t*, Num, size_t, size_t, const float*, size_t, size_t, float*);

struct DotCtx {
    DotFn fn;
    const uint8_t* a_expert;
    Num type;
    size_t in;
    float scale;
    const float* h;
    float* z;
};

void dot_thunk(void* raw, size_t r0, size_t r1) {
    auto* c = static_cast<DotCtx*>(raw);
    c->fn(c->a_expert, c->type, c->in, c->scale, c->h, r0, r1, c->z);
}

struct AxpyCtx {
    AxpyFn fn;
    const uint8_t* b_expert;
    Num type;
    size_t R;
    size_t out;
    const float* z;
    float* y;
};

void axpy_thunk(void* raw, size_t b0, size_t b1) {
    auto* c = static_cast<AxpyCtx*>(raw);
    const size_t j0 = b0 * kColBlockSize;
    const size_t j1 = std::min(b1 * kColBlockSize, c->out);
    if (j0 < j1) {
        c->fn(c->b_expert, c->type, c->R, c->out, c->z, j0, j1, c->y);
    }
}

}  // namespace

void dot_rows_scalar(const uint8_t* a_expert, Num type, size_t in, float scale,
                     const float* h, size_t r0, size_t r1, float* z) {
    if (type == Num::F16) {
        dot_rows_scalar_impl<2, load_scalar_f16>(a_expert, in, scale, h, r0, r1, z);
    } else if (type == Num::BF16) {
        dot_rows_scalar_impl<2, load_scalar_bf16>(a_expert, in, scale, h, r0, r1, z);
    } else {
        dot_rows_scalar_impl<4, load_scalar_f32>(a_expert, in, scale, h, r0, r1, z);
    }
}

void axpy_cols_scalar(const uint8_t* b_expert, Num type, size_t R, size_t out,
                      const float* z, size_t j0, size_t j1, float* y) {
    if (type == Num::F16) {
        axpy_cols_scalar_impl<2, load_scalar_f16>(b_expert, R, out, z, j0, j1, y);
    } else if (type == Num::BF16) {
        axpy_cols_scalar_impl<2, load_scalar_bf16>(b_expert, R, out, z, j0, j1, y);
    } else {
        axpy_cols_scalar_impl<4, load_scalar_f32>(b_expert, R, out, z, j0, j1, y);
    }
}

#if defined(BASALT_ARCH_ARM64)
void dot_rows_neon(const uint8_t* a_expert, Num type, size_t in, float scale,
                   const float* h, size_t r0, size_t r1, float* z) {
    if (type == Num::F16) {
        dot_rows_neon_impl<NeonF16>(a_expert, in, scale, h, r0, r1, z);
    } else if (type == Num::BF16) {
        dot_rows_neon_impl<NeonBF16>(a_expert, in, scale, h, r0, r1, z);
    } else {
        dot_rows_neon_impl<NeonF32>(a_expert, in, scale, h, r0, r1, z);
    }
}

void axpy_cols_neon(const uint8_t* b_expert, Num type, size_t R, size_t out,
                    const float* z, size_t j0, size_t j1, float* y) {
    if (type == Num::F16) {
        axpy_cols_neon_impl<NeonF16>(b_expert, R, out, z, j0, j1, y);
    } else if (type == Num::BF16) {
        axpy_cols_neon_impl<NeonBF16>(b_expert, R, out, z, j0, j1, y);
    } else {
        axpy_cols_neon_impl<NeonF32>(b_expert, R, out, z, j0, j1, y);
    }
}
#endif

}  // namespace detail

void add_expert(const Factors& f, const Place& p, int expert, const float* h, float* y) {
    if (f.rank <= 0 || p.in <= 0 || p.out <= 0 || expert < 0) return;

    const size_t in = static_cast<size_t>(p.in);
    const size_t out = static_cast<size_t>(p.out);
    const size_t R = static_cast<size_t>(f.rank);

    const size_t unit = detail::size_of(f.type);
    const uint8_t* a_expert = f.a.data() + static_cast<size_t>(expert) * R * in * unit;
    const uint8_t* b_expert = f.b.data() + static_cast<size_t>(expert) * R * out * unit;

    detail::DotFn dot_fn = detail::dot_rows_scalar;
    detail::AxpyFn axpy_fn = detail::axpy_cols_scalar;
#if defined(BASALT_ARCH_X86)
    static const bool use_avx2 = platform::cpu_has_avx2();
    if (use_avx2) {
        dot_fn = detail::dot_rows_avx2;
        axpy_fn = detail::axpy_cols_avx2;
    }
#elif defined(BASALT_ARCH_ARM64)
    dot_fn = detail::dot_rows_neon;
    axpy_fn = detail::axpy_cols_neon;
#endif

    float z_stack[kMaxRank];
    std::vector<float> z_heap;
    float* z = z_stack;
    if (R > static_cast<size_t>(kMaxRank)) {
        z_heap.resize(R);
        z = z_heap.data();
    }

    const int max_t = detail::max_pool_threads();
    const bool pool_live = max_t > 1 && !detail::g_forked_child.load(std::memory_order_acquire);

    // Phase 1: z[r] = scale * dot(A_e[r], h) for r in 0..R-1.
    const size_t dot_work = R * in;
    if (pool_live && R >= 4 && dot_work >= 2 * detail::kMinDotWorkPerThread) {
        const int n_t = std::min<int>(max_t, static_cast<int>(std::min<size_t>(R, dot_work / detail::kMinDotWorkPerThread)));
        detail::DotCtx ctx{dot_fn, a_expert, f.type, in, f.scale, h, z};
        detail::pool().run(R, n_t, detail::dot_thunk, &ctx);
    } else {
        dot_fn(a_expert, f.type, in, f.scale, h, 0, R, z);
    }

    // Phase 2: y[j] += sum_r z[r] * B_e[r, j] for j in 0..out-1.
    const size_t axpy_work = R * out;
    const size_t n_blocks = (out + detail::kColBlockSize - 1) / detail::kColBlockSize;
    if (pool_live && n_blocks >= 2 && axpy_work >= 2 * detail::kMinAxpyWorkPerThread) {
        const int n_t = std::min<int>(max_t, static_cast<int>(std::min<size_t>(n_blocks, axpy_work / detail::kMinAxpyWorkPerThread)));
        detail::AxpyCtx ctx{axpy_fn, b_expert, f.type, R, out, z, y};
        detail::pool().run(n_blocks, n_t, detail::axpy_thunk, &ctx);
    } else {
        axpy_fn(b_expert, f.type, R, out, z, 0, out, y);
    }
}

}  // namespace basalt::adapter
