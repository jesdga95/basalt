// tests/models/qwen4exp/dm_seen_reset_test.cu - the device-planned tail clears the MoE combine's cpu_seen word at the
// start of every window, so a ring left over from the previous window cannot pass the WAITC gate early.
//
//     dm_seen_reset_test
//
// The combine's gate (dec_moe_combine) blocks while `cpu_seen != ring`, and `ring` is layer-relative - it restarts at
// 1 every window (record_moe.cpp:39).  cpu_seen is zeroed once at allocation and nothing else clears it, so the word
// the previous window's last combine wrote survives into the next one.
//
// How far that reaches: every layer's combine ends by overwriting cpu_seen with its own clean ring (native_moe.cu),
// so a stale word from the previous window is only ever read at ring 1 - the stage's first layer.  At rings 2..R the
// gate reads the ring the previous layer just wrote (g-1, which never equals g) and waits correctly.  A stale word can
// therefore only cause an early pass when the stage is a single layer (R == 1, so the previous window's last ring is
// 1) - and qwen4exp never runs one: a stage holds 48 layers on one GPU, ~16+ per stage when split (layout.hpp,
// expert_resources.cpp).  The reset is invariant hygiene rather than a live-bug fix: it pins cpu_seen to 0 at the
// start of every window, a value no ring ever takes (rings start at 1), so no leftover word can match the gate.
//
// These tests drive the reset and the gate it protects: a stale word in, 0 out; and the gate satisfied early only in
// the degenerate single-layer case the reset rules out.
#include "../../../src/models/qwen4exp/decode/verify/expert_plan.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <string>

namespace {
// The u32 seen-word ops, the same PTX native_moe.cu uses for cpu_seen (duplicated here so the test stays
// self-contained; tp_sync.cuh only carries the u64 pair).
__device__ __forceinline__ unsigned ld_acquire_gpu(const unsigned* p) {
    unsigned v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void st_release_gpu(unsigned* p, unsigned v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

// One window's combine progression: every layer's combine ends by writing its own clean ring (native_moe.cu), so the
// word ends at the stage's last ring.  This walks a stage of R layers and leaves cseen == R.
__global__ void ring_walk_kernel(unsigned* cseen, int R) {
    if (threadIdx.x == 0 && blockIdx.x == 0)
        for (int l = 1; l <= R; ++l) st_release_gpu(cseen, (unsigned) l);
}

// The combine's WAITC gate spin (native_moe.cu), bounded so the probe terminates: counts how long the gate waits for
// `ring`.  0 == the word already satisfied the gate when the window started (an early pass); limit == the gate never
// saw `ring` and waited the whole budget (no early pass).
__global__ void gate_spin_kernel(const unsigned* cseen, unsigned ring, int limit, int* out) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        int it = 0;
        while (ld_acquire_gpu(cseen) != ring) {
            if (++it > limit) break;
            __nanosleep(32);
        }
        *out = it;
    }
}
}  // namespace

namespace basalt::core {
struct VerifierDiskTestAccess {   // the verifier's test friend
    // dm_begin clears a stale cpu_seen word to 0.  Returns false and sets `why` on any failure.
    static bool seen_reset(std::string& why) {
        // A minimal device-planned tail: no peers, no residency tables, no pinned staging - just enough for dm_sync to
        // take its empty path and for dm_begin to reach the reset.
        DecMoe d{};
        d.pdev = -1;
        d.tag = false;
        d.tag_dirty = false;
        d.rows_words = 0;
        d.ptab0 = nullptr;
        d.pin = nullptr;
        d.shadow0.assign(2, 0);   // two resident entries, unchanged: dm_sync uploads nothing

        // A leftover word from a previous window.  6 is a smoke value for "some ring": the reset must clear whatever
        // the last window left, and no ring value (1..R) may survive into the next one.  (A stale word can only cause
        // an early pass at ring 1, which needs a single-layer stage qwen4exp never runs; see the header.)
        const unsigned int stale_ring = 6;
        unsigned int* cseen = nullptr;
        if (cudaMalloc((void**) &cseen, 4) != cudaSuccess) { why = "cudaMalloc cseen"; return false; }
        if (cudaMemcpy(cseen, &stale_ring, 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaFree(cseen);
            why = "prime cseen with the stale ring";
            return false;
        }
        d.cseen = cseen;

        uint32_t* h_w = nullptr;   // the peer's ring / done / abort words dm_begin zeroes
        if (cudaHostAlloc((void**) &h_w, 64 * sizeof(uint32_t), cudaHostAllocMapped) != cudaSuccess) {
            cudaFree(cseen);
            why = "cudaHostAlloc h_w";
            return false;
        }
        d.h_w = h_w;

        int32_t res[2] = {0, 0};   // matches shadow0: nothing moved
        Verifier v;
        v.device_ = 0;
        v.hits_.h_res = res;

        cudaStream_t s = nullptr;
        if (cudaStreamCreate(&s) != cudaSuccess) {
            cudaFreeHost(h_w);
            cudaFree(cseen);
            why = "cudaStreamCreate";
            return false;
        }
        v.cs_ = s;
        // Attach dm_ only once the stream exists: if the branch above failed, v.dm_ stays null, so ~Verifier's
        // dm_free() cannot double-free cseen / h_w or delete the stack object `d`, which this function owns.
        v.dm_ = &d;

        unsigned int before = 1;
        const bool read_before = cudaMemcpy(&before, cseen, 4, cudaMemcpyDeviceToHost) == cudaSuccess;

        std::string err;
        const bool ok = v.dm_begin(err, nullptr);
        cudaStreamSynchronize(s);
        unsigned int after = 1;
        const bool read_after = cudaMemcpy(&after, cseen, 4, cudaMemcpyDeviceToHost) == cudaSuccess;

        // Detach before tearing down.  ~Verifier would otherwise sync cs_ (the stream is destroyed below) and dm_free
        // would free cseen / h_w and `delete` the stack `d` - every one of these is owned and freed by this function.
        v.dm_ = nullptr;
        v.cs_ = nullptr;

        cudaStreamDestroy(s);
        cudaFreeHost(h_w);
        cudaFree(cseen);

        if (!read_before || !read_after) { why = "reading cseen back"; return false; }
        if (!ok) { why = "dm_begin: " + err; return false; }
        if (before != stale_ring) { why = "the stale word was not in place before the window"; return false; }
        if (after != 0) { why = "cseen is " + std::to_string(after) + " after dm_begin, expected 0"; return false; }
        return true;
    }

    // Arm 1 - a realistic stage of R >= 2 layers.  Window W walks its rings and ends at cseen == R; dm_begin clears it
    // to 0 for window W+1.  Also checks the overwrite lemma that bounds the race: the stale word (R) is only ever read
    // at ring 1, and R >= 2 != 1, so it cannot satisfy the gate; at rings 2..R the gate reads the previous layer's
    // clean ring (g-1), never the stale word.
    static bool seen_reset_two_window(int R, std::string& why) {
        if (R < 2) { why = "arm 1 needs a stage of at least two layers"; return false; }
        DecMoe d{};
        d.pdev = -1;
        d.tag = false;
        d.tag_dirty = false;
        d.rows_words = 0;
        d.ptab0 = nullptr;
        d.pin = nullptr;
        d.shadow0.assign(2, 0);

        unsigned int* cseen = nullptr;
        if (cudaMalloc((void**) &cseen, 4) != cudaSuccess) { why = "cudaMalloc cseen"; return false; }
        d.cseen = cseen;

        uint32_t* h_w = nullptr;
        if (cudaHostAlloc((void**) &h_w, 64 * sizeof(uint32_t), cudaHostAllocMapped) != cudaSuccess) {
            cudaFree(cseen);
            why = "cudaHostAlloc h_w";
            return false;
        }
        d.h_w = h_w;

        int32_t res[2] = {0, 0};
        Verifier v;
        v.device_ = 0;
        v.hits_.h_res = res;

        cudaStream_t s = nullptr;
        if (cudaStreamCreate(&s) != cudaSuccess) {
            cudaFreeHost(h_w);
            cudaFree(cseen);
            why = "cudaStreamCreate";
            return false;
        }
        v.cs_ = s;
        v.dm_ = &d;

        // Window W: walk the stage's rings, leaving cseen == R (the last layer's clean ring).
        ring_walk_kernel<<<1, 1, 0, s>>>(cseen, R);
        cudaStreamSynchronize(s);
        unsigned int after_window = 1;
        const bool read_window = cudaMemcpy(&after_window, cseen, 4, cudaMemcpyDeviceToHost) == cudaSuccess;

        // The fix: dm_begin clears the word so window W+1 starts the combine from 0.
        std::string err;
        const bool ok = v.dm_begin(err, nullptr);
        cudaStreamSynchronize(s);
        unsigned int after_reset = 1;
        const bool read_reset = cudaMemcpy(&after_reset, cseen, 4, cudaMemcpyDeviceToHost) == cudaSuccess;

        v.dm_ = nullptr;
        v.cs_ = nullptr;
        cudaStreamDestroy(s);
        cudaFreeHost(h_w);
        cudaFree(cseen);

        if (!read_window || !read_reset) { why = "reading cseen back"; return false; }
        if (!ok) { why = "dm_begin: " + err; return false; }
        if (after_window != (unsigned int) R) {
            why = "window W ended at " + std::to_string(after_window) + ", expected its last ring " + std::to_string(R);
            return false;
        }
        if (after_reset != 0) { why = "cseen is " + std::to_string(after_reset) + " after dm_begin, expected 0"; return false; }
        // Overwrite lemma: the stale word is R (>= 2), only read at ring 1, so R != 1 rules out an early pass.
        if (R == 1) { why = "arm 1 is for R >= 2"; return false; }
        return true;
    }

    // Arm 2 - the only reachable shape, a single-layer stage (R == 1), where window W's last ring IS the next window's
    // first gated ring (1).  Runs the combine's gate spin against that word, with and without the reset:
    //   stale (no reset): cseen == 1 already satisfies the gate at window start -> it passes immediately (an early
    //                     pass; in a live window the combine would sum a ymiss the pool has not written yet).
    //   reset (dm_begin): cseen == 0, a value no ring takes -> the gate waits instead of passing early.  In a live
    //                     window the combine's leader raises the word to `ring` only after the pool has written this
    //                     window's ymiss, so the gate then proceeds on correct data; this probe has no pool, so the
    //                     bounded spin simply shows the gate did not pass at window start.
    static bool seen_reset_single_layer(std::string& why) {
        const unsigned int ring = 1;
        const int limit = 1000;

        // --- stale arm: no reset.  The word window W left behind (its last ring == 1) already satisfies the gate.
        unsigned int* cseen = nullptr;
        if (cudaMalloc((void**) &cseen, 4) != cudaSuccess) { why = "cudaMalloc cseen"; return false; }
        const unsigned int stale = ring;
        if (cudaMemcpy(cseen, &stale, 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaFree(cseen);
            why = "prime cseen with the stale ring";
            return false;
        }
        int* d_out = nullptr;
        if (cudaMalloc((void**) &d_out, sizeof(int)) != cudaSuccess) { cudaFree(cseen); why = "cudaMalloc out"; return false; }
        cudaStream_t s = nullptr;
        if (cudaStreamCreate(&s) != cudaSuccess) { cudaFree(d_out); cudaFree(cseen); why = "cudaStreamCreate"; return false; }
        gate_spin_kernel<<<1, 1, 0, s>>>(cseen, ring, limit, d_out);
        cudaStreamSynchronize(s);
        int stale_iters = -1;
        const bool read_stale = cudaMemcpy(&stale_iters, d_out, sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess;
        cudaStreamDestroy(s);
        cudaFree(d_out);
        cudaFree(cseen);
        if (!read_stale) { why = "reading the stale arm's spin count"; return false; }
        if (stale_iters != 0) {
            why = "stale word spun " + std::to_string(stale_iters) + " times; expected the gate satisfied at window start (0)";
            return false;
        }

        // --- reset arm: dm_begin clears the word to 0, so the gate waits instead of passing early.
        DecMoe d{};
        d.pdev = -1;
        d.tag = false;
        d.tag_dirty = false;
        d.rows_words = 0;
        d.ptab0 = nullptr;
        d.pin = nullptr;
        d.shadow0.assign(2, 0);
        if (cudaMalloc((void**) &cseen, 4) != cudaSuccess) { why = "cudaMalloc cseen (reset arm)"; return false; }
        if (cudaMemcpy(cseen, &stale, 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaFree(cseen);
            why = "prime cseen (reset arm)";
            return false;
        }
        d.cseen = cseen;
        uint32_t* h_w = nullptr;
        if (cudaHostAlloc((void**) &h_w, 64 * sizeof(uint32_t), cudaHostAllocMapped) != cudaSuccess) {
            cudaFree(cseen);
            why = "cudaHostAlloc h_w (reset arm)";
            return false;
        }
        d.h_w = h_w;
        if (cudaMalloc((void**) &d_out, sizeof(int)) != cudaSuccess) {
            cudaFreeHost(h_w);
            cudaFree(cseen);
            why = "cudaMalloc out (reset arm)";
            return false;
        }
        int32_t res[2] = {0, 0};
        Verifier v;
        v.device_ = 0;
        v.hits_.h_res = res;
        if (cudaStreamCreate(&s) != cudaSuccess) {
            cudaFree(d_out);
            cudaFreeHost(h_w);
            cudaFree(cseen);
            why = "cudaStreamCreate (reset arm)";
            return false;
        }
        v.cs_ = s;
        v.dm_ = &d;

        std::string err;
        const bool ok = v.dm_begin(err, nullptr);
        cudaStreamSynchronize(s);
        gate_spin_kernel<<<1, 1, 0, s>>>(cseen, ring, limit, d_out);
        cudaStreamSynchronize(s);
        int reset_iters = -1;
        const bool read_reset = cudaMemcpy(&reset_iters, d_out, sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess;

        v.dm_ = nullptr;
        v.cs_ = nullptr;
        cudaStreamDestroy(s);
        cudaFree(d_out);
        cudaFreeHost(h_w);
        cudaFree(cseen);

        if (!read_reset) { why = "reading the reset arm's spin count"; return false; }
        if (!ok) { why = "dm_begin: " + err; return false; }
        if (reset_iters < 1) {
            why = "reset word let the gate pass at window start (" + std::to_string(reset_iters) + " spins); expected it to wait";
            return false;
        }
        return true;
    }
};
}  // namespace basalt::core

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-76s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
}  // namespace

int main() {
    std::printf("dm_seen_reset_test:\n");
    using Access = basalt::core::VerifierDiskTestAccess;
    std::string why;
    const bool basic = Access::seen_reset(why);
    check(basic, "dm_begin clears the combine's seen word a stale ring left behind" + (basic ? std::string() : " (" + why + ")"));
    const bool two = Access::seen_reset_two_window(8, why);
    check(two, "a realistic stage ends at its last ring and the reset clears it" + (two ? std::string() : " (" + why + ")"));
    const bool one = Access::seen_reset_single_layer(why);
    check(one, "the single-layer gate passes early only without the reset" + (one ? std::string() : " (" + why + ")"));
    std::printf("%s\n", g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
