// tests/models/qwen4exp/dm_seen_reset_test.cpp - the device-planned tail clears the MoE combine's cpu_seen word at the
// start of every window, so a ring left over from the previous window cannot pass the WAITC gate early.
//
//     dm_seen_reset_test
//
// The combine's gate (dec_moe_combine) blocks while `cpu_seen != ring`, and `ring` is layer-relative - it restarts at 1
// every window (record_moe.cpp).  cpu_seen is zeroed once at allocation and nothing else clears it, so the word the
// previous window's last combine wrote survives into the next one.  When that stale word happens to equal the next
// window's first gated ring, the gate is already satisfied: a block proceeds before the expert pool has written this
// window's ymiss, and the combine sums a stale miss.  dm_begin queues the reset ahead of the window, so every window
// starts the combine from 0 - a value no ring ever takes (rings start at 1), so no stale word can match.  This test
// drives that reset directly: a stale word in, 0 out.
#include "../../../src/models/qwen4exp/decode/verify/expert_plan.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <string>

namespace basalt::core {
struct VerifierDiskTestAccess {   // the verifier's test friend
    // dm_begin resets a stale cseen to 0.  Returns false and sets `why` on any failure.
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

        // The word the previous window left behind: its last ring.  Any non-zero ring can collide with the next
        // window's first gated ring; 6 stands in for one.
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
    const bool ok = Access::seen_reset(why);
    check(ok, "dm_begin clears the combine's seen word a stale ring left behind" + (ok ? std::string() : " (" + why + ")"));
    std::printf("%s\n", g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}