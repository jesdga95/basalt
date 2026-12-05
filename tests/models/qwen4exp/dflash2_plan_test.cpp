// tests/models/qwen4exp/dflash2_plan_test.cpp - the DFlash 2 drafter's device plan against the buffers load and bind
// allocate, at the shapes of Qwen4-35B-A3B's DFlash 2 section: both lanes, the block's scratch, the fp32 norms, the
// rounding's staging, the weights as BF16 and NVFP4 store them, and the head's buffers for a screened Q8_0 head and an
// unscreened head of the same width.  The window gemm's workspace comes in as fixed counts, so no device is touched.
#include "basalt/models/qwen4exp/decode/dflash2.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/q80_screen.hpp"

#include <algorithm>
#include <cstdio>

using namespace basalt::core;

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

static uint64_t q8(uint64_t rows, uint64_t K) { return rows * K / 32 * 34; }
static uint64_t nvfp4(uint64_t rows, uint64_t K) { return rows * K / 64 * 36; }

int main() {
    Dflash2Config c;
    c.layers = 5; c.block = 8; c.window = 2048; c.n_head = 16; c.n_kv = 2; c.head_dim = 128; c.ff = 6144;
    c.conv_group = 16; c.rank = 256; c.top_k = 16; c.mask_id = 248077;
    c.targets = {19, 23, 27, 31, 35};
    ModelGeometry g;
    g.n_embd = 2048;
    const uint64_t L = 5, N = 2048, NT = 5, R = Dflash2Drafter::kTapRows, KV = 256, B = 8, AQ = 2048, FF = 6144, HD = 128;
    const uint64_t CONV = 4 * (N / 16), RANK = 256, VOCAB = 248320;
    const uint64_t section = 790326352;
    const uint64_t P = 123456, T = 789;   // a lane's window gemm workspace: partial sums and tickets
    const uint64_t MiB = 1ull << 20;

    // the head's buffers at one width: a Q8_0 head screens, a Q6_K head takes the logits path
    const Dflash2HeadBuffers q8h = Dflash2HeadBuffers::of(8, (int64_t) VOCAB, (int64_t) N, (int) B);
    const Dflash2HeadBuffers q6h = Dflash2HeadBuffers::of(14, (int64_t) VOCAB, (int64_t) N, (int) B);
    check(q8h.screened && q8h.rows == basalt::kernels::q80_screen_bytes((int) N, VOCAB) &&
              q8h.scratch == basalt::kernels::q80_screen_topk_scratch_bytes(VOCAB, (int) B),
          "a Q8_0 head: its 2-bit copy and the screen's scratch");
    check(!q6h.screened && q6h.rows == B * VOCAB * 4 &&
              q6h.scratch == basalt::kernels::row_logprobs_scratch_floats((int) B, (int) VOCAB) * 4,
          "a Q6_K head: the block's logits and their log-prob scratch");

    for (Dflash2Weights wf : {Dflash2Weights::Bf16, Dflash2Weights::Nvfp4}) {
        const bool rounded = wf == Dflash2Weights::Nvfp4;
        std::printf("-- %s weights\n", rounded ? "nvfp4" : "bf16");
        const Dflash2Scratch s = Dflash2Scratch::of(c, (int64_t) N, wf, P, T);
        // a lane: taps fp32 and bf16, the context rows, k and v rows, positions, the window gemm's workspace
        const uint64_t lane = R * NT * N * 4 + R * NT * N * 2 + R * N * 4 + 2 * R * KV * 4 + R * 3 * 4 + (P + T) * 4;
        check(s.lane() == lane, "a lane's buffers");
        // the block: xn, x, bh, tmp; q, qo, ao; g, u, h; positions; the convolutions' kernels; attention over the ring's
        // cells, 64 past them and the block; the selector's rows and its pair scores; the mask rows; the head's input; log-probs; SwiGLU
        // rows; four id rows
        const uint64_t att = basalt::kernels::gqa_decode_scratch_floats(2048 + 64 + 64 + 8, 8, 16, 128) * 4;
        const uint64_t act_h = rounded ? basalt::kernels::wgemm::act_bytes(6144) : 0;
        const uint64_t block = 4 * B * N * 4 + 3 * B * AQ * 4 + 3 * B * FF * 4 + B * 3 * 4 + B * CONV * 4 + att + B * RANK * 4 +
                               basalt::kernels::candidate_path_pair_floats((int) B - 1, 16) * 4 +
                               (B - 1) * N * 4 +
                               (B * N * 2 + 4096) + B * basalt::kernels::kLogprobStride * 4 + act_h + 4 * 64 * 4;
        check(s.block() == block, "the block's buffers");
        // hidden_norm and norm, then per layer two norms of n_embd, q_norm and k_norm, two base kernels of 4 x n_embd
        const uint64_t f32 = (2 * N + L * (2 * N + 2 * HD + 8 * N)) * 4;
        check(s.f32 == f32, "the fp32 norms and base kernels");
        const uint64_t scales = rounded ? L * 7 * 16 : 0;
        const uint64_t staging = rounded ? std::max({q8(N, N * NT), q8(AQ, N), q8(N, AQ), q8(FF, N), q8(N, FF)}) : 0;
        check(s.scales == scales && s.staging == staging, "the NVFP4 multipliers and the Q8_0 staging");
        const uint64_t scratch = 2 * lane + block + f32 + scales + staging;
        check(s.total() == scratch, "two lanes, the block, fp32, multipliers and staging in the total");

        // the weights on the device: the section as stored, or with each projection rounded and the fp32 tensors moved out
        uint64_t weights = section;
        if (rounded) {
            const uint64_t proj_bf16 = (N * N * NT + L * (AQ * N + 2 * KV * N + N * AQ + 2 * FF * N + N * FF + 2 * CONV * N)) * 2;
            const uint64_t proj = q8(N, N * NT) +
                                  L * (nvfp4(AQ, N) + 2 * nvfp4(KV, N) + nvfp4(N, AQ) + 2 * nvfp4(FF, N) + nvfp4(N, FF) +
                                       2 * q8(CONV, N));
            weights = section - proj_bf16 - f32 / 2 + proj;
        }
        const uint64_t ring = L * 2 * (2048 + 64) * KV * 2;
        for (int sessions : {1, 4})
            for (const Dflash2HeadBuffers* h : {&q8h, &q6h}) {
                const uint64_t plan = Dflash2Drafter::plan_bytes(c, g, sessions, section, wf, s, *h);
                const uint64_t want = weights + (uint64_t) sessions * ring + scratch + h->total() + Dflash2Drafter::kPlanMargin;
                char what[128];
                std::snprintf(what, sizeof what, "the plan for %d session(s), %s head", sessions,
                              h->screened ? "a screened" : "an unscreened");
                check(plan == want, what);
            }
        const uint64_t none = Dflash2Drafter::plan_bytes(c, g, 1, section, wf, s, Dflash2HeadBuffers{});
        check(none == weights + ring + scratch + Dflash2Drafter::kPlanMargin, "the plan before bind: no head buffers");
        std::printf("   plan %.1f MiB: weights %.1f, rings %.1f, lanes 2 x %.1f, block %.1f, fp32 %.2f, staging %.1f, "
                    "head %.1f (screened) or %.1f, margin %.0f\n",
                    (double) (weights + ring + scratch + q8h.total() + Dflash2Drafter::kPlanMargin) / MiB,
                    (double) weights / MiB, (double) ring / MiB, (double) lane / MiB, (double) block / MiB,
                    (double) f32 / MiB, (double) staging / MiB, (double) q8h.total() / MiB, (double) q6h.total() / MiB,
                    (double) Dflash2Drafter::kPlanMargin / MiB);
    }
    std::printf("dflash2_plan_test: %s\n", failures ? "FAIL" : "OK");
    return failures ? 1 : 0;
}
