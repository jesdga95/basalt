#pragma once
#include <cstdint>

#include "basalt/kernels/route_lossy.hpp"

namespace basalt::kernels {

struct DmPlan;

// Pinned CUDA topk-moe contract for ONE token, n_expert experts, top k, softmax,
// no selection bias, lower normalization clamp 2^-14, and scale 1.
// Reads n_expert finite F32 logits; writes k I32 IDs and k F32 weights. Equal
// computed probabilities select the lower expert index. All spans must be
// four-byte aligned and outputs disjoint from each other and the input.
// Requires a nonnull ordered CUDA stream. No allocation or synchronization.
// Built for 512 or 256 experts and 10 or 8 picks (native_router_supported); anything else throws.
bool native_router_supported(int64_t n_expert, int64_t k);
void native_router(const float* logits, int32_t* ids, float* weights, int n_expert, int k, void* stream);
/// n_tok rows at once (logits [n,n_expert], ids/weights [n,k]); each row exactly as the single call.  `norm` false: the k
/// weights are the softmax probabilities as they are, not renormalised to sum to one.
void native_router_multi(const float* logits, int32_t* ids, float* weights, int n_tok, int n_expert, int k, void* stream,
                         bool norm = true);
/// Where native_router_plan writes the plan of a window whose routed experts are all resident (resident_plan's
/// arguments, verify_kernels.hpp, without `skip`: an expert not in VRAM empties the plan and sets *plan_err).
struct ResidentPlanArgs {
    const int32_t* res = nullptr;   ///< the layer's residency table [n_expert]: slot or -1
    int n_expert = 0;
    const uint8_t* cache_base = nullptr;
    const unsigned long long* slot_off = nullptr;
    long long blob = 0;
    int32_t* plan = nullptr;
    long long capx = 0;
    uint32_t* plan_err = nullptr;
    uint32_t* tally = nullptr;   ///< the layer's routed-expert counts [n_expert] (device, added to; null: none kept)
    uint16_t* xh = nullptr;   ///< optional 2048-wide input in expert f16 pair order, written by the paired router
    DmPlan* dm_plan = nullptr;   ///< device-planned MoE plan (replaces `plan` when non-null)
    const int32_t* res1 = nullptr;   ///< optional peer GPU 1 residency table [n_expert]: slot or -1 (used with dm_plan)
    bool sh_sigmoid = false;   ///< apply sigmoid to sh_g before storing (matches dec_moe_combine)
};
/// native_router_multi followed by resident_plan over its n_tok * k entries, in one launch with the same outputs
/// (n_tok * k at most kRoutePlanMax).
inline constexpr int kRoutePlanMax = 1024;
void native_router_plan(const float* logits, int32_t* ids, float* weights, int n_tok, int n_expert, int k, bool norm,
                        const ResidentPlanArgs& plan, void* stream);
/// Fused BF16xFP32 router+shared-gate GEMV, top-8 routing, and resident plan for n_in == 2048, n_expert == 256,
/// k == 8, and n_tok in [1, 8]. Bit-identical to bf16_gemv_fp32_mmvf_pair + native_router_multi + resident_plan.
/// `done_ctr` is a device-zeroed 4-byte counter self-reset by the last arriving block.
inline bool native_router_pair_plan_supported(int n_in, int n_expert, int k, int n_tok) {
    return n_in == 2048 && n_expert == 256 && k == 8 && n_tok >= 1 && n_tok <= 8;
}
void native_router_pair_plan_2048(const float* x, int64_t ldx, const uint16_t* w_router, float* logits,
                                  const uint16_t* w_sh, float* sh_g, int32_t* ids, float* weights,
                                  int n_tok, bool norm, const ResidentPlanArgs& plan,
                                  uint32_t* done_ctr, void* stream);
/// Residency-biased routing (opt-in, changes the output): n_tok rows as native_router_multi, except that an
/// expert a GPU holds (any table of `held` has a slot for it) is picked as if its probability were exp(lambda) times
/// larger. Only the selection is biased: the weights are the router's own probabilities of the picked experts,
/// renormalised over the ten. lambda 0 gives native_router_multi's output bit for bit (512 experts, 10 picks only).
/// counts (device, optional): [3] entries, [4] entries picked only because of the bias, [5] entries no GPU holds (added to).
void route_prior_top10(const float* logits, const ResidentTabs& held, float lambda, int32_t* ids, float* weights, int n_tok,
                       unsigned long long* counts, void* stream);
}
