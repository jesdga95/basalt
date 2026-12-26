// Gate and output-normalization kernels included inside gdn_window.cu's device namespace.
#pragma once

#if !DM_REC_NO_CLUSTERS

// alpha and beta of every (row, value head) of a window, ab_pair's sums: a block a head, a warp a row
template<int NJ, bool Add>
__global__ void __launch_bounds__(128) gates_kernel(const DecRecArgs a, int n_tok, float* gates) {
    __shared__ uint4 wab[2][32 * NJ];
    const int gh = blockIdx.x, lane = threadIdx.x % 32, t = blockIdx.y * 4 + threadIdx.x / 32;
    for (int i = threadIdx.x; i < 2 * 32 * NJ; i += 128) {
        const int r = i / (32 * NJ), k = i % (32 * NJ);
        wab[r][k] = reinterpret_cast<const uint4*>((r ? a.w_beta : a.w_alpha) + (size_t) gh * a.n_embd)[k];
    }
    const float dt = a.dt[gh], sa = a.ssm_a[gh];
    pdl_wait();
    __syncthreads();
    if (t >= n_tok) return;
    float al, be;
    ab_pair<NJ, false, Add>(a, wab, t, lane, dt, sa, al, be, gh);
    if (lane == 0) { gates[(size_t) t * a.h_v + gh] = al; gates[((size_t) n_tok + t) * a.h_v + gh] = be; }
}
#endif  // !DM_REC_NO_CLUSTERS

// one warp per (token, value head): the head's four 32-value sums of squares in rank order, then norm_q8 per rank
__global__ void __launch_bounds__(128) rec_norm_kernel(const DecRecArgs a, int T) {
    if (a.early_trigger) pdl_launch_dependents();   // the out projection may stage its weights
    pdl_wait();
    const int w = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    const int nvl = a.nk > 0 ? a.nk * (a.h_v / a.h_k) : a.h_v;
    if (w >= T * nvl) return;
    const int t = w / nvl, head = w % nvl;
    const size_t base = (size_t) t * S * nvl + head * S + lane;
    float oc[4], q[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) oc[r] = a.o[base + 32 * r];
#pragma unroll
    for (int r = 0; r < 4; ++r) q[r] = sq32(oc[r]);
    const float ss = q[0] + q[1] + q[2] + q[3];
#pragma unroll
    for (int r = 0; r < 4; ++r)
        norm_q8(a, t, head, nvl, r, lane, oc[r], ss, a.gamma[32 * r + lane], a.z[base + 32 * r]);
}
