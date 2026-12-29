// Included inside gdn_window.cuh's private namespace.
#pragma once

// a 4-byte cp.async into shared memory (the segment kernels gather their rows with these, all in flight together)
__device__ __forceinline__ void cp_async4(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"((uint32_t) __cvta_generic_to_shared(dst)), "l"(src) : "memory");
#elif defined(__CUDA_ARCH__)
    basalt::backend::cuda::turing::sync_copy_4(dst, src);
#else
    (void) dst;
    (void) src;
#endif
}
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("cp.async.wait_all;" ::: "memory");
#endif
}

// dec_gdn_rec_seg_split's first kernel: every segment's conv1d + SiLU, once per channel, with the q/k L2 norm and
// rec_block's writes before its recurrence (h, the raw channels with dst, the gates for the commit).  Block x < h_k: the
// q and k channels of key head x (thread tid = channel tid of the head, as rec_block's cq / ck); else value head
// x - h_k's v channels (thread tid = column tid, as rec_block's cv).  The raw rows sit in shared memory, so a tree's
// parent rows are read by index.
template<int MAXT>
struct SegConvSmem {
    float x[2][MAXT][S];
    float part[2][MAXT][RG];
};
template<int MAXT>
__global__ void __launch_bounds__(S) seg_conv_kernel(const DecRecArgs a0, const SegRow* rows, size_t state_off,
                                                     const SegDst* dst, size_t off_c, size_t off_hv, const float* gates,
                                                     int n_tok) {
    const SegRow r = rows[blockIdx.y];
    if (r.j != 0) return;
    __shared__ SegConvSmem<MAXT> sm;
    const DecRecArgs a = seg_args(a0, r, state_off, dst, off_c, off_hv);
    const int T = r.n, tid = threadIdx.x, rg = tid / 32, lane = tid % 32;
    const int qk = S * a.h_k, C = a.C;
    const float* hist = a.state + (size_t) S * a.h_v * S;
    const bool is_tree = a.tree_parent != nullptr;
    const auto conv = [&](const float (&h)[3], const float (&w)[4], const float* xs, int t) {   // conv_silu(_tree)'s sums
        float v0, v1, v2;
        if (is_tree) {
            const int p1 = a.tree_parent[t];
            const int p2 = p1 >= 0 ? a.tree_parent[p1] : -1;
            const int p3 = p2 >= 0 ? a.tree_parent[p2] : -1;
            v2 = p1 >= 0 ? xs[p1 * S] : h[2];
            v1 = p2 >= 0 ? xs[p2 * S] : (p1 >= 0 ? h[2] : h[1]);
            v0 = p3 >= 0 ? xs[p3 * S] : (p2 >= 0 ? h[2] : (p1 >= 0 ? h[1] : h[0]));
        } else {
            v0 = t < 3 ? h[t] : xs[(t - 3) * S];
            v1 = t + 1 < 3 ? h[t + 1] : xs[(t - 2) * S];
            v2 = t + 2 < 3 ? h[t + 2] : xs[(t - 1) * S];
        }
        float sum = v0 * w[0] + v1 * w[1] + v2 * w[2] + xs[t * S] * w[3];
        return sum / (1.0f + __expf(-sum));
    };
    if ((int) blockIdx.x < a.h_k) {   // key head qh's q and k channels
        const int qh = blockIdx.x, cq = qh * S + tid, ck = qk + qh * S + tid;
        float wq[4], wk[4], hq[3], hk[3];
#pragma unroll
        for (int j = 0; j < 4; ++j) { wq[j] = a.conv_w[cq * 4 + j]; wk[j] = a.conv_w[ck * 4 + j]; }
#pragma unroll
        for (int j = 0; j < 3; ++j) { hq[j] = hist[cq * 3 + j]; hk[j] = hist[ck * 3 + j]; }
        pdl_wait();
        float yq[MAXT], yk[MAXT];
        for (int t = 0; t < T; ++t) {
            cp_async4(&sm.x[0][t][tid], a.qkv + (size_t) t * C + cq);
            cp_async4(&sm.x[1][t][tid], a.qkv + (size_t) t * C + ck);
        }
        cp_async_wait();
        if (a.qkv_out != nullptr)
            for (int t = 0; t < T; ++t) { a.qkv_out[(size_t) t * C + cq] = sm.x[0][t][tid]; a.qkv_out[(size_t) t * C + ck] = sm.x[1][t][tid]; }
#pragma unroll
        for (int t = 0; t < MAXT; ++t) {
            if (t >= T) break;
            yq[t] = conv(hq, wq, &sm.x[0][0][tid], t);
            yk[t] = conv(hk, wk, &sm.x[1][0][tid], t);
            float sq = yq[t] * yq[t], sk = yk[t] * yk[t];
            for (int o = 16; o > 0; o >>= 1) {
                sq += __shfl_xor_sync(0xffffffffu, sq, o);
                sk += __shfl_xor_sync(0xffffffffu, sk, o);
            }
            if (lane == 0) { sm.part[0][t][rg] = sq; sm.part[1][t][rg] = sk; }
        }
        __syncthreads();
#pragma unroll
        for (int t = 0; t < MAXT; ++t) {
            if (t >= T) break;
            const float ssq = sm.part[0][t][0] + sm.part[0][t][1] + sm.part[0][t][2] + sm.part[0][t][3];
            const float ssk = sm.part[1][t][0] + sm.part[1][t][1] + sm.part[1][t][2] + sm.part[1][t][3];
            a.h[(size_t) t * C + cq] = yq[t] * rsqrtf(ssq + a.eps);
            a.h[(size_t) t * C + ck] = yk[t] * rsqrtf(ssk + a.eps);
        }
    } else {   // value head gh's v channels, and its gates for the commit
        const int gh = blockIdx.x - a.h_k, cv = 2 * qk + gh * S + tid;
        float wv[4], hv[3];
#pragma unroll
        for (int j = 0; j < 4; ++j) wv[j] = a.conv_w[cv * 4 + j];
#pragma unroll
        for (int j = 0; j < 3; ++j) hv[j] = hist[cv * 3 + j];
        pdl_wait();
        for (int t = 0; t < T; ++t) cp_async4(&sm.x[0][t][tid], a.qkv + (size_t) t * C + cv);
        cp_async_wait();
        if (a.qkv_out != nullptr)
            for (int t = 0; t < T; ++t) a.qkv_out[(size_t) t * C + cv] = sm.x[0][t][tid];
#pragma unroll
        for (int t = 0; t < MAXT; ++t) {
            if (t >= T) break;
            a.h[(size_t) t * C + cv] = conv(hv, wv, &sm.x[0][0][tid], t);
        }
        if (tid < T) {
            const float* ga = gates + (size_t) r.row0 * a.h_v;   // dec_gdn_gates' rows: alpha [n_tok][h_v], then beta
            a.gate[(size_t) tid * a.h_v + gh] = ga[(size_t) tid * a.h_v + gh];
            a.beta[(size_t) tid * a.h_v + gh] = ga[((size_t) n_tok + tid) * a.h_v + gh];
        }
    }
}

// dec_gdn_rec_seg_split's recurrence: rec_block's sums (SPLIT) for block (value head x / 4, column group x % 4) of
// segment row y, on the normalized q/k and conv'd v seg_conv_kernel left in h and the gates of dec_gdn_gates.  The
// state is loaded before the wait; one barrier a chain row (the reductions alternate between two buffers).
template<int MAXT>
struct SegRecSmem {
    float qn[MAXT][S], kn[MAXT][S];
    float v[MAXT][32];
    float red_kv[2][RG][32], red_o[2][RG][32];
    float g[MAXT], b[MAXT], gt[MAXT];
};

// FOLD: before the window's rows, the segment's pending rows (GdnFoldSeg) replayed on the state (fold_rows) and the
// state written back.
template<int MAXT, bool FOLD = false>
__global__ void __launch_bounds__(S, 4) rec_split_seg_kernel(const DecRecArgs a0, const SegRow* rows, size_t state_off,
                                                             const SegDst* dst, size_t off_c, size_t off_hv,
                                                             const float* gates, int n_tok, const GdnFoldSeg* fold,
                                                             size_t fold_off) {
    const SegRow r = rows[blockIdx.y];
    if (r.j != 0) return;
    __shared__ SegRecSmem<MAXT> sm;
    const DecRecArgs a = seg_args(a0, r, state_off, dst, off_c, off_hv);
    const int T = r.n, head = blockIdx.x / 4, rank = blockIdx.x % 4;
    const int rg = threadIdx.x / 32, lane = threadIdx.x % 32, tid = threadIdx.x;
    const int col = rank * 32 + lane, gh = head, qh = head % a.h_k;
    const int qk = S * a.h_k, value_dim = S * a.h_v, C = a.C;
    float s[RPG];
    const float* base = a.state + ((size_t) (rg * RPG) * a.h_v + gh) * S + col;
    const size_t row_stride = (size_t) a.h_v * S;
#pragma unroll
    for (int i = 0; i < RPG; ++i) s[i] = base[i * row_stride];
    if constexpr (FOLD) {
        const GdnFoldSeg f = fold[blockIdx.y];
        if (f.k > 0) {
            __shared__ FoldSmem fs;
            fold_rows(s, f.p + fold_off, min(f.k, kFoldMaxK), a.h_k, a.h_v, qh, gh, col, tid, rg, lane, fs);
            float* sb = const_cast<float*>(base);
#pragma unroll
            for (int i = 0; i < RPG; ++i) sb[i * row_stride] = s[i];
        }
    }
    if (a.early_trigger) pdl_launch_dependents();   // the norm may launch
    pdl_wait();
    const float* ga = gates + (size_t) r.row0 * a.h_v;
    if (tid < T) { cp_async4(&sm.g[tid], ga + (size_t) tid * a.h_v + gh); cp_async4(&sm.b[tid], ga + ((size_t) n_tok + tid) * a.h_v + gh); }
    const int cq = qh * S + tid, ck = qk + qh * S + tid, cv = 2 * qk + gh * S + rank * 32;
    for (int t = 0; t < T; ++t) {
        cp_async4(&sm.qn[t][tid], a.h + (size_t) t * C + cq);
        cp_async4(&sm.kn[t][tid], a.h + (size_t) t * C + ck);
        if (rg == t % RG) cp_async4(&sm.v[t][lane], a.h + (size_t) t * C + cv + lane);
    }
    cp_async_wait();
    __syncthreads();
    float* out = a.o + head * S + col;
    if (a.tree_parent != nullptr) {   // rec_block's factorized tree recurrence
        const auto dot128 = [&](const float* x, const float* y) {
            float acc = 0.0f;
#pragma unroll
            for (int k = 0; k < 4; ++k) acc = fmaf(x[lane + 32 * k], y[lane + 32 * k], acc);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
            return acc;
        };
        for (int t = 0; t < T; ++t) {
            float kv = 0.0f, o = 0.0f;
#pragma unroll
            for (int i = 0; i < RPG; ++i) {
                kv = fmaf(s[i], sm.kn[t][rg * RPG + i], kv);
                o = fmaf(s[i], sm.qn[t][rg * RPG + i], o);
            }
            sm.red_kv[0][rg][lane] = kv;
            sm.red_o[0][rg][lane] = o;
            __syncthreads();
            if (rg == 0) {
                const int p = a.tree_parent[t];
                const float gp = p >= 0 ? sm.gt[p] : 0.0f;
                const float gtt = gp + sm.g[t];
                if (lane == 0) sm.gt[t] = gtt;
                const float exp_g = __expf(sm.g[t]);
                const float exp_gp = p >= 0 ? __expf(gp) : 1.0f;
                const float kv_base = sm.red_kv[0][0][lane] + sm.red_kv[0][1][lane] + sm.red_kv[0][2][lane] + sm.red_kv[0][3][lane];
                const float o_base = sm.red_o[0][0][lane] + sm.red_o[0][1][lane] + sm.red_o[0][2][lane] + sm.red_o[0][3][lane];
                float kv_col = exp_gp * kv_base;
                float o_col = exp_gp * o_base;
                for (int u = p; u >= 0; u = a.tree_parent[u]) {
                    const float dec = __expf(gp - sm.gt[u]);
                    const float kk = dot128(sm.kn[u], sm.kn[t]);
                    const float kq = dot128(sm.kn[u], sm.qn[t]);
                    const float du = dec * sm.v[u][lane];
                    kv_col = fmaf(kk, du, kv_col);
                    o_col = fmaf(kq, du, o_col);
                }
                const float dt_val = (sm.v[t][lane] - exp_g * kv_col) * sm.b[t];
                sm.v[t][lane] = dt_val;
                o_col = fmaf(dot128(sm.kn[t], sm.qn[t]), dt_val, exp_g * o_col);
                out[(size_t) t * value_dim] = o_col * rsqrtf((float) S);
            }
            __syncthreads();
        }
        return;
    }
    // the chain: row t's kv partials in red_kv[t & 1], its output partials in red_o[t & 1]; the barrier of row t + 1
    // (or the closing one) publishes row t's output partials, which warp 0 sums before it reaches the next barrier
    for (int t = 0; t < T; ++t) {
        const int u = t & 1;
        const float g = __expf(sm.g[t]);
        float kv = 0.0f;
#pragma unroll
        for (int i = 0; i < RPG; ++i) kv = fmaf(s[i], sm.kn[t][rg * RPG + i], kv);
        sm.red_kv[u][rg][lane] = kv;
        __syncthreads();
        if (rg == 0 && t > 0) {
            out[(size_t) (t - 1) * value_dim] = (sm.red_o[u ^ 1][0][lane] + sm.red_o[u ^ 1][1][lane] + sm.red_o[u ^ 1][2][lane] +
                                                  sm.red_o[u ^ 1][3][lane]) * rsqrtf((float) S);
        }
        const float kv_col = sm.red_kv[u][0][lane] + sm.red_kv[u][1][lane] + sm.red_kv[u][2][lane] + sm.red_kv[u][3][lane];
        const float delta = (sm.v[t][lane] - g * kv_col) * sm.b[t];
        float o = 0.0f;
#pragma unroll
        for (int i = 0; i < RPG; ++i) {
            s[i] = fmaf(g, s[i], sm.kn[t][rg * RPG + i] * delta);
            o = fmaf(s[i], sm.qn[t][rg * RPG + i], o);
        }
        sm.red_o[u][rg][lane] = o;
    }
    __syncthreads();
    if (rg == 0) {
        const int u = (T - 1) & 1;
        out[(size_t) (T - 1) * value_dim] = (sm.red_o[u][0][lane] + sm.red_o[u][1][lane] + sm.red_o[u][2][lane] + sm.red_o[u][3][lane]) *
                                            rsqrtf((float) S);
    }
    if (a.single_in_place && T == 1) {   // this block's slice of the state after the row, where it was read
        float* sb = const_cast<float*>(base);
#pragma unroll
        for (int i = 0; i < RPG; ++i) sb[i * row_stride] = s[i];
    }
}
