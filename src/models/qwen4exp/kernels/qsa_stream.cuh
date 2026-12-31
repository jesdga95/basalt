#pragma once
// Streaming BF16 index scores, adapted from the NInfer scorer (Apache-2.0, see THIRD_PARTY_LICENSES).
// A sample sets a gate, never a final selection. Underfilled, overflowing, or crowded rows replay all blocks.
// Supports arbitrary context lengths (no fixed block bitmap cap) via adaptive 1-in-S strided sampling,
// SMEM bitonic sorting of the <=512 selected complete block IDs, and general-depth exact fallback recovery.
namespace basalt::kernels::qsa_stream {
constexpr int W = 2051, MaxQ = 256;
constexpr int Bins = 2048, Base = 122 * 128, Limit = 128;
constexpr int Local = 96;
constexpr int SortN = 512;   // power of 2 == idx_top_k / 4 = 512 complete blocks

struct Work {
    int hist[Bins];
    int sums[32];
    unsigned sel_id[SortN];
    unsigned boundary[Limit];
    unsigned value[Limit];
    int cut, count, needed, found, sel_n, rem;
};

__device__ __forceinline__ int inclusive(int x) {
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        const int v = __shfl_up_sync(~0u, x, d);
        if ((threadIdx.x & 31) >= d) x += v;
    }
    return x;
}

template <int T>
__device__ __forceinline__ int before(int x, Work& w) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32, y = inclusive(x);
    if (lane == 31) w.sums[warp] = y;
    __syncthreads();
    if (!warp) {
        const int v = lane < T / 32 ? w.sums[lane] : 0;
        const int pre = inclusive(v) - v;
        w.sums[lane] = pre;
    }
    __syncthreads();
    return w.sums[warp] + y - x;
}

__device__ __forceinline__ unsigned bits(float x) { return __float_as_uint(x + 0.f); }

struct State {
    unsigned gate;
    int count, spill, reason;
};
enum Reason { Accepted, TooFew, StripeFull, RowFull, Crowded, Identity };
static_assert(sizeof(State) == 16);

__device__ __forceinline__ int bucket(unsigned x) {
    const int b = int(x >> 16) - Base;
    return b < 0 ? 0 : b >= Bins ? Bins - 1 : b;
}
__device__ __forceinline__ unsigned bottom(int b) { return b ? unsigned(Base + b) << 16 : 0u; }

__device__ __forceinline__ uint32_t bf2(float lo, float hi) {
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                            const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void mma_bf16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

enum Pass { Pilot, Stream, Replay };
struct Data {
    const float *key, *q;
    const int* step;
    float *scores, *pilot;
    uint2* pairs;
    State* state;
    int rows, pitch;
    int64_t key_stride;
    int pilot_cap, pair_cap;
    int stride_shift;   // S = 1 << stride_shift (16, 32, 64, ...)
    int sm1;            // S - 1
    uint32_t sm1_mul;   // floor(2^32 / (S - 1)) for exact divmod without idiv
    int target;         // pilot rank threshold in gate_rows
};

__device__ __forceinline__ int sampled(int n, const Data& d) { return (n + d.sm1) >> d.stride_shift; }
__device__ __forceinline__ int panel(int i, const Data& d) { return i << d.stride_shift; }
__device__ __forceinline__ int other(int i, const Data& d) {
    const uint32_t u = static_cast<uint32_t>(i);
    const uint32_t sm1 = static_cast<uint32_t>(d.sm1);
    uint32_t q = __umulhi(u, d.sm1_mul);
    uint32_t r = u - q * sm1;
    if (r >= sm1) {
        ++q;
        r -= sm1;
    }
    return static_cast<int>((q << d.stride_shift) + 1u + r);
}

template <Pass P>
__device__ __forceinline__ int extent(int n, const Data& d) {
    if constexpr (P == Pilot) return sampled(n, d);
    if constexpr (P == Stream) return n - sampled(n, d);
    return n;
}

template <Pass P>
__device__ __forceinline__ int physical(int b, const Data& d) {
    if constexpr (P == Pilot) return panel(b, d);
    if constexpr (P == Stream) return other(b, d);
    return b;
}

// In-place ascending bitonic sort of w.sel_id[0..k-1] using 512 threads over SortN=512 slots.
__device__ __forceinline__ void sort_sel_ids_512(Work& w, int k) {
    const int t = threadIdx.x;
    if (t >= k) w.sel_id[t] = 0xffffffffu;
    __syncthreads();
    for (int size = 2; size <= SortN; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            if (t < SortN / 2) {
                const int idx = ((t & ~(stride - 1)) << 1) | (t & (stride - 1));
                const int partner = idx + stride;
                const bool asc = (idx & size) == 0;
                const unsigned a = w.sel_id[idx];
                const unsigned b = w.sel_id[partner];
                if ((a > b) == asc) {
                    w.sel_id[idx] = b;
                    w.sel_id[partner] = a;
                }
            }
            __syncthreads();
        }
    }
}

__device__ __forceinline__ void emit_sorted_512(const Work& w, int k, int width, int nv, int tail, int* dst) {
    const int t = threadIdx.x;
    if (t < k) {
        const int b = static_cast<int>(w.sel_id[t]);
        for (int j = 0; j < 4; ++j) dst[4 * t + j] = 4 * b + j;
    }
    if (t < tail) dst[width - tail + t] = nv - tail + t;
}

template <Pass P>
__global__ __launch_bounds__(256, 2) void score(Data d) {
    __shared__ __align__(16) uint16_t sm[2][32 * 136];
    __shared__ uint2 staging[P == Stream ? 32 * Local : 1];
    __shared__ int used[32];
    const int t = threadIdx.x, warp = t / 32, lane = t % 32, g = lane / 4, l = lane % 4;
    // Grid launches dim3(tiles, stripes) so all query tiles sharing a key stripe execute together and reuse L2.
    const int base = 32 * blockIdx.x, end = min(base + 32, d.rows);
    const int hi = extent<P>(d.step[4 * (end - 1) + 2], d);
    const int first = blockIdx.y * 32, stride = gridDim.y * 32;
    if (first >= hi) return;
    if constexpr (P == Replay) {
        const bool bad = t < 32 && base + t < end && d.state[base + t].reason > 0 && d.state[base + t].reason != Identity;
        if (!__syncthreads_or(bad)) return;
    }
    if constexpr (P == Stream) {
        if (t < 32) used[t] = 0;
    }
    unsigned a[8][4], gate[2];
    int qr[2], nb[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int r = base + warp * 4 + g / 4 + 2 * h;
        qr[h] = r;
        nb[h] = r < end ? extent<P>(d.step[4 * r + 2], d) : 0;
        if constexpr (P == Replay) {
            if (r < end && (d.state[r].reason == Accepted || d.state[r].reason == Identity)) nb[h] = 0;
        }
        if constexpr (P == Stream) gate[h] = r < end ? d.state[r].gate : ~0u;
        const auto* p = reinterpret_cast<const float2*>(d.q + (int64_t) 512 * min(r, end - 1) + 128 * (g % 4) + 2 * l);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float2 x = p[8 * k], y = p[8 * k + 4];
            a[k][h] = bf2(x.x, x.y);
            a[k][2 + h] = bf2(y.x, y.y);
        }
    }
    float4 pf[4];
    auto load = [&](int pos) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int b = pos + warp + 8 * i;
            pf[i] = b < hi ? __ldg(reinterpret_cast<const float4*>(d.key + d.key_stride * physical<P>(b, d)) + lane)
                           : make_float4(0, 0, 0, 0);
        }
    };
    auto stash = [&](int buf) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 x = pf[i];
            auto* p = reinterpret_cast<uint2*>(sm[buf] + (warp + 8 * i) * 136);
            p[lane] = make_uint2(bf2(x.x, x.y), bf2(x.z, x.w));
        }
    };
    const int ld_row_off = ((lane >> 4) & 1) * 8 + (lane & 7);
    const int ld_col_off = ((lane >> 3) & 1) * 8;
    load(first);
    stash(0);
    __syncthreads();
    int buf = 0;
    for (int pos = first; pos < hi; pos += stride, buf ^= 1) {
        if (pos + stride < hi) load(pos + stride);
        float c[4][4] = {};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                uint32_t b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3, sm[buf] + (p * 16 + ld_row_off) * 136 + k * 16 + ld_col_off);
                mma_bf16(c[p * 2], a[k], b0, b1);
                mma_bf16(c[p * 2 + 1], a[k], b2, b3);
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v[2];
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const float x = fmaxf(c[2 * p][j], 0.f), y = fmaxf(c[2 * p + 1][j], 0.f);
                v[p] = ((g & 1) ? y : x) + __shfl_xor_sync(~0u, (g & 1) ? x : y, 4);
            }
            const float sum = ((g & 2) ? v[1] : v[0]) + __shfl_xor_sync(~0u, (g & 2) ? v[0] : v[1], 8);
            const int h = j / 2, r = qr[h], b = pos + 8 * (g % 4) + 2 * l + (j & 1);
            if (b < nb[h]) {
                if constexpr (P == Replay) d.scores[(int64_t) r * d.pitch + b] = sum;
                if constexpr (P == Pilot) d.pilot[(int64_t) r * d.pilot_cap + b] = sum;
                if constexpr (P == Stream) {
                    const unsigned x = bits(sum);
                    if (x >= gate[h]) {
                        const int at = atomicAdd(&used[r - base], 1);
                        const uint2 pair = make_uint2(x, static_cast<unsigned>(physical<P>(b, d)));
                        if (at < Local) {
                            staging[(r - base) * Local + at] = pair;
                        } else {
                            // Same counter as the final contiguous reservations. The merge
                            // reads nothing until all CTAs complete; count > pair_cap forces replay.
                            const int extra = atomicAdd(&d.state[r].count, 1);
                            if (extra < d.pair_cap) d.pairs[(int64_t) r * d.pair_cap + extra] = pair;
                        }
                    }
                }
            }
        }
        if (pos + stride < hi) stash(1 - buf);
        __syncthreads();
    }
    if constexpr (P == Stream) {
        // One contiguous reservation per nonempty (query, stripe).
        for (int j = warp; j < end - base; j += 8) {
            const int r = base + j, m = used[j], num = min(m, Local);
            int offset = 0;
            if (!lane && num) {
                offset = atomicAdd(&d.state[r].count, num);
                if (m > Local) atomicAdd(&d.state[r].spill, m - Local);
            }
            offset = __shfl_sync(~0u, offset, 0);
            for (int i = lane; i < num && offset + i < d.pair_cap; i += 32)
                d.pairs[(int64_t) r * d.pair_cap + offset + i] = staging[j * Local + i];
        }
    }
}

template <int T>
__device__ __forceinline__ void threshold(Work& w, int k) {
    const int t = threadIdx.x;
    if (!t) {
        w.cut = 0;
        w.count = 0;
        w.needed = k;
        w.found = 0;
    }
    __syncthreads();
    constexpr int L = Bins / T;
    const int hi = Bins - 1 - t * L;
    int sum = 0;
#pragma unroll
    for (int j = 0; j < L; ++j) sum += w.hist[hi - j];
    int pre = before<T>(sum, w);
    if (pre < k && pre + sum >= k) {
        for (int j = 0; j < L; ++j) {
            const int m = w.hist[hi - j];
            if (pre + m >= k) {
                w.cut = hi - j;
                w.needed = k - pre;
                w.count = m;
                break;
            }
            pre += m;
        }
    }
    __syncthreads();
}

__global__ __launch_bounds__(256) void gate_rows(Data d) {
    constexpr int T = 256;
    __shared__ Work w;
    const int r = blockIdx.x, t = threadIdx.x;
    const int pn = sampled(d.step[4 * r + 2], d);
    const float* sm = d.pilot + (int64_t) r * d.pilot_cap;
    for (int i = t; i < Bins; i += T) w.hist[i] = 0;
    __syncthreads();
    for (int i = t; i < pn; i += T) {
        const int b = bucket(bits(sm[i]));
        if (b) atomicAdd(&w.hist[b], 1);
    }
    threshold<T>(w, min(d.target, pn));
    if (!w.cut) {
        // Degenerate row (all zero / sub-Base pilot): skip Stream writes and defer straight to Replay.
        if (!t) d.state[r] = State{~0u, d.pair_cap + 1, 0, Crowded};
        return;
    }
    const unsigned lo = bottom(w.cut);
    for (int i = t; i < pn; i += T) {
        const unsigned x = bits(sm[i]);
        if (x >= lo) {
            const int p = atomicAdd(&w.found, 1);
            if (p < d.pair_cap) d.pairs[(int64_t) r * d.pair_cap + p] = make_uint2(x, static_cast<unsigned>(panel(i, d)));
        }
    }
    __syncthreads();
    if (!t) d.state[r] = State{lo, w.found, 0, Accepted};
}

__global__ __launch_bounds__(512) void merge_rows(Data d, int* ids) {
    constexpr int T = 512;
    __shared__ Work w;
    const int r = blockIdx.x, t = threadIdx.x, nv = d.step[4 * r + 1], width = d.step[4 * r + 3], tail = nv % 4;
    const int k = (width - tail) / 4;
    int* dst = ids + (int64_t) r * W;
    if (d.state[r].reason != Accepted) {
        if (nv <= width) {
            if (!t) d.state[r].reason = Identity;
            for (int j = t; j < nv; j += T) dst[j] = j;
        }
        return;
    }
    const int count = d.state[r].count;
    const int reason = nv <= width ? Identity : count > d.pair_cap ? RowFull : count < k ? TooFew : Accepted;
    if (reason) {
        if (!t) d.state[r].reason = reason;
        if (reason == Identity) {
            for (int j = t; j < nv; j += T) dst[j] = j;
        }
        return;
    }
    const uint2* rp = d.pairs + (int64_t) r * d.pair_cap;
    for (int i = t; i < Bins; i += T) w.hist[i] = 0;
    __syncthreads();
    for (int i = t; i < count; i += T) {
        const int b = bucket(rp[i].x);
        if (b) atomicAdd(&w.hist[b], 1);
    }
    threshold<T>(w, k);
    if (!w.cut || w.count > Limit) {
        if (!t) d.state[r].reason = Crowded;
        return;
    }
    if (!t) {
        w.sel_n = 0;
        w.found = 0;
    }
    __syncthreads();
    for (int i = t; i < count; i += T) {
        const uint2 pr = rp[i];
        const int b = bucket(pr.x);
        if (b > w.cut) {
            const int p = atomicAdd(&w.sel_n, 1);
            w.sel_id[p] = pr.y;
        } else if (b == w.cut) {
            const int p = atomicAdd(&w.found, 1);
            w.value[p] = pr.x;
            w.boundary[p] = pr.y;
        }
    }
    __syncthreads();
    if (t < w.count) {
        const unsigned x = w.value[t], id = w.boundary[t];
        int rank = 0;
        for (int i = 0; i < w.count; ++i) rank += w.value[i] > x || (w.value[i] == x && w.boundary[i] < id);
        if (rank < w.needed) {
            const int p = atomicAdd(&w.sel_n, 1);
            w.sel_id[p] = id;
        }
    }
    __syncthreads();
    sort_sel_ids_512(w, k);
    emit_sorted_512(w, k, width, nv, tail, dst);
}

// Wide or bottom bin fallback: exact 4-pass radix order statistic, then lowest-ID tie fill up to k.
// No fixed block bitmap -> works for arbitrary context depth.
__device__ __noinline__ void full_wide_512(const float* sc, int n, int k, Work& w) {
    constexpr int T = 512;
    const int t = threadIdx.x;
    unsigned prefix = 0, mask = 0;
    int rem_k = k;
    for (int b = 24; b >= 0; b -= 8) {
        if (t < 256) w.hist[t] = 0;
        __syncthreads();
        for (int i = t; i < n; i += T) {
            const unsigned x = bits(sc[i]);
            if ((x & mask) == prefix) atomicAdd(&w.hist[(x >> b) & 255], 1);
        }
        __syncthreads();
        const int v = t < 256 ? w.hist[255 - t] : 0;
        const int pre = before<T>(v, w);
        if (pre < rem_k && pre + v >= rem_k) {
            w.cut = 255 - t;
            w.needed = rem_k - pre;
        }
        __syncthreads();
        prefix |= static_cast<unsigned>(w.cut) << b;
        mask |= 255u << b;
        rem_k = w.needed;
        __syncthreads();
    }
    if (!t) {
        w.sel_n = 0;
        w.rem = rem_k;
    }
    __syncthreads();
    for (int i = t; i < n; i += T) {
        if (bits(sc[i]) > prefix) {
            const int p = atomicAdd(&w.sel_n, 1);
            w.sel_id[p] = static_cast<unsigned>(i);
        }
    }
    __syncthreads();
    for (int base = 0; base < n && w.rem > 0; base += T) {
        const int base_sel = w.sel_n;
        const int rem_now = w.rem;
        const int i = base + t;
        const bool eq = i < n && bits(sc[i]) == prefix;
        const int rank = before<T>(eq ? 1 : 0, w);
        if (eq && rank < rem_now) w.sel_id[base_sel + rank] = static_cast<unsigned>(i);
        if (t == T - 1) {
            const int chunk_eq = rank + (eq ? 1 : 0);
            const int took = chunk_eq < rem_now ? chunk_eq : rem_now;
            w.sel_n = base_sel + took;
            w.rem = rem_now - took;
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(512) void recovery_wide(const float* __restrict__ scores, const int* __restrict__ step,
                                                     int pitch, int* __restrict__ ids, const State* state) {
    if (state[blockIdx.x].reason == Accepted || state[blockIdx.x].reason == Identity) return;
    constexpr int T = 512;
    __shared__ Work w;
    const int row = blockIdx.x, t = threadIdx.x, nv = step[row * 4 + 1], width = step[row * 4 + 3], n = nv / 4, tail = nv % 4;
    const float* sc = scores + (int64_t) row * pitch;
    int* dst = ids + (int64_t) row * W;
    if (nv <= width) {
        for (int j = t; j < nv; j += T) dst[j] = j;
        return;
    }
    const int k = (width - tail) / 4;
    for (int i = t; i < Bins; i += T) w.hist[i] = 0;
    __syncthreads();
    for (int i = t; i < n; i += T) {
        const int b = bucket(bits(sc[i]));
        if (b) atomicAdd(&w.hist[b], 1);
    }
    threshold<T>(w, k);
    const bool cold = !w.cut || w.count > Limit;
    if (cold) {
        full_wide_512(sc, n, k, w);
    } else {
        if (!t) {
            w.sel_n = 0;
            w.found = 0;
        }
        __syncthreads();
        const unsigned lo = bottom(w.cut);
        const unsigned hi = w.cut == Bins - 1 ? ~0u : lo + 65536u;
        for (int i = t; i < n; i += T) {
            const unsigned v = bits(sc[i]);
            if (v >= hi) {
                const int p = atomicAdd(&w.sel_n, 1);
                w.sel_id[p] = static_cast<unsigned>(i);
            } else if (v >= lo) {
                const int p = atomicAdd(&w.found, 1);
                w.boundary[p] = static_cast<unsigned>(i);
                w.value[p] = v;
            }
        }
        __syncthreads();
        if (t < w.count) {
            const unsigned i = w.boundary[t], v = w.value[t];
            int rank = 0;
            for (int j = 0; j < w.count; ++j) rank += w.value[j] > v || (w.value[j] == v && w.boundary[j] < i);
            if (rank < w.needed) {
                const int p = atomicAdd(&w.sel_n, 1);
                w.sel_id[p] = i;
            }
        }
    }
    __syncthreads();
    sort_sel_ids_512(w, k);
    emit_sorted_512(w, k, width, nv, tail, dst);
}

}  // namespace basalt::kernels::qsa_stream
