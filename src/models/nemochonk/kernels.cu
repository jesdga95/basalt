#include "nano.hpp"
#include "placement.hpp"
#include "experts.hpp"
#include <cuda_bf16.h>
#include <math_constants.h>

namespace basalt::models::nemochonk {
namespace {

__device__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
__device__ float warp_sum(float x) {
    #pragma unroll
    for (int d = 16; d; d >>= 1) x += __shfl_xor_sync(0xffffffff, x, d);
    return x;
}

__global__ void embedding_kernel(Matrix embedding, Work* w, const float* image) {
    const int r = blockIdx.y;
    if (!blockIdx.x && !threadIdx.x) w->pos[r] = w->input.pos + r;
    const int token = w->input.tokens[r];
    float* streams = w->streams[r];
    const int i = blockIdx.x * 256 + threadIdx.x;
    const auto* row = reinterpret_cast<const __nv_bfloat16*>(embedding) + size_t(token)*width;
    const float x = image ? image[r*width+i] : __bfloat162float(row[i]);
    streams[i] = streams[width+i] = streams[2*width+i] = x;
}

__device__ void wide_input(int t, const float* streams, Read read, float* out) {
    __shared__ float sums[8];
    float val[width/256];
    const float a = sigmoid(read.logit[0]), b = sigmoid(read.logit[1]), c = sigmoid(read.logit[2]);
    float ss = 0;
    #pragma unroll
    for (int i = 0; i < width/256; ++i) {
        const int j = t + i*256;
        val[i] = a*streams[j] + b*streams[width+j] + c*streams[2*width+j];
        ss += val[i]*val[i];
    }
    ss = warp_sum(ss);
    if ((t & 31) == 0) sums[t >> 5] = ss;
    __syncthreads();
    const float inv = rsqrtf(warp_sum((t & 31) < 8 ? sums[t & 31] : 0.f) / width + 1.e-5f);
    #pragma unroll
    for (int i = 0; i < width/256; ++i) {
        const int j = t + i*256;
        out[j] = val[i]*inv*read.norm[j];
    }
}
__global__ void read_kernel(const float* streams, Read read, float* out) {
    wide_input(threadIdx.x, streams + blockIdx.x*3*width, read, out + blockIdx.x*width);
}

__device__ void wide_update(int i, float* streams, Write write, const float* y, const float* extra) {
    const float x = y[i] + (extra ? extra[i] : 0.f);
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        const float retention = 1.f - .1f*sigmoid(-write.retention[r]);
        const float scale = 2.f*sigmoid(write.logit[r]);
        streams[r*width+i] = retention*streams[r*width+i] + scale*x;
    }
}
__global__ void write_kernel(float* streams, Write write, const float* y, const float* extra) {
    const int base = blockIdx.y*width;
    wide_update(blockIdx.x*256+threadIdx.x, streams+base*3, write, y+base, extra ? extra+base : nullptr);
}

// A warp handles one 128-channel Q/K head or one 64-channel V head.
// Store raw inputs in the delay line. Only Q and K are L2-normalized.
template<int N, int D>
__device__ void convolve(int head, int lane, float* input, float (*hist)[N], const float* taps) {
    float x[D/32], ss = 0;
    #pragma unroll
    for (int j = 0; j < D/32; ++j) {
        const int i = head*D + lane + j*32;
        const float4 t = reinterpret_cast<const float4*>(taps)[i];
        const float a = hist[0][i], b = hist[1][i], c = hist[2][i], d = input[i];
        hist[0][i] = b;
        hist[1][i] = c;
        hist[2][i] = d;
        const float f = t.x*a + t.y*b + t.z*c + t.w*d;
        x[j] = f*sigmoid(f);
        ss += x[j]*x[j];
    }
    const float norm = D == 128 ? rsqrtf(warp_sum(ss)+1.e-6f) : 1.f;
    #pragma unroll
    for (int j = 0; j < D/32; ++j)
        input[head*D+lane+j*32] = x[j]*norm;
}

template<int N, int D>
__device__ void save_history(int head, int lane, const float (&src)[3][N], float (&dst)[3][N]) {
    #pragma unroll
    for (int j = 0; j < D; j += 32) {
        const int i = head*D + lane + j;
        #pragma unroll
        for (int t = 0; t < 3; ++t) dst[t][i] = src[t][i];
    }
}

__global__ void conv_kernel(Delta d, DeltaWork* w, DeltaState* state, int n, Verification save) {
    const int head = blockIdx.x*4 + threadIdx.x/32, lane = threadIdx.x & 31;
    // The warp owns these history channels for the whole prompt block.
    for (int r = 0; r < n; ++r) {
        if (head < 24) {
            convolve<3072,128>(head, lane, w->q+r*3072, state->q, d.conv_q);
            if (!lane) {
                const int idx = r*24 + head;
                const float dt = w->decay[idx] + d.dt_bias[head];
                const float softplus = dt > 20.f ? dt : log1pf(expf(dt));
                w->decay[idx] = expf(-expf(d.a_log[head])*softplus);
            }
        } else if (head < 96) {
            convolve<9216,128>(head-24, lane, w->k+r*9216, state->k, d.conv_k);
            const int idx = r*72 + head-24;
            if (!lane) w->beta[idx] = sigmoid(w->beta[idx]);
        } else {
            convolve<4608,64>(head-96, lane, w->v+r*4608, state->v, d.conv_v);
        }
        if (save.snapshots && r+1 < n) {
            auto& dst = save.snapshots[r].layers[save.layer];
            if (head < 24) save_history<3072,128>(head,lane,state->q,dst.q);
            else if (head < 96) save_history<9216,128>(head-24,lane,state->k,dst.k);
            else save_history<4608,64>(head-96,lane,state->v,dst.v);
        }
    }
}

// One warp owns a value channel of S. Decay once per token, apply the
// three Householder updates in order, then query the updated state.
__device__ void update_channel(int h, int v, int lane, DeltaWork* w, DeltaState* state, int n, Verification save) {
    float s[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) s[i] = state->s[h][v][lane+32*i];
    for (int r = 0; r < n; ++r) {
        const int head = r*24 + h;
        #pragma unroll
        for (int i = 0; i < 4; ++i) s[i] *= w->decay[head];
        #pragma unroll
        for (int step = 0; step < 3; ++step) {
            const int j = head*3 + step;
            float k[4], pred = 0;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                k[i] = w->k[j*128+lane+32*i];
                pred += s[i]*k[i];
            }
            const float delta = (w->v[j*64+v]-warp_sum(pred))*w->beta[j];
            #pragma unroll
            for (int i = 0; i < 4; ++i) s[i] += delta*k[i];
        }
        float y = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) y += s[i]*w->q[head*128+lane+32*i];
        y = warp_sum(y)*rsqrtf(128.f);
        if (!lane) {
            const float gate = w->gate[head*64+v];
            w->y[head*64+v] = y*gate*sigmoid(gate);
        }
        if (save.snapshots && r+1 < n) {
            auto& dst = save.snapshots[r].layers[save.layer];
            #pragma unroll
            for (int i = 0; i < 4; ++i) dst.s[h][v][lane+32*i] = s[i];
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) state->s[h][v][lane+32*i] = s[i];
}
__global__ void update_kernel(DeltaWork* w, DeltaState* state, int n, Verification save) {
    update_channel(blockIdx.y, blockIdx.x*4+threadIdx.x/32, threadIdx.x&31, w, state, n, save);
}
__global__ void gated_norm_kernel(DeltaWork* w, const float* norm) {
    const int j = blockIdx.x*64 + threadIdx.x;
    const int i = blockIdx.y*1536 + j;
    const float a = w->y[i], b = w->y[i+32];
    const float inv = rsqrtf(warp_sum(a*a + b*b)/64.f + 1.e-5f);
    w->y[i] = a*inv*norm[j];
    w->y[i+32] = b*inv*norm[j+32];
}

// Bias applies only to selection. Normalize the original scores.
__device__ void select_ten(int lane, const float* logits, const float* bias, int* ids, float* weights) {
    float score[16], key[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int e = i*32 + lane;
        score[i] = sigmoid(logits[e]);
        key[i] = score[i] + bias[e];
    }
    float sum = 0;
    for (int r = 0; r < 10; ++r) {
        int id = lane;
        float best = key[0];
        #pragma unroll
        for (int i = 1; i < 16; ++i)
            if (key[i] > best) { id = i*32+lane; best = key[i]; }
        #pragma unroll
        for (int d = 16; d; d >>= 1) {
            const float val = __shfl_xor_sync(0xffffffff, best, d);
            const int other = __shfl_xor_sync(0xffffffff, id, d);
            if (val > best || (val == best && other < id)) { best = val; id = other; }
        }
        const float s = __shfl_sync(0xffffffff, score[id/32], id&31);
        if (!lane) { ids[r] = id; weights[r] = s; }
        sum += s;
        if ((id&31) == lane) key[id/32] = -CUDART_INF_F;
    }
    __syncwarp();
    if (lane < 10) weights[lane] *= 3.16f/fmaxf(sum, 1.e-30f);
}
__global__ void route_kernel(const float* logits, const float* bias, int* ids, float* weights, uint32_t* counts,
                             const int* decode) {
    const int r = blockIdx.x;
    select_ten(threadIdx.x, logits+r*512, bias, ids+r*10, weights+r*10);
    if (counts && threadIdx.x < 10) {
        const int e = ids[r*10+threadIdx.x];
        atomicAdd(counts+e,1u);
        if (*decode) atomicAdd(counts+Placement::total+e,1u);
    }
}
__global__ void relu_kernel(float* values) {
    const int i = blockIdx.x*256 + threadIdx.x;
    const float x = 16.f*tanhf(fmaxf(values[i], 0.f)/16.f);
    values[i] = x*x;
}
// Disjoint pairs, with one writer per word. The mapped RAM address and
// device address trade contents before the new expert table is published.
__global__ void exchange_kernel(const Exchange* pairs) {
    const Exchange pair = pairs[blockIdx.y];
    auto* a = reinterpret_cast<uint4*>(pair.vram);
    auto* b = reinterpret_cast<uint4*>(pair.ram);
    for (unsigned i = blockIdx.x*256 + threadIdx.x; i < kExpertBytes/sizeof(uint4); i += gridDim.x*256) {
        uint4 tmp = b[i];
        b[i] = a[i];
        a[i] = tmp;
    }
}
}  // namespace

void exchange_experts(const Exchange* pairs, int n, cudaStream_t stream) {
    exchange_kernel<<<dim3(128,n),256,0,stream>>>(pairs);
}
void embed(Matrix embedding, Work* w, int n, cudaStream_t stream, const float* image) {
    embedding_kernel<<<dim3(width/256,n),256,0,stream>>>(embedding,w,image);
}
void read_wide(const float* streams, Read read, float* x, int n, cudaStream_t stream) {
    read_kernel<<<n,256,0,stream>>>(streams, read, x);
}
void write_wide(float* streams, Write write, const float* y, const float* extra, int n, cudaStream_t stream) {
    write_kernel<<<dim3(width/256,n),256,0,stream>>>(streams, write, y, extra);
}
void delta_product(Delta d, DeltaWork* w, DeltaState* state, int n, cudaStream_t stream, Verification save) {
    conv_kernel<<<42,128,0,stream>>>(d,w,state,n,save);
    update_kernel<<<dim3(16,24),128,0,stream>>>(w,state,n,save);
    gated_norm_kernel<<<dim3(24,n),32,0,stream>>>(w,d.o_norm);
}
void route(const float* logits, Vector bias, int* ids, float* weights, uint32_t* counts,
           const int* decode, int n, cudaStream_t stream) {
    route_kernel<<<n,32,0,stream>>>(logits,bias,ids,weights,counts,decode);
}
void clamped_relu2(float* x, int n, cudaStream_t stream) {
    relu_kernel<<<n/256,256,0,stream>>>(x);
}
}  // namespace basalt::models::nemochonk
