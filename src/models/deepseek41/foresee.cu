// src/models/deepseek41/foresee.cu - see foresee.hpp.
#include "models/deepseek41/foresee.hpp"

#include "basalt/log.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace basalt::models::deepseek41 {
namespace {

constexpr int kRows = 8;        // the most rows of a window
constexpr int kMaxRank = 4096;

// z[t][r] = x[t] . a[r], or where there is a shift max(0, x[t] . a[r] + shift[r]): a block a direction, 256 threads. The m numbers of u stand behind every row's n
__global__ void k_see_down(const float* __restrict__ x, const float* __restrict__ u, const uint16_t* __restrict__ a, const float* __restrict__ shift, int n, int m, int T, int rank, float* __restrict__ z) {
    const int r = blockIdx.x, tid = threadIdx.x;
    const __half* const w = (const __half*) a + (size_t) r * (n + m);
    float s[kRows] = {}, all = 0;
    for (int i = tid; i < n; i += 256) {
        const float f = __half2float(w[i]);
        for (int t = 0; t < T; ++t) s[t] += f * x[(size_t) t * n + i];
    }
    for (int i = tid; i < m; i += 256) all += __half2float(w[n + i]) * u[i];
    for (int t = 0; t < T; ++t) s[t] += all;
    __shared__ float sh[kRows][256];
    for (int t = 0; t < T; ++t) sh[t][tid] = s[t];
    for (int h = 128; h > 0; h >>= 1) {
        __syncthreads();
        if (tid < h)
            for (int t = 0; t < T; ++t) sh[t][tid] += sh[t][tid + h];
    }
    __syncthreads();
    if (tid < T) z[(size_t) tid * rank + r] = shift != nullptr ? fmaxf(sh[tid][0] + shift[r], 0.f) : sh[tid][0];
}

// an expert a thread: its best score among the rows; those from `least` on are named
__global__ void k_see_up(const float* __restrict__ z, const uint16_t* __restrict__ b, const float* __restrict__ bias, int n, int from, int T, int rank, float least, int* count, Foresee::Name* names) {
    const int e = blockIdx.x * 256 + threadIdx.x;
    if (e >= n) return;
    float s[kRows];
    for (int t = 0; t < T; ++t) s[t] = bias[e];
    const __half* const w = (const __half*) b;
    for (int r = 0; r < rank; ++r) {
        const float f = __half2float(w[(size_t) r * n + e]);
        for (int t = 0; t < T; ++t) s[t] += f * z[t * rank + r];
    }
    float m = s[0];
    for (int t = 1; t < T; ++t) m = fmaxf(m, s[t]);
    if (!(m >= least)) return;
    const int at = atomicAdd(count, 1);
    if (at < Foresee::kMost) names[at] = {from + e, m};
}

__global__ void k_see_end(int* count, int* n, volatile uint32_t* seq, uint32_t value) {
    *n = min(*count, Foresee::kMost);
    *count = 0;
    __threadfence_system();
    *seq = value;
    __threadfence_system();
}

uint16_t half_bits(float f) {
    const __half h = __float2half(f);
    uint16_t v;
    std::memcpy(&v, &h, 2);
    return v;
}

float least_score() {
    static const float v = [] { const char* p = std::getenv("LAB_FORESEE_FROM"); return p != nullptr ? (float) std::atof(p) : 0.15f; }();
    return v;
}

}  // namespace

const char* Foresee::paths() {
    static const char* const p = std::getenv("LAB_FORESEE");
    return p != nullptr && *p != 0 ? p : nullptr;
}

// The file: int32 {kind, layer, hidden, n_embd, first layer named, layers named}, then fp32 A [n_embd][hidden], with kind 2 the shift [hidden], bias [names], B [hidden][names].
// Kind 3: behind the head int32 {inputs, {layer, 0: the row itself, 1: the token before the window, 2: the mean before it} of each}, fp32 {half}, and A [inputs * n_embd][hidden]
static bool head_of(std::FILE* f, int32_t (&head)[6]) { return f != nullptr && std::fread(head, 4, 6, f) == 6 && head[0] >= 0x4d415041 && head[0] <= 0x4d415043; }

int Foresee::layer_of(const std::string& path) {
    std::FILE* const f = std::fopen(path.c_str(), "rb");
    int32_t head[6] = {};
    const bool ok = head_of(f, head);
    if (f != nullptr) std::fclose(f);
    return ok ? head[1] : -1;
}

bool Foresee::open(const std::string& path, int n_embd, int n_expert, int n_layers, std::string& err) {
    std::FILE* const f = std::fopen(path.c_str(), "rb");
    int32_t head[6] = {};
    if (!head_of(f, head) || head[3] != n_embd || head[4] <= head[1] || head[5] < 1 || head[4] + head[5] > n_layers || head[2] < 1 || head[2] > kMaxRank) {
        if (f != nullptr) std::fclose(f);
        err = "LAB_FORESEE: not a map for this model: " + path;
        return false;
    }
    k_ = head[1], rank_ = head[2], n_embd_ = n_embd, from_ = head[4] * n_expert, n_ = head[5] * n_expert;
    bool more = true;
    if (int32_t in[1 + 2 * 8] = {}; head[0] == 0x4d415043) {
        more = std::fread(in, 4, 1, f) == 1 && in[0] >= 1 && in[0] <= 8 && std::fread(in + 1, 4, (size_t) in[0] * 2, f) == (size_t) in[0] * 2 && std::fread(&half_, 4, 1, f) == 1 && in[1] == k_ && in[2] == 0;
        for (int i = 1; more && i < in[0]; ++i) more = in[1 + 2 * i] >= 0 && in[1 + 2 * i] < n_layers && (in[2 + 2 * i] == 1 || in[2 + 2 * i] == 2), more_.push_back({in[1 + 2 * i], in[2 + 2 * i] == 2});
    }
    const int wide = n_embd * (1 + (int) more_.size());
    std::vector<float> a((size_t) wide * rank_), bias((size_t) n_), b((size_t) rank_ * n_), shift(head[0] != 0x4d415041 ? (size_t) rank_ : 0);
    const bool read = more && std::fread(a.data(), 4, a.size(), f) == a.size() && std::fread(shift.data(), 4, shift.size(), f) == shift.size() && std::fread(bias.data(), 4, bias.size(), f) == bias.size() && std::fread(b.data(), 4, b.size(), f) == b.size();
    std::fclose(f);
    std::vector<uint16_t> ha(a.size()), hb(b.size());
    for (int i = 0; i < wide; ++i)
        for (int r = 0; r < rank_; ++r) ha[(size_t) r * wide + i] = half_bits(a[(size_t) i * rank_ + r]);   // a direction's numbers beside each other
    for (size_t i = 0; i < b.size(); ++i) hb[i] = half_bits(b[i]);
    const auto put = [](auto*& p, const void* from, size_t bytes) { return cudaMalloc((void**) &p, bytes) == cudaSuccess && (from == nullptr || cudaMemcpy(p, from, bytes, cudaMemcpyHostToDevice) == cudaSuccess); };
    const bool ok = read && put(a_, ha.data(), ha.size() * 2) && put(b_, hb.data(), hb.size() * 2) && put(bias_, bias.data(), bias.size() * 4) && (shift.empty() || put(shift_, shift.data(), shift.size() * 4)) && put(z_, nullptr, (size_t) kRows * rank_ * 4) && put(count_, nullptr, 4) &&
                    cudaMemset(count_, 0, 4) == cudaSuccess && cudaHostAlloc((void**) &out_, sizeof(Out), cudaHostAllocMapped) == cudaSuccess &&
                    (more_.empty() || (put(ud_, nullptr, (size_t) (wide - n_embd) * 4) && cudaHostAlloc((void**) &u_, (size_t) (wide - n_embd) * 4, cudaHostAllocDefault) == cudaSuccess));
    if (!ok) {
        err = "LAB_FORESEE: the map could not be read, or no room for it";
        return false;
    }
    out_->seq = 0;
    if (u_ != nullptr) std::memset(u_, 0, (size_t) (wide - n_embd) * 4);
    basalt::log::info("basalt deepseek41", "lab: a learned map names the heavy experts of layers %d to %d at layer %d (%d hidden, %.0f MiB)", head[4], head[4] + head[5] - 1, k_, rank_, (double) (ha.size() + hb.size()) * 2 / 1048576.0);
    return true;
}

Foresee::~Foresee() {
    for (void* p : {(void*) a_, (void*) b_, (void*) bias_, (void*) shift_, (void*) z_, (void*) count_, (void*) ud_}) cudaFree(p);
    if (out_ != nullptr) cudaFreeHost(out_);
    if (u_ != nullptr) cudaFreeHost(u_);
}

void Foresee::ask(const float* x, int n_tokens, void* stream) {
    const int T = std::min(n_tokens, kRows);
    const cudaStream_t st = (cudaStream_t) stream;
    const int m = (int) more_.size() * n_embd_;
    if (m > 0) cudaMemcpyAsync(ud_, u_, (size_t) m * 4, cudaMemcpyHostToDevice, st);
    k_see_down<<<rank_, 256, 0, st>>>(x, ud_, a_, shift_, n_embd_, m, T, rank_, z_);
    k_see_up<<<(n_ + 255) / 256, 256, 0, st>>>(z_, b_, bias_, n_, from_, T, rank_, least_score(), count_, out_->name);
    k_see_end<<<1, 1, 0, st>>>(count_, &out_->n, &out_->seq, ++seq_);
    asked_ = true;
}

int Foresee::take(const Name*& names) {
    if (!asked_ || out_->seq != seq_) return -1;
    asked_ = false;
    const int n = out_->n;
    std::sort(out_->name, out_->name + n, [](const Name& a, const Name& b) { return a.score > b.score; });
    names = out_->name;
    return n;
}

}  // namespace basalt::models::deepseek41
