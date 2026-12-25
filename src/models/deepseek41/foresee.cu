// src/models/deepseek41/foresee.cu - see foresee.hpp.
#include "models/deepseek41/foresee.hpp"

#include "basalt/core/on_device.hpp"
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

// z[t][r] = x[t] . a[r], or where there is a shift max(0, x[t] . a[r] + shift[r]): a block a direction, 256 threads
__global__ void k_see_down(const float* __restrict__ x, const uint16_t* __restrict__ a, const float* __restrict__ shift, int n, int T, int rank, float* __restrict__ z) {
    const int r = blockIdx.x, tid = threadIdx.x;
    const __half* const w = (const __half*) a + (size_t) r * n;
    float s[kRows] = {};
    for (int i = tid; i < n; i += 256) {
        const float f = __half2float(w[i]);
        for (int t = 0; t < T; ++t) s[t] += f * x[(size_t) t * n + i];
    }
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

// an expert a block: s = z[t] . b[:, e] + bias[e]; b[:, e] -= rate * (chance(s) - leaned) * z[t] / |z[t]|^2 over the rows
__global__ void k_see_learn(const float* __restrict__ z, uint16_t* __restrict__ b, float* __restrict__ bias, int n, int T, int rank, const Foresee::Lesson* __restrict__ lessons, float rate) {
    const int tid = threadIdx.x;
    __shared__ Foresee::Lesson mine;
    __shared__ float sh[kRows][256], sq[kRows][256];
    if (tid == 0) mine = lessons[blockIdx.x];
    float s[kRows] = {}, q[kRows] = {};
    __syncthreads();
    __half* const w = (__half*) b + mine.expert;
    for (int r = tid; r < rank; r += 256) {
        const float f = __half2float(w[(size_t) r * n]);
        for (int t = 0; t < T; ++t) {
            const float x = z[t * rank + r];
            s[t] += f * x, q[t] += x * x;
        }
    }
    for (int t = 0; t < T; ++t) sh[t][tid] = s[t], sq[t][tid] = q[t];
    for (int h = 128; h > 0; h >>= 1) {
        __syncthreads();
        if (tid < h)
            for (int t = 0; t < T; ++t) sh[t][tid] += sh[t][tid + h], sq[t][tid] += sq[t][tid + h];
    }
    __syncthreads();
    float step[kRows];
    for (int t = 0; t < T; ++t) step[t] = rate * (1.f / (1.f + expf(-(sh[t][0] + bias[mine.expert]))) - (float) ((mine.rows >> t) & 1u)) / fmaxf(sq[t][0], 1e-6f);
    for (int r = tid; r < rank; r += 256) {
        float d = 0;
        for (int t = 0; t < T; ++t) d += step[t] * z[t * rank + r];
        if (d != 0.f) w[(size_t) r * n] = __float2half(__half2float(w[(size_t) r * n]) - d);
    }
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
static bool head_of(std::FILE* f, int32_t (&head)[6]) { return f != nullptr && std::fread(head, 4, 6, f) == 6 && (head[0] == 0x4d415041 || head[0] == 0x4d415042); }

static constexpr int32_t kBefore = 0x4d415045;   // {kind, inputs, hidden, n_embd, 0, layers named}, int32 what each input is, then as kind 2 with A [inputs * n_embd][hidden]

bool Foresee::before_step(const std::string& path) {
    std::FILE* const f = std::fopen(path.c_str(), "rb");
    int32_t kind = 0;
    const bool ok = f != nullptr && std::fread(&kind, 4, 1, f) == 1 && kind == kBefore;
    if (f != nullptr) std::fclose(f);
    return ok;
}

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
    if (f != nullptr && std::fread(head, 4, 6, f) == 6 && head[0] == kBefore && head[1] >= 1 && head[1] <= 6 && head[3] == n_embd) {
        reads_.resize((size_t) head[1]);
        if (std::fread(reads_.data(), 4, reads_.size(), f) != reads_.size()) reads_.clear();
        for (const int32_t r : reads_)
            if (r < 0 || (r >= 8 && r < 1000) || r >= 1000 + n_layers) return std::fclose(f), err = "LAB_FORESEE: not a map for this model: " + path, false;
        n_embd *= head[1], head[1] = -1, head[3] = n_embd, head[0] = 0x4d415042;
    } else if (f != nullptr) std::rewind(f);
    if ((reads_.empty() && !head_of(f, head)) || head[3] != n_embd || head[4] <= head[1] || head[5] < 1 || head[4] + head[5] > n_layers || head[2] < 1 || head[2] > kMaxRank) {
        if (f != nullptr) std::fclose(f);
        err = "LAB_FORESEE: not a map for this model: " + path;
        return false;
    }
    k_ = head[1], rank_ = head[2], n_embd_ = n_embd, from_ = head[4] * n_expert, n_ = head[5] * n_expert;
    std::vector<float> a((size_t) n_embd * rank_), bias((size_t) n_), b((size_t) rank_ * n_), shift(head[0] == 0x4d415042 ? (size_t) rank_ : 0);
    const bool read = std::fread(a.data(), 4, a.size(), f) == a.size() && std::fread(shift.data(), 4, shift.size(), f) == shift.size() && std::fread(bias.data(), 4, bias.size(), f) == bias.size() && std::fread(b.data(), 4, b.size(), f) == b.size();
    std::fclose(f);
    made_of_ = 1469598103934665603ull;
    for (size_t i = 0; i < b.size(); i += 97) {
        uint32_t v;
        std::memcpy(&v, &b[i], 4);
        made_of_ = (made_of_ ^ v) * 1099511628211ull;
    }
    std::vector<uint16_t> ha(a.size()), hb(b.size());
    for (int i = 0; i < n_embd; ++i)
        for (int r = 0; r < rank_; ++r) ha[(size_t) r * n_embd + i] = half_bits(a[(size_t) i * rank_ + r]);   // a direction's numbers beside each other
    for (size_t i = 0; i < b.size(); ++i) hb[i] = half_bits(b[i]);
    const auto put = [](auto*& p, const void* from, size_t bytes) { return cudaMalloc((void**) &p, bytes) == cudaSuccess && (from == nullptr || cudaMemcpy(p, from, bytes, cudaMemcpyHostToDevice) == cudaSuccess); };
    const bool ok = read && put(a_, ha.data(), ha.size() * 2) && put(b_, hb.data(), hb.size() * 2) && put(bias_, bias.data(), bias.size() * 4) && (shift.empty() || put(shift_, shift.data(), shift.size() * 4)) && put(z_, nullptr, (size_t) kRows * rank_ * 4) && put(count_, nullptr, 4) &&
                    cudaMemset(count_, 0, 4) == cudaSuccess && cudaHostAlloc((void**) &out_, sizeof(Out), cudaHostAllocMapped) == cudaSuccess &&
                    cudaHostAlloc((void**) &lesson_, sizeof(Lesson) * kLessons, cudaHostAllocMapped) == cudaSuccess;
    if (!ok) {
        err = "LAB_FORESEE: the map could not be read, or no room for it";
        return false;
    }
    out_->seq = 0;
    if (!reads_.empty() && (!put(in_dev_, nullptr, (size_t) n_embd_ * 4) || cudaHostAlloc((void**) &in_, (size_t) n_embd_ * 4, cudaHostAllocDefault) != cudaSuccess)) {
        err = "LAB_FORESEE: no room for the map";
        return false;
    }
    basalt::log::info("basalt deepseek41", "lab: a learned map names the heavy experts of layers %d to %d at layer %d (%d hidden, %.0f MiB)", head[4], head[4] + head[5] - 1, k_, rank_, (double) (ha.size() + hb.size()) * 2 / 1048576.0);
    return true;
}

Foresee::~Foresee() {
    for (void* p : {(void*) a_, (void*) b_, (void*) bias_, (void*) shift_, (void*) z_, (void*) count_, (void*) in_dev_}) cudaFree(p);
    if (in_ != nullptr) cudaFreeHost(in_);
    if (out_ != nullptr) cudaFreeHost(out_);
    if (lesson_ != nullptr) cudaFreeHost(lesson_);
}

void Foresee::ask(const float* x, int n_tokens, void* stream) {
    const int T = std::min(n_tokens, kRows);
    const cudaStream_t st = (cudaStream_t) stream;
    k_see_down<<<rank_, 256, 0, st>>>(x, a_, shift_, n_embd_, T, rank_, z_);
    k_see_up<<<(n_ + 255) / 256, 256, 0, st>>>(z_, b_, bias_, n_, from_, T, rank_, least_score(), count_, out_->name);
    k_see_end<<<1, 1, 0, st>>>(count_, &out_->n, &out_->seq, ++seq_);
    asked_ = true, named_ = 0;
}

void Foresee::ask_before(void* stream) {
    if (cudaMemcpyAsync(in_dev_, in_, (size_t) n_embd_ * 4, cudaMemcpyHostToDevice, (cudaStream_t) stream) == cudaSuccess) ask(in_dev_, 1, stream);
}

void Foresee::learn(int kept, const std::vector<const std::vector<int32_t>*>& truth, float rate, void* stream) {
    if (kept < 1 || named_ < 1) return;
    place_.resize((size_t) n_, -1);
    int k = 0;
    for (int i = 0; i < named_ && k < kLessons; ++i) place_[(size_t) (out_->name[i].id - from_)] = (int16_t) k, lesson_[k++] = {out_->name[i].id - from_, 0};
    for (const auto* const list : truth)
        for (const int32_t x : *list) {
            const int row = x >> 20, e = (x & 0xfffff) - from_;
            if (row >= std::min(kept, kRows) || e < 0 || e >= n_) continue;
            int16_t& at = place_[(size_t) e];
            if (at < 0 && k < kLessons) at = (int16_t) k, lesson_[k++] = {e, 0};
            if (at >= 0) lesson_[at].rows |= 1u << row;
        }
    for (int i = 0; i < k; ++i) place_[(size_t) lesson_[i].expert] = -1;
    if (k > 0) k_see_learn<<<k, 256, 0, (cudaStream_t) stream>>>(z_, b_, bias_, n_, std::min(kept, kRows), rank_, lesson_, rate);
    lessons_ += k, named_ = 0;
}

bool Foresee::save(const std::string& path) const {
    if (lessons_ == 0) return true;
    std::vector<uint16_t> b((size_t) rank_ * n_);
    if (cudaMemcpy(b.data(), b_, b.size() * 2, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    for (const uint16_t v : b)
        if ((v & 0x7c00) == 0x7c00) return false;   // a broken number: better nothing than that
    const std::string part = path + ".part";
    std::FILE* const f = std::fopen(part.c_str(), "wb");
    if (f == nullptr) return false;
    const uint64_t head[4] = {0x4e41454c30504d41ull, made_of_, b.size(), (uint64_t) lessons_};
    const bool ok = std::fwrite(head, 8, 4, f) == 4 && std::fwrite(b.data(), 2, b.size(), f) == b.size();
    return (std::fclose(f) == 0) && ok && std::rename(part.c_str(), path.c_str()) == 0;
}

bool Foresee::restore(const std::string& path) {
    std::FILE* const f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return false;
    uint64_t head[4] = {};
    std::vector<uint16_t> b((size_t) rank_ * n_);
    const bool ok = std::fread(head, 8, 4, f) == 4 && head[0] == 0x4e41454c30504d41ull && head[1] == made_of_ && head[2] == b.size() && std::fread(b.data(), 2, b.size(), f) == b.size();
    std::fclose(f);
    if (!ok || cudaMemcpy(b_, b.data(), b.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess) return false;
    lessons_ = 0;
    basalt::log::info("basalt deepseek41", "lab: the map at layer %d goes on with what it learned before (%llu lessons)", k_, (unsigned long long) head[3]);
    return true;
}

int Foresee::take(const Name*& names) {
    if (!asked_ || out_->seq != seq_) return -1;
    asked_ = false;
    const int n = out_->n;
    named_ = n;
    std::sort(out_->name, out_->name + n, [](const Name& a, const Name& b) { return a.score > b.score; });
    names = out_->name;
    return n;
}

static std::string learned_file(int layer) {
    static const char* const dir = std::getenv("LAB_SEE_SAVE");
    return dir != nullptr && *dir != 0 ? std::string(dir) + "/map-" + std::to_string(layer) + ".learned" : std::string();
}

bool SeeShared::open(const std::function<int(int)>& device_of, int n_embd, int n_expert, int n_layers, std::string& err) {
    for (const char* p = Foresee::paths(); *p != 0;) {
        const char* const end = std::strchr(p, ':');
        const std::string file = end != nullptr ? std::string(p, end) : std::string(p);
        p = end != nullptr ? end + 1 : p + file.size();
        if (Foresee::before_step(file)) {
            core::OnDevice here(device_of(0));
            before = std::make_unique<Foresee>();
            if (!before->open(file, n_embd, n_expert, n_layers, err)) return false;
            for (const int32_t r : before->reads())
                if (r >= 1000) {
                    kept.push_back({r - 1000, nullptr});
                    if (cudaHostAlloc((void**) &kept.back().at, (size_t) kRows * n_embd * sizeof(float), cudaHostAllocDefault) != cudaSuccess) return err = "LAB_FORESEE: no page-locked memory", false;
                }
            continue;
        }
        const int k = Foresee::layer_of(file);
        if (k < 0 || k >= n_layers) {
            err = "LAB_FORESEE: cannot read " + file;
            return false;
        }
        device_.push_back(device_of(k));
        core::OnDevice here(device_.back());
        maps.push_back(std::make_unique<Foresee>());
        if (!maps.back()->open(file, n_embd, n_expert, n_layers, err)) return false;
        if (const std::string own = learned_file(k); !own.empty()) (void) maps.back()->restore(own);
    }
    return true;
}

SeeShared::~SeeShared() {
    for (const Rows& r : kept)
        if (r.at != nullptr) cudaFreeHost(r.at);
    for (size_t i = 0; i < maps.size(); ++i) {
        core::OnDevice here(device_[i]);
        if (const std::string own = learned_file(maps[i]->layer()); !own.empty() && !maps[i]->save(own)) basalt::log::warn("basalt deepseek41", "lab: what the map at layer %d learned could not be written", maps[i]->layer());
        maps[i].reset();
    }
}

uint64_t SeeShared::bytes() const {
    uint64_t n = 0;
    for (const auto& m : maps) n += m->bytes();
    return n + (before ? before->bytes() : 0);
}

}  // namespace basalt::models::deepseek41
