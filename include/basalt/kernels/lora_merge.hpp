#pragma once

#include <cuda_runtime_api.h>
#include <cstddef>
#include <string>

namespace basalt::kernels {

struct LoraMergeTerm {
    const float* a;  // rank GGUF rows of width in
    const float* b;  // out GGUF rows of width rank
    int rank;
    float scale;
};

class LoraMerger {
public:
    LoraMerger() = default;
    ~LoraMerger();
    LoraMerger(const LoraMerger&) = delete;
    LoraMerger& operator=(const LoraMerger&) = delete;

    static size_t scratch_bytes();
    bool open(std::string& err);
    bool merge(void* weights, int type, int in, int out, const LoraMergeTerm* terms, size_t count, std::string& err);

private:
    void* scratch_ = nullptr;
    void* blas_ = nullptr;
    cudaStream_t stream_ = nullptr;
};

} // namespace basalt::kernels
