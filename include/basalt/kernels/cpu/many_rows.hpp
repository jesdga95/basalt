// include/basalt/kernels/cpu/many_rows.hpp - lab: a prompt's rows through a layer's experts on the processor. The decode windows' batches (ExpertPool) hold eight rows an expert and unpack its weights for every eight; here an expert's
// strip is unpacked once for all its rows, and the rows can come back summed by token.
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

namespace basalt::kernels::cpu {

struct NativeFmt;
class ExpertPool;

class ManyRows {
public:
    struct Expert {
        const uint8_t* blob;            ///< in RAM
        std::vector<int32_t> pairs;     ///< its (token, slot) pairs: token * k + slot
    };
    ManyRows();
    ~ManyRows();
    /// IQ1_S, IQ1_M or IQ2_XXS gate, up and down rows of whole blocks without a tail, on a processor with AVX-512 VNNI.
    static bool fits(const NativeFmt& f);
    /// The experts' outputs for the rows `x` [T][n_embd]. `sum`: out [T][n_embd] = each token's outputs times their weights w[pair]; else out holds a row a pair, one expert's after the other's.
    /// `out` may be `x`: every input is packed before the first output is written. The caller's thread works along with the pool's.
    void run(const NativeFmt& f, const std::vector<Expert>& experts, int k, const float* x, int T, const float* w, bool sum, float* out, ExpertPool& pool);

private:
    struct Impl;
    std::unique_ptr<Impl> i_;
};

}  // namespace basalt::kernels::cpu
