#pragma once
#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {
inline constexpr uint32_t kExpertComputeTokens=16,kExpertComputePicks=8,kExpertComputeRows=kExpertComputeTokens*kExpertComputePicks;
inline constexpr uint32_t kExpertPrefillTokens = 1024;
/// MMQ q8_1 wire shape: 128 activation codes and 16 scale/sum bytes, with the input padded to 512 values.
inline constexpr uint64_t expert_prefill_q8_bytes(uint32_t width, uint32_t tokens) {
    return ((uint64_t(width) + 511) / 512) * 4 * 144 * tokens;
}
struct ExpertRoute { uint32_t expert=0,row=0; };
struct ExpertComputeRequest {
    uint32_t layer=0,width=0,tokens=0,picks=0;
    std::vector<ExpertRoute> routes;
    std::vector<float> activations; ///< Token-major canonical FP32, before native quantization.
    std::vector<float> weights; ///< Prefill only: one routing weight per route. Empty for decode.
    std::vector<uint8_t> q8; ///< Optional packed activation matrix in the layer's gate/up MMQ format.
};
struct ExpertComputeResult {
    uint32_t width=0;
    std::vector<uint32_t> rows; ///< In request order; global token-major routed-row IDs.
    std::vector<float> values; ///< Decode: unweighted expert rows. Prefill: weighted FP32 partial sum per token.
    uint64_t total_us=0,prepare_us=0,submit_us=0,drain_us=0;
    uint32_t cpu_rows=0,gpu_rows=0;
};
bool validate_expert_compute(const ExpertComputeRequest&,std::string& err);
bool validate_expert_result(const ExpertComputeRequest&,const ExpertComputeResult&,std::string& err);
std::vector<uint8_t> encode_expert_compute(const ExpertComputeRequest&);
bool decode_expert_compute(const std::vector<uint8_t>&,ExpertComputeRequest&,std::string& err,bool prefill=false,bool q8=false);
std::vector<uint8_t> encode_expert_result(const ExpertComputeResult&);
bool decode_expert_result(const std::vector<uint8_t>&,ExpertComputeResult&,std::string& err,bool prefill=false);

class ExpertWorkerExecutor {
public:
    virtual ~ExpertWorkerExecutor()=default;
    /// One driver; no result is published until all CPU/GPU writers are drained. Cancellation is cooperative.
    virtual bool execute(const ExpertComputeRequest&,const std::atomic<bool>& cancel,ExpertComputeResult&,std::string& err)=0;
};
}
