#include "experts.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::Experts::finish() {
    if (cpu_fut.valid()) {   // CPU share: its rows into Dm's tail
        cudaEventRecord(m.cpu_gev[1], m.cs);   // after the GPU's expert work
        if (!cpu_fut.get()) {
            if (peer_now) {
                std::string jerr;
                (void) ppc->share->join(m.cs, jerr);
                peer_now = false;
            }
            err = "prefill: a CPU expert has no blob";
            return false;
        }
        cudaMemcpyAsync(m.Dm + (size_t) (T * K - rows_cpu) * N, m.cpu_rows, (size_t) rows_cpu * N * sizeof(float),
                        cudaMemcpyHostToDevice, m.cs);
        owner.stats_.experts_cpu += n_cpu;
        owner.stats_.cpu_share = m.cpu_share_now;
    }
    if (peer_now && !ppc->share->join(m.cs, err)) return false;   // multi-GPU: the peer's rows are in Dm
    if (!(l == 0 && ple_on)) copy_ahead(l + 1);   // layer 1's upload of its PLE rows goes first
    if (fp4_fused_l && fp4::tma_fits((int) N, (int) FF) && m.tp_sync == nullptr) {
        m.comb = HcCombine{reinterpret_cast<const uint16_t*>(m.Dm), m.slot_dev, m.w, m.shared, m.sg, (int) K};   // the layer's hc write sums it
    } else if (fp4_fused_l && fp4::tma_fits((int) N, (int) FF)) {
        moe_combine16(reinterpret_cast<const uint16_t*>(m.Dm), m.slot_dev, m.w, m.shared, m.sg, m.bo, T, K, m.cs);
    } else {
        moe_combine(m.Dm, m.slot_dev, m.w, m.shared, m.sg, m.bo, T, K, m.cs);
    }
    return true;
}

}  // namespace basalt::prefill
