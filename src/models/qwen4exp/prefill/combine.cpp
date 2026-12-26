#include "experts.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include <cassert>

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::Experts::finish() {
    if (cpu_fut.valid()) {   // CPU share: its rows into Dm's tail
        const bool ready = cpu_fut.get();
        if (!ready || cudaMemcpyAsync(m.Dm + (size_t) (T * K - rows_cpu) * N, m.cpu_rows,
                                      (size_t) rows_cpu * N * sizeof(float), cudaMemcpyHostToDevice, m.cs) != cudaSuccess) {
            if (peer_now) {
                std::string jerr;
                (void) ppc->share->join(m.cs, jerr);
                peer_now = false;
            }
            err = ready ? "prefill: cannot submit CPU expert results" : "prefill: reading CPU expert inputs failed";
            return false;
        }
        owner.stats_.experts_cpu += n_cpu;
        owner.stats_.cpu_share = m.cpu_share_now;
    }
    if (peer_now && !ppc->share->join(m.cs, err)) return false;   // multi-GPU: the peer's rows are in Dm
    if (!(l == 0 && ple_on) && !copy_ahead(l + 1)) return false;   // layer 1's upload of its PLE rows goes first
    const bool d16 = fp4_fused_l && fp4::tma_fits((int) N, (int) FF);   // the TMA down product's BF16 slot rows
    if (m.tp_sync != nullptr) {
        assert(peer_acc == nullptr);
        // TP=2: this rank's half in FP32, combined by the layer's all-reduce as it sends (slice by slice when it slices)
        m.tp_comb.Dm = d16 ? nullptr : m.Dm;
        m.tp_comb.Dm16 = d16 ? reinterpret_cast<const uint16_t*>(m.Dm) : nullptr;
        m.tp_comb.k = (int) K;
    } else if (d16) {
        assert(peer_acc == nullptr);
        m.comb = HcCombine{reinterpret_cast<const uint16_t*>(m.Dm), m.slot_dev, m.w, m.shared, m.sg, (int) K};   // the layer's hc write sums it
    } else if (peer_acc != nullptr) {
        moe_combine_peer(m.Dm, m.slot_dev, m.w, m.shared, m.sg, m.bo, T, K, peer_acc, peer_lo, peer_hi, m.cs);
    } else {
        moe_combine(m.Dm, m.slot_dev, m.w, m.shared, m.sg, m.bo, T, K, m.cs);
    }
    return true;
}

}  // namespace basalt::prefill
