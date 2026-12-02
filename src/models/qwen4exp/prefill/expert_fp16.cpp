#include "experts.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"

namespace basalt::prefill {
using namespace detail;

// The blob of the expert order[j] holds where the dequantizer can read it, or null when it must be streamed
const uint8_t* Prefill::Run::Chunk::Experts::Group::resident_blob(size_t j) {
    const int32_t e = order[j];
    const int32_t rs = m.host_res ? m.host_res[(size_t) l * m.g->n_expert + e] : -1;
    return rs >= 0 && m.cache ? m.cache->device_slot(rs) : (m.ring_peer ? m.ring_peer->slot_ptr(l, e) : nullptr);
}

bool Prefill::Run::Chunk::Experts::Group::compute_fp16(size_t j, const uint8_t* blob_dev, int slot) {
    const int32_t e = order[j];
    const int q = (int) (j % DQ);
    if (m.dq_of[q] != (int) j) {
        // The ring buffer holds another expert: dequantize this one, and the resident experts after it whose ring
        // buffers are free, in one launch per matrix kind.  One expert's gate and up are 200 tiles, about one per SM,
        // so a launch covering four experts keeps the machine busy instead of running a wave and a tail.
        if (lay.native) {
            const auto& f = lay.fmt[(size_t) l];
            if (basalt::kernels::cpu::exl3_supported(f.gu_type)) {
                // EXL3: both transforms and the scale vectors go into the fp16 weights, so the inputs stay as they are
                const auto L = basalt::kernels::native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
                const void* bd[DQ] = {blob_dev};
                int run = 1;
                while (run < DQ && j + (size_t) run < order.size() && stage_of[j + run] < 0) {
                    const uint8_t* nb = resident_blob(j + (size_t) run);
                    if (nb == nullptr) break;
                    bd[run++] = nb;
                }
                uint16_t* gu[DQ];
                uint16_t* dn[DQ];
                for (int i = 0; i < run; ++i) {
                    const int qi = (int) ((j + (size_t) i) % DQ);
                    gu[i] = m.dq_gu[qi];
                    dn[i] = m.dq_d[qi];
                }
                basalt::kernels::exl3_dequant_gu_f16_multi(L, bd, gu, run, m.cs);
                basalt::kernels::exl3_dequant_down_f16_multi(L, bd, dn, run, m.cs);
                for (int i = 0; i < run; ++i) m.dq_of[(int) ((j + (size_t) i) % DQ)] = (int) (j + (size_t) i);
            } else {
                // NVFP4: the tail's FP32 scales {s_gate, s_up, s_down} go into the fp16 weights
                const float* tail = f.tail ? (const float*) (blob_dev + f.bytes - f.tail) : nullptr;
                basalt::kernels::iq_dequant_gu_f16(f.gu_type, blob_dev, blob_dev + f.up_off, f.n_ff, f.n_embd,
                                                   m.dq_gu[q], m.cs, tail, f.up_type);
                basalt::kernels::iq_dequant_f16(f.d_type, blob_dev + f.down_off, f.n_embd * f.n_ff, m.dq_d[q], m.cs,
                                                tail ? tail + 2 : nullptr);
            }
        } else {
            blob_dequant_f16(blob_dev, m.dq_gu[q], m.dq_d[q], m.cs);
        }
        m.dq_of[q] = (int) j;
    }
    if (slot >= 0) { cudaEventRecord(m.used[slot], m.cs); m.used_of[slot] = slot; }
    const int64_t o0 = m.off[(size_t) e], ne = m.cnt[(size_t) e];
    m.gemm.f16(m.Xs + o0 * N, m.dq_gu[q], m.GU + o0 * 1280, ne, 1280, N);
    swiglu_interleaved(m.GU + o0 * 1280, m.Hh + o0 * 640, ne, m.cs);
    m.gemm.f16(m.Hh + o0 * 640, m.dq_d[q], m.Dm + o0 * N, ne, N, 640);
    return true;
}

}  // namespace basalt::prefill
