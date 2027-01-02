#include "basalt/core/device_copy.hpp"
#include "basalt/core/vmm.hpp"
#include "common.hpp"
#include "gdn_fold.hpp"
#include "basalt/models/qwen4exp/shape.hpp"
#include "expert_plan.hpp"
#include "diagnostics.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/models/qwen4exp/decode/dflash2.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "basalt/models/qwen4exp/kernels/i8p_head.hpp"
#include "basalt/models/qwen4exp/kernels/fused_gr.hpp"
#include "basalt/models/qwen4exp/kernels/mid_chain.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/stq_dense.hpp"
#include "basalt/kernels/adapter.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "basalt/models/qwen4exp/kernels/q6k_head.hpp"
#include "basalt/models/qwen4exp/kernels/q80_vhead.hpp"
#include "basalt/models/qwen4exp/kernels/s2_expert_grouped.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/kernels/wait_abort.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <cmath>
#include <mutex>
#include <string>

namespace basalt::core {
using namespace verify_detail;

// ---- the routed-expert counts of the zero-doorbell windows (Verifier::tally_), for the server's expert map
namespace {
struct TallyBuf {
    int device;
    uint32_t* d;
    int64_t n;
};
std::mutex g_tally_mu;
std::vector<TallyBuf> g_tally;
cudaStream_t g_tally_stream[16] = {};
uint32_t* g_tally_host = nullptr;
int64_t g_tally_host_n = 0;

void tally_add(int device, uint32_t* d, int64_t n) {
    std::lock_guard<std::mutex> lock(g_tally_mu);
    g_tally.push_back({device, d, n});
}
void tally_drop(uint32_t* d) {
    std::lock_guard<std::mutex> lock(g_tally_mu);
    g_tally.erase(std::remove_if(g_tally.begin(), g_tally.end(), [d](const TallyBuf& b) { return b.d == d; }), g_tally.end());
}
}  // namespace

bool route_tally_read(int64_t n, std::vector<uint32_t>& out) {
    std::lock_guard<std::mutex> lock(g_tally_mu);
    if (g_tally.empty() || n <= 0) return false;
    if (g_tally_host_n < n) {
        if (g_tally_host) cudaFreeHost(g_tally_host);
        g_tally_host = nullptr;
        g_tally_host_n = 0;
        if (cudaMallocHost((void**) &g_tally_host, (size_t) n * sizeof(uint32_t)) != cudaSuccess) {
            cudaGetLastError();
            g_tally_host = nullptr;
            return false;
        }
        g_tally_host_n = n;
    }
    out.assign((size_t) n, 0u);
    bool any = false;
    for (const TallyBuf& b : g_tally) {
        if (b.n != n || b.device < 0 || b.device >= 16) continue;
        const OnDevice on_device(b.device);
        cudaStream_t& s = g_tally_stream[b.device];
        if (s == nullptr && cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) {
            cudaGetLastError();
            s = nullptr;
            continue;
        }
        // a stream of its own: the copy runs beside a window in flight and reads its counts as they are
        if (cudaMemcpyAsync(g_tally_host, b.d, (size_t) n * sizeof(uint32_t), cudaMemcpyDeviceToHost, s) != cudaSuccess ||
            cudaStreamSynchronize(s) != cudaSuccess) {
            cudaGetLastError();
            continue;
        }
        for (int64_t i = 0; i < n; ++i) out[(size_t) i] += g_tally_host[i];
        any = true;
    }
    return any;
}


Verifier::~Verifier() {
    const Verifier* self = this;
    g_diag_verifier.compare_exchange_strong(self, nullptr);
    for (auto& slot : g_live) {
        Verifier* me = this;
        slot.compare_exchange_strong(me, nullptr);
    }
    ple_async_stop();
    const OnDevice on_device(device_);
    if (cs_) cudaStreamSynchronize(cs_);
    if (cm_) cudaStreamSynchronize(cm_);
    if (lz_s_) cudaStreamSynchronize(lz_s_);
    if (ple_s_) cudaStreamSynchronize(ple_s_);
    if (ple_s2_) cudaStreamSynchronize(ple_s2_);
    if (sh_cs_) cudaStreamSynchronize(sh_cs_);
    if (sh_hi_) cudaStreamSynchronize(sh_hi_);
    if (sh_hi2_) cudaStreamSynchronize(sh_hi2_);
    if (ring_hi_) cudaStreamSynchronize(ring_hi_);
    for (cudaStream_t q : qs_)
        if (q) cudaStreamSynchronize(q);
    dm_free();
    for (auto& e : exec_)
        if (e) cudaGraphExecDestroy(e);
    for (auto& e : exec_nr_)
        if (e) cudaGraphExecDestroy(e);
    for (auto& f : commit_exec_)
        for (auto& e : f)
            if (e) cudaGraphExecDestroy(e);
    for (auto& kv : solo_sets_) {
        for (auto& e : kv.second.exec)
            if (e) cudaGraphExecDestroy(e);
        for (auto& e : kv.second.exec_nr)
            if (e) cudaGraphExecDestroy(e);
        for (auto& row : kv.second.commit)
            for (auto& e : row)
                if (e) cudaGraphExecDestroy(e);
    }
    for (auto& kv : exec_bm_)
        if (kv.second) cudaGraphExecDestroy(kv.second);
    for (auto& kv : commit_bm_)
        if (kv.second) cudaGraphExecDestroy(kv.second);
    for (auto& kv : commit_gm_)
        if (kv.second) cudaGraphExecDestroy(kv.second);
    fold_free();   // after the graphs that captured its buffers
    if (arena_b_) cudaFree(arena_b_);
    if (row_bias_device_) cudaFree(row_bias_device_);
    if (row_mask_device_) cudaFree(row_mask_device_);
    if (lp_buf_) cudaFree(lp_buf_);
    if (h_commitb_) cudaFreeHost(h_commitb_);
    if (h_ad_) cudaFreeHost(h_ad_);
    if (h_segb_) cudaFreeHost(h_segb_);
    if (h_segf_) cudaFreeHost(h_segf_);
    if (h_qseg_) cudaFreeHost(h_qseg_);
    if (cs_) cudaStreamDestroy(cs_);
    if (cm_) cudaStreamDestroy(cm_);
    if (ev_commit_go_) cudaEventDestroy(ev_commit_go_);
    if (commit_ctl_) cudaFree(commit_ctl_);
    if (lz_s_) cudaStreamDestroy(lz_s_);
    if (lz_fork_) cudaEventDestroy(lz_fork_);
    if (lz_join_) cudaEventDestroy(lz_join_);
    if (df_taps_ev_) cudaEventDestroy(df_taps_ev_);
    if (sh_cs_) cudaStreamDestroy(sh_cs_);
    if (sh_hi_) cudaStreamDestroy(sh_hi_);
    if (sh_hi2_) cudaStreamDestroy(sh_hi2_);
    if (ev_sh2_) cudaEventDestroy(ev_sh2_);
    if (ring_hi_) cudaStreamDestroy(ring_hi_);
    if (ple_s_) cudaStreamDestroy(ple_s_);
    if (ple_s2_) cudaStreamDestroy(ple_s2_);
    if (ev_ple_fork_) cudaEventDestroy(ev_ple_fork_);
    if (ev_ple_join_) cudaEventDestroy(ev_ple_join_);
    if (ev_ple_val_) cudaEventDestroy(ev_ple_val_);
    for (cudaStream_t q : qs_)
        if (q) cudaStreamDestroy(q);
    for (cudaEvent_t e : qev_)
        if (e) cudaEventDestroy(e);
    if (ev_ring_) cudaEventDestroy(ev_ring_);
    if (ev_ring_join_) cudaEventDestroy(ev_ring_join_);
    if (commit_done_) cudaEventDestroy(commit_done_);
    if (ev_fork_) cudaEventDestroy(ev_fork_);
    if (ev_rg_) cudaEventDestroy(ev_rg_);
    if (ev_join_) cudaEventDestroy(ev_join_);
    if (ev_opt_) cudaEventDestroy(ev_opt_);
    if (fence_ev_) cudaEventDestroy(fence_ev_);
    if (prof_) cudaFree(prof_);
    if (link_st_) cudaFree(link_st_);
    if (skip_) cudaFree(skip_);
    if (slot_off_d_) cudaFree(slot_off_d_);
    if (tally_) {
        tally_drop(tally_);
        cudaFree(tally_);
    }
    if (route_done_) cudaFree(route_done_);
    if (arena_) cudaFree(arena_);
    if (stq_sc_buf_) cudaFree(stq_sc_buf_);
    void* hosts[] = {h_tok_, h_step_, h_pos_, h_commit_, h_ple_, h_out_, h_x_, h_ids_, h_seq_, h_flag_, h_ymiss_, h_pend_,
                     h_flagA_, h_plan_, h_flagB_, h_q_, h_qp_, h_top_, h_head_from_, h_plan_err_, h_pprev_};
    for (void* h : hosts)
        if (h) cudaFreeHost(h);
}

void Verifier::give_back() {
    const OnDevice on_device(device_);
    if (cs_) cudaStreamSynchronize(cs_);
    if (cm_) cudaStreamSynchronize(cm_);
    for (auto& e : exec_)
        if (e) { cudaGraphExecDestroy(e); e = nullptr; }
    for (auto& e : exec_nr_)
        if (e) { cudaGraphExecDestroy(e); e = nullptr; }
    for (auto& f : commit_exec_)
        for (auto& e : f)
            if (e) { cudaGraphExecDestroy(e); e = nullptr; }
    for (auto& kv : exec_bm_)
        if (kv.second) cudaGraphExecDestroy(kv.second);
    for (auto& kv : commit_bm_)
        if (kv.second) cudaGraphExecDestroy(kv.second);
    exec_bm_.clear();
    commit_bm_.clear();
    bm_used_.clear();
    if (arena_b_) { cudaFree(arena_b_); arena_b_ = nullptr; }
    if (arena_) { cudaFree(arena_); arena_ = nullptr; }
    if (stq_sc_buf_) { cudaFree(stq_sc_buf_); stq_sc_buf_ = nullptr; }
    stq_sc_ = {};
}

void Verifier::size_window(int64_t n_vocab, const ModelGeometry& g, int64_t max_cells, int64_t k, int max_t) {
    n_vocab_ = n_vocab;
    const basalt::kernels::QsaShapes s = shapes_of(g);
    cap_ = basalt::kernels::qsa_selection_capacity(s);
    max_blocks_ = max_cells / s.idx_block + 2;
    attn_scratch_floats_ = (int64_t) basalt::kernels::qsa_decode_attn_scratch_floats(cap_, s);
    // the GPU plan's words: counts(4) | start(cap+1) | dst(cap) | tok(cap) | pad | ptr(cap u64) | ptr2(cap u64) | start2(cap+1)
    const int64_t cap = (int64_t) max_t * k;
    plan_i32_ = ((4 + (cap + 1) + cap + cap + 1) & ~1ll) + 4 * cap + (cap + 1) + 1;
}

// On one card dm_init builds the tail even when every expert starts resident. Uniform NVFP4 never needs
// the peer-coverage fallback, so after a loan every row still writes directly into parts_ (record_moe).
bool Verifier::device_window(const ModelGeometry& g, int64_t k, int rows) {
    using namespace basalt::kernels;
    if (basalt::models::qwen4exp::shape_index() != basalt::models::qwen4exp::kA3bShape ||
        rows < 2 || rows > kVerifyDmMaxRows || k <= 0 || k > kDmCap / rows || diagnostics().zero_doorbell)
        return false;
    const auto& lay = cpu::expert_layout();
    if (!lay.native || g.dense() || lay.fmt.size() != (size_t) g.n_layers) return false;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        const auto& f = lay.fmt[(size_t) l];
        if (lay.has_per_expert(l) || f.gu_type != GGML_TYPE_NVFP4 || f.up_type != f.gu_type || f.d_type != f.gu_type ||
            !dec_moe_layer_ok(f, false))
            return false;
    }
    return true;
}

uint64_t Verifier::carve(uint8_t* base, const ModelGeometry& g, int64_t k, int max_t, bool solo) {
    const basalt::kernels::QsaShapes s = shapes_of(g);
    const uint64_t T = (uint64_t) max_t, N = (uint64_t) g.n_embd, HC = (uint64_t) g.hc, K = (uint64_t) k;
    const uint64_t C = (uint64_t) g.ssm_conv_channels, ZV = (uint64_t) g.ssm_value_dim, HV = (uint64_t) g.ssm_v_heads;
    const uint64_t NH = (uint64_t) g.n_head, HD = (uint64_t) g.head_dim, NKV = (uint64_t) g.n_head_kv;
    const uint64_t IQ = (uint64_t) g.idx_q_heads, ID = (uint64_t) g.idx_key_dim;
    const uint64_t nG = (uint64_t) g.n_gdn_layers(), nQ = (uint64_t) g.n_qsa_layers();
    const uint64_t HS = (uint64_t) basalt::kernels::NG_HIST * basalt::kernels::ple_hc_dim();
    const uint64_t TS = (uint64_t) (s.idx_block - 1) * ID;
    const int max_in = (int) std::max<uint64_t>(std::max<uint64_t>(std::max<uint64_t>(N, ZV), NH * HD),
                                                g.dense() ? (uint64_t) g.n_ff : 0);   // a dense feed-forward's down projection reads its width
    Bump b;
    b.base = base;
    tok_ = b.take<int32_t>(token_words(T)); step_ = b.take<int32_t>(T * basalt::kernels::kStepCount);
    pos_ = b.take<int32_t>(T * (NH + NKV + IQ)); commit_ = b.take<int32_t>(2 + T + nG);
    ple_ = b.take<float>(T * N); emb_ = b.take<float>(T * N); R_ = b.take<float>(T * HC * N);
    mixed_ = b.take<float>(T * N); bo_ = b.take<float>(T * N);
    inj_ = b.take<float>(T * HC); inj2_ = b.take<float>(T * HC);
    lo_ = b.take<float>(T * (uint64_t) g.hc_lr); rs_ = b.take<float>(T * HC); xn_ = b.take<float>(T * HC * N);
    xq_ = b.take<uint8_t>(basalt::kernels::native_q8_1_bytes(max_in, (int) T));
    sh_xq_ = b.take<uint8_t>(basalt::kernels::native_q8_1_bytes(max_in, (int) T));
    qkv_L_ = b.take<float>(nG * T * C); h_L_ = b.take<float>(nG * T * C);
    gate_L_ = b.take<float>(nG * T * HV); beta_L_ = b.take<float>(nG * T * HV);
    z_ = b.take<float>(T * ZV); y_ = b.take<float>(T * ZV); gab_ = b.take<float>(2 * T * HV);
    qfull_ = b.take<float>(T * NH * 2 * HD); qcur_ = b.take<float>(T * NH * HD);
    kcur_ = b.take<float>(T * NKV * HD); vcur_ = b.take<float>(T * NKV * HD);
    idx_raw_L_ = b.take<float>(nQ * T * ID); qidx_ = b.take<float>(T * IQ * ID);
    // The screened Q6_K head can leave rows unwritten. TP rank 1 has no local logits.
    const bool scores_in_logits = tp_rank_ != 1 && !(head_on_ && head_form_.vproxy_bytes > 0);
    const bool attn_in_logits = solo && head_form_.i8;
    const uint64_t scores = T * (uint64_t) max_blocks_, scratch = T * (uint64_t) attn_scratch_floats_;
    if (!scores_in_logits) scores_ = b.take<float>(scores);
    sel_ = b.take<int32_t>(T * (uint64_t) cap_);
    attn_ = b.take<float>(T * NH * HD); attn32_ = b.take<float>(T * NH * HD);
    if (!attn_in_logits) attn_scratch_ = b.take<float>(scratch);
    tail_snap_ = b.take<float>(nQ * TS);
    logits_ = b.take<float>(T * (uint64_t) g.n_expert); w_ = b.take<float>(T * K); ids_ = b.take<int32_t>(T * K);
    const bool device_only = solo && device_window(g, k, max_t);
    shared_ = b.take<float>(T * N); parts_ = b.take<float>(T * K * N);
    hit_out_ = device_only ? nullptr : b.take<float>(T * K * N);
    hit_slot_ = b.take<int32_t>(T * K); hit_dst_ = b.take<int32_t>(T * K); hit_count_ = b.take<int32_t>(4);
    plan_ = b.take<int32_t>((uint64_t) plan_i32_ + 16);
    staging_ = device_only ? nullptr : b.take<uint8_t>((uint64_t) kStagingHost * basalt::kernels::cpu::expert_layout().max_blob);
    hit_xq_ = b.take<uint8_t>(T * (N / 32) * 34); hit_xs_ = b.take<float>(T * (N / 32));
    uint64_t nat_act = (N / 32) * 36, nat_scratch = basalt::kernels::native_expert_scratch_bytes((int64_t) (T * K), g.n_ff);
    for (const auto& f : basalt::kernels::cpu::expert_layout().fmt) {   // the EXL3 types need more of both
        nat_act = std::max<uint64_t>(nat_act, basalt::kernels::native_expert_act_bytes(f));
        nat_scratch = std::max<uint64_t>(nat_scratch, basalt::kernels::native_expert_scratch_bytes(
            basalt::kernels::native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff), (int64_t) (T * K)));
    }
    nat_xq_ = b.take<uint8_t>(T * nat_act);
    xh16_ = b.take<uint16_t>(T * N);
    hit_scratch_ = b.take<uint8_t>(std::max<uint64_t>(
        basalt::kernels::moe_hit_grouped_scratch_bytes((int64_t) (T * K), g.n_embd, g.n_ff), nat_scratch));
    head_mixed_ = b.take<float>(T * N); head_inj_ = b.take<float>(HC);
    sh_gate_ = b.take<float>(T * (uint64_t) g.ffn_width());
    sh_up_ = b.take<float>(T * (uint64_t) g.ffn_width()); sh_g_ = b.take<float>(T + 4);
    // Keep scores and attention disjoint even under PDL. The solo int8 head overwrites every row
    // after the last attention merge on the same stream. Commits read neither QSA buffer.
    Bump qsa = b;
    if (scores_in_logits) scores_ = qsa.take<float>(scores);
    if (attn_in_logits) attn_scratch_ = qsa.take<float>(scratch);
    if (tp_rank_ != 1) head_logits_ = b.take<float>(T * (uint64_t) n_vocab_);
    b.used = std::max(b.used, qsa.used);
    if (head_on_ && head_form_.vproxy_bytes > 0) {
        vhead_scratch_ = b.take<uint8_t>(basalt::kernels::q6k_vhead_scratch_bytes());
        head_from_d_ = b.take<int32_t>(4);
    }
    if (head_on_ && head_form_.screened()) {
        vhead_scratch_ = b.take<uint8_t>(head_form_.i8 ? basalt::kernels::i8p_vhead_scratch_bytes()
                                                                   : basalt::kernels::q80p_vhead_scratch_bytes());
        head_keep_d_ = b.take<int32_t>(1);
    } else if (tp_sync_ != nullptr) {
        vhead_scratch_ = b.take<uint8_t>(basalt::kernels::i8p_vhead_scratch_bytes());
        head_keep_d_ = b.take<int32_t>(1);
    }
    hist_snap_ = b.take<float>(T * HS);
    ple_win_ = b.take<float>(2 * T * HC * N);
    ple_key_ = b.take<float>(T * HC * N); ple_val_ = b.take<float>(T * N);
    ple_q8_ = b.take<uint8_t>(basalt::kernels::native_q8_1_bytes((int) N, (int) T));
    if (g.adapter_rank > 0) {
        ad_ = b.take<int32_t>(T); ad_y_ = b.take<float>(T * ZV); ad_ab_ = b.take<float>(2 * T * HV);
        for (float*& z : ad_z_) z = b.take<float>(basalt::kernels::adapter::scratch_floats((int) HC, (int64_t) T, g.adapter_rank));
    }
    {
        const auto& lay = basalt::kernels::cpu::expert_layout();
        bool need_v8 = false;
        for (int64_t l = 0; lay.native && l < lay.n_layers; ++l) {
            if (lay.has_per_expert(l) && basalt::kernels::cpu::stq_pair_supported(lay.gu_type(l, 0))) {
                need_v8 = true;
                break;
            }
        }
        if (need_v8)
            v8_descs_ = b.take<basalt::kernels::Exl3ExpertDesc>((uint64_t) g.n_layers * (uint64_t) g.n_expert);
    }
    return b.used;
}

int Verifier::plan_rows(const ModelGeometry& g, int64_t k, int max_t) {
    if (!g.dense() && k > 0 && (int64_t) max_t * k > basalt::kernels::kResidentPlanEntries)
        return std::max(2, basalt::kernels::kResidentPlanEntries / (int) k);
    return max_t;
}

uint64_t Verifier::arena_bytes(const ModelGeometry& g, const NativeHead::Form* head, int64_t n_vocab, int64_t k,
                               int64_t max_cells, int max_t, bool solo) {
    max_t = plan_rows(g, k, max_t);
    Verifier v;
    v.head_on_ = head != nullptr;
    if (head != nullptr) v.head_form_ = *head;
    v.size_window(n_vocab, g, max_cells, k, max_t);
    return v.carve(nullptr, g, k, max_t, solo);
}

bool Verifier::series_layout(bool wide, std::string& err) {
    const int rows = wide ? series_rows_ : solo_max_t_;
    if (rows == max_t_) return true;
    // Finish lazy layers with the pointers and strides of the window that staged them.
    if (!settle_commit(err)) return false;
    max_t_ = rows;
    size_window(n_vocab_, *g_, ss_->qsa_states[ss_->qsa_primary()].max_cells, ss_->k, rows);
    carve(wide ? series_arena_->data() : (uint8_t*) arena_, *g_, ss_->k, rows, true);
    std::swap(df_taps_, other_taps_);
    head_keep_set_ = -1;
    return true;
}

bool Verifier::back_series(uint64_t reserve, std::string& err) {
    const auto cells = ss_->qsa_states[ss_->qsa_primary()].max_cells;
    const uint64_t arena = arena_bytes(*g_, head_on_ ? &head_form_ : nullptr, n_vocab_, ss_->k, cells, series_rows_, true);
    const uint64_t bytes = arena + series_rows_ * df_ld_ * sizeof(uint16_t);
    // Fund the full rounded allocation before open, which can itself allocate on a VMM refusal.
    const uint64_t gran = vmm::granularity();
    if (!gran || !graph_room((bytes + gran - 1) / gran * gran + kBatchGraphBytes, err)) return false;
    series_arena_ = std::make_unique<ElasticArray>();
    if (!series_arena_->open(bytes, err, 1) || !series_arena_->ensure(bytes, reserve + kBatchGraphBytes, err, cs_)) return false;
    other_taps_ = (uint16_t*) (series_arena_->data() + arena);
    return series_layout(true, err) && capture_commit(series_rows_, err) && capture(series_rows_, err);
}

bool Verifier::release_series(std::string& err) {
    if (!series_layout(false, err)) return false;
    // The slot may already have unbound its graphs. Only the series uses the top commit bucket.
    const auto drop = [](cudaGraphExec_t& ex) {
        if (ex) cudaGraphExecDestroy(ex);
        ex = nullptr;
    };
    const auto release = [&](auto& exec, auto& exec_nr, auto& commit) {
        drop(exec[series_rows_]);
        drop(exec_nr[series_rows_]);
        for (auto& form : commit) drop(form[kSeriesBucket]);
    };
    release(exec_, exec_nr_, commit_exec_);
    for (auto& [slot, set] : solo_sets_) release(set.exec, set.exec_nr, set.commit);
    other_taps_ = nullptr;
    series_arena_.reset();
    return true;
}

void Verifier::prepare_device() {
    basalt::kernels::fused_gr_check();   // once per card: which bitwise-equal hyper-connection read runs there
    basalt::kernels::hc_fused_init();
    basalt::kernels::wait_abort_init();
    basalt::kernels::mid_chain_init();
}

bool Verifier::init(const WeightTable& wt, const ModelGeometry& g, SessionState& ss, const VerifyHits& hits,
                    const NativeHead* head, int max_t, std::string& err, int max_seg, int max_solo, Dflash2Drafter* drafter, bool solo) {
    g_diag_verifier.store(this);
    diag_verify_fn().store(&diag_active_verifier);
    for (auto& slot : g_live) {
        Verifier* none = nullptr;
        if (slot.load() == this || slot.compare_exchange_strong(none, this)) break;
    }
    release_gpu_fn().store(&release_live_verifiers);
    cudaGetDevice(&device_);   // a layer split's stage on another GPU: its streams, graphs and buffers live there
    prepare_device();
    wt_ = &wt;
    g_ = &g;
    ss_ = &ss;
    home_ss_ = &ss;
    hits_ = hits;
    head_ = head;
    head_on_ = head != nullptr;
    head_form_ = head != nullptr ? head->form() : NativeHead::Form{};
    max_t = plan_rows(g, ss.k, max_t);
    max_t_ = max_t;
    batch_seg_max_ = std::clamp(max_seg, 1, (int) basalt::kernels::kSegMaxT);
    solo_max_t_ = std::clamp(max_solo, 1, (int) basalt::kernels::kVerifySegMaxT);
    sampling_.greedy = true;      // a fresh verifier samples greedily until set_sampling says otherwise
    sampling_.temperature = 0.0f;
    if (max_t < 2 || max_t > basalt::kernels::kVerifyMaxT) {
        err = "verify: the window must hold 2.." + std::to_string(basalt::kernels::kVerifyMaxT) + " tokens";
        return false;
    }
    if (!g.dense() && (hits.d_res == nullptr || hits.cache_base == nullptr || hits.blob <= 0)) {
        err = "verify: needs the profile-filled VRAM expert tier (the model file's profile and --expert-cache); with "
              "--expert-cache auto, no VRAM was left for it - the 'no VRAM is left for the expert cache' line above "
              "says how much is short and what makes room (a smaller --max-context, --kv nvfp4, a smaller draft vocabulary, "
              "images on the CPU)";
        return false;
    }
    std::string why;
    if (!layer_verify_compatible(why)) {
        err = "verify: " + why + " (the verify window reproduces the default native decode path)";
        return false;
    }
    if (!basalt::kernels::fused_gr_supported(g.n_embd, g.hc, g.hc_lr) || ss.k != g.n_expert_used || g.ssm_state_size != 128 ||
        g.ssm_d_conv != 4) {
        err = "verify: geometry differs from the artifact's";
        return false;
    }
    if (le_ < 0) le_ = g.n_layers;
    if (lb_ < 0 || lb_ >= le_ || le_ > g.n_layers || (lb_ > 0 && hand_in_ == nullptr) ||
        (le_ < g.n_layers && hand_out_ == nullptr)) {
        err = "verify: the stage's layer range or its hand-off buffers are wrong";
        return false;
    }
    const WeightRef* wo = wt.find("output.weight");
    if (wo == nullptr) { err = "verify: output.weight is missing"; return false; }
    size_window(wo->ne1, g, ss.qsa_states[ss.qsa_primary()].max_cells, ss.k, max_t);

    // Host staging and the device-planned tail serve both widths. Only solo scratch grows.
    const uint64_t T = elastic_series_ ? elastic_series_ : max_t;
    const uint64_t N = (uint64_t) g.n_embd, K = (uint64_t) ss.k;
    const uint64_t NH = (uint64_t) g.n_head, NKV = (uint64_t) g.n_head_kv, IQ = (uint64_t) g.idx_q_heads;
    const uint64_t nG = (uint64_t) g.n_gdn_layers();

    // ---- mapped staging
    const auto mapped = [&](size_t n, void** h, void** d, const char* name = nullptr, std::string* why = nullptr) {
        bool pin_oom = false;
        if (verify_detail::mapped(n, h, d, name, why, &pin_oom)) return true;
        if (!pin_oom || !drafter) return false;
        (void) cudaGetLastError();
        if (!drafter->release_selector_pins()) return false;
        if (why) why->clear();
        return verify_detail::mapped(n, h, d, name, why);
    };
    bool ok = mapped(token_words(T) * sizeof(int32_t), (void**) &h_tok_, (void**) &m_tok_, "tok", &err) &&
              mapped(T * basalt::kernels::kStepCount * 4, (void**) &h_step_, (void**) &m_step_, "step", &err) &&
              mapped(T * (NH + NKV + IQ) * 4, (void**) &h_pos_, (void**) &m_pos_, "pos", &err) &&
              mapped((3 + T + nG) * 4 + 16, (void**) &h_commit_, (void**) &m_commit_, "commit", &err) &&
              mapped(64, (void**) &h_pend_, (void**) &m_pend_, "pend", &err) &&
              mapped(T * N * 4, (void**) &h_ple_, (void**) &m_ple_, "ple", &err) &&
              mapped(T * 4 + 16, (void**) &h_out_, (void**) &m_out_, "out", &err) &&
              mapped(T * 4 + 16, (void**) &h_q_, (void**) &m_q_, "q", &err) &&
              mapped(T * 4 + 16, (void**) &h_qp_, (void**) &m_qp_, "qp", &err) &&
              mapped(T * kTopIds * 4 + 16, (void**) &h_top_, (void**) &m_top_, "top", &err) &&
              mapped(T * N * 4, (void**) &h_x_, (void**) &m_x_, "x", &err) &&
              mapped(T * K * 4, (void**) &h_ids_, (void**) &m_ids_, "ids", &err) &&
              mapped(64, (void**) &h_seq_, (void**) &m_seq_, "seq", &err) &&
              mapped(64, (void**) &h_flag_, (void**) &m_flag_, "flag", &err) &&
              mapped(64, (void**) &h_flagA_, (void**) &m_flagA_, "flagA", &err) &&
              mapped(64, (void**) &h_flagB_, (void**) &m_flagB_, "flagB", &err) &&
              mapped(64, (void**) &h_plan_err_, (void**) &m_plan_err_, "plan_err", &err) &&
              mapped(64, (void**) &h_head_from_, (void**) &m_head_from_, "head_from", &err) &&
              mapped(64, (void**) &h_pprev_, (void**) &m_pprev_, "pprev", &err) &&
              mapped(T * K * N * 4, (void**) &h_ymiss_, (void**) &m_ymiss_, "ymiss", &err) &&
              (g.adapters == nullptr || mapped(T * 4, (void**) &h_ad_, (void**) &m_ad_, "ad", &err));
    if (!ok) return false;
    // the GPU plan: counts(4) | start(cap+1) | dst(cap) | tok(cap) | pad | ptr(cap u64) | ptr2(cap u64) | start2(cap+1)
    {
        const int64_t cap = (int64_t) max_t * ss.k;
        const int64_t i32 = 4 + (cap + 1) + cap + cap;
        const int64_t ptr_off = (i32 + 1) & ~1ll;
        if (!mapped((size_t) plan_i32_ * 4 + 64, (void**) &h_plan_, (void**) &m_plan_)) {
            err = "verify: mapped plan allocation failed";
            return false;
        }
        sink_.counts = h_plan_;
        sink_.start = h_plan_ + 4;
        sink_.dst = sink_.start + cap + 1;
        sink_.tok = sink_.dst + cap;
        sink_.ptr = (unsigned long long*) (h_plan_ + ptr_off);
        sink_.ptr2 = sink_.ptr + cap;
        sink_.start2 = h_plan_ + ptr_off + 4 * cap;
        sink_.cap = cap;
        sink_.publish = &Verifier::publish_plan;
        sink_.staged = &Verifier::raise_flag_b;
        sink_.ctx = this;
    }

    // ---- the device arena: the same sequence counted, then carved
    solo = solo && hits.h_res != nullptr && !peer_ && xpeers_.empty() && !tp_sync_ && lb_ == 0 && le_ == g.n_layers;
    const uint64_t arena_b = carve(nullptr, g, ss.k, max_t, solo);
    arena_held_ = arena_b;
    if (cudaMalloc(&arena_, arena_b) != cudaSuccess) {
        err = "verify: the device arena (" + std::to_string(arena_b >> 20) + " MiB) does not fit";
        return false;
    }
    cudaMemset(arena_, 0, arena_b);
    {   // two stamps a layer around the staged copies of a batch window (read between windows to measure the link under load)
        const size_t nst = (size_t) g.n_layers * 2;
        if (cudaMalloc((void**) &link_st_, nst * 8) != cudaSuccess) { link_st_ = nullptr; (void) cudaGetLastError(); }
        else cudaMemset(link_st_, 0, nst * 8);
    }
    prof_on_ = diagnostics().profile;
    if (prof_on_) decode_gaps().host_on = true;
    if (next_ == nullptr && exp_flag("host_ev", 0) != 0) decode_events().enable(4000);
    if (prof_on_) {
        const size_t np = (size_t) g.n_layers * kProfPer + 8;
        if (cudaMalloc((void**) &prof_, np * 8) != cudaSuccess) { prof_on_ = false; prof_ = nullptr; cudaGetLastError(); }
        else { cudaMemset(prof_, 0, np * 8); prof_h_.assign(np, 0); }
    }
    carve((uint8_t*) arena_, g, ss.k, max_t, solo);
    // ---- the dense STQ-Trellis decode scratch (meta.dense_stq): one carve for every STQ projection of this
    // card's layers' windows.  The rows are the widest window; max_k covers a dual gate+up call (twice the
    // widest input) and every single-matrix input (the SSM's value and conv widths, the QSA's query width, the
    // FFNs' and shared experts' widths, the widest STQ input); max_out every output the kernels write through
    // the scratch (the GDN qkv and QSA query widths, the FFN widths, n_embd, the widest STQ output).
    {
        int64_t max_stq_in = 0, max_stq_out = 0;
        for (const auto& kv : wt.all()) {
            if (!kv.second.has_stq()) continue;
            max_stq_in = std::max<int64_t>(max_stq_in, kv.second.ne0);
            max_stq_out = std::max<int64_t>(max_stq_out, kv.second.ne1);
        }
        if (max_stq_in > 0) {
            const int stq_rows = std::min(max_t_, 64);
            const int64_t max_k = std::max<int64_t>({2 * g.n_embd, g.ssm_value_dim, g.n_head * g.head_dim, g.n_ff,
                                                     g.shared_ff, max_stq_in});
            const int64_t max_out = std::max<int64_t>({g.ssm_conv_channels, g.n_head * 2 * g.head_dim, g.n_ff, g.shared_ff,
                                                       g.n_embd, max_stq_out});
            if (stq_sc_buf_ != nullptr) {
                cudaFree(stq_sc_buf_);
                stq_sc_buf_ = nullptr;
            }
            if (cudaMalloc(&stq_sc_buf_, basalt::kernels::stq_decode_scratch_bytes(stq_rows, max_k, max_out)) !=
                cudaSuccess) {
                cudaGetLastError();
                err = "verify: the dense STQ decode scratch does not fit";
                return false;
            }
            basalt::kernels::stq_decode_scratch_init(stq_sc_, stq_sc_buf_, stq_rows, max_k, max_out);
            basalt::kernels::stq_dense_prepare_device();
        }
    }
    if (v8_descs_ != nullptr) {
        const auto& lay = basalt::kernels::cpu::expert_layout();
        std::vector<basalt::kernels::Exl3ExpertDesc> hd((size_t) g.n_layers * (size_t) g.n_expert);
        for (int64_t l = 0; lay.native && l < g.n_layers && l < lay.n_layers; ++l) {
            if (!lay.has_per_expert(l) || !basalt::kernels::cpu::stq_pair_supported(lay.gu_type(l, 0))) continue;
            const auto& f = lay.fmt[(size_t) l];
            for (int64_t e = 0; e < g.n_expert; ++e) {
                hd[(size_t) l * (size_t) g.n_expert + (size_t) e] =
                    basalt::kernels::exl3_expert_desc_pair1(lay.gu_type(l, e), lay.d_type(l, e), f.n_embd, f.n_ff);
            }
        }
        if (cudaMemcpy(v8_descs_, hd.data(), hd.size() * sizeof(basalt::kernels::Exl3ExpertDesc),
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "verify: v8 STQ expert descriptor upload failed";
            return false;
        }
    }
    sink_.staging_cap = kStagingHost;
    if (cudaStreamCreateWithFlags(&cs_, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&sh_cs_, cudaStreamNonBlocking) != cudaSuccess) {
        err = "verify: stream create failed";
        return false;
    }
    {
        int least = 0, greatest = 0;
        if (cudaDeviceGetStreamPriorityRange(&least, &greatest) != cudaSuccess ||
            cudaStreamCreateWithPriority(&sh_hi_, cudaStreamNonBlocking, greatest) != cudaSuccess ||
            cudaStreamCreateWithPriority(&sh_hi2_, cudaStreamNonBlocking, greatest) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_sh2_, cudaEventDisableTiming) != cudaSuccess ||
            cudaStreamCreateWithPriority(&ring_hi_, cudaStreamNonBlocking, greatest) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_ring_, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_ring_join_, cudaEventDisableTiming) != cudaSuccess ||
            cudaStreamCreateWithFlags(&ple_s_, cudaStreamNonBlocking) != cudaSuccess ||
            cudaStreamCreateWithFlags(&ple_s2_, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_ple_fork_, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_ple_join_, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_ple_val_, cudaEventDisableTiming) != cudaSuccess) {
            err = "verify: side stream create failed";
            return false;
        }
        basalt::log::info("basalt verify", "side branches at stream priority %d", greatest);
    }
    if (cudaStreamCreateWithFlags(&cm_, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_commit_go_, cudaEventDisableTiming) != cudaSuccess ||
        cudaMalloc((void**) &commit_ctl_, sizeof(basalt::kernels::CommitCtl)) != cudaSuccess ||
        cudaMemset(commit_ctl_, 0, sizeof(basalt::kernels::CommitCtl)) != cudaSuccess) {
        err = "verify: commit stream create failed";
        return false;
    }
    {
        int sms = 0;
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device_ >= 0 ? device_ : 0);
        fin_blocks_ = sms;
        // Qwen4-35B-A3B's windows of five to eight rows take the mid chain on every card (bitwise the three kernels it
        // replaces there, and faster); Flash-Next's keep them at 160 SMs or more
        mid_max_t_ = sms < 160 || basalt::models::qwen4exp::shape_index() == basalt::models::qwen4exp::kA3bShape
                         ? basalt::kernels::kMidChainMaxT : 4;
        gdn_in_place_ = basalt::core::exp_flag("gdn_in_place", 1) != 0;
        mid_rec_flags_ = basalt::core::exp_flag("mid_rec_flags", 0) != 0;
        // the mid chain's kernels for this stage's GDN projection types, loaded here: outside any capture, and only those
        for (int64_t l = lb_; l < le_; ++l) {
            if (is_qsa_layer(g, l)) continue;
            const LayerView v(wt, l);
            const WeightRef *wqkv = v.get("attn_qkv.weight"), *wg = v.get("attn_gate.weight"), *wout = v.get("ssm_out.weight");
            if (wqkv != nullptr && wg != nullptr && wout != nullptr && wqkv->native_data && wg->native_data && wout->native_data)
                basalt::kernels::mid_chain_ready((int) g.n_embd, wqkv->native_type, wg->native_type, wout->native_type);
        }
    }
    if (!basalt::kernels::gdn_commit_lazy_none(commit_ctl_) ||
        cudaStreamCreateWithFlags(&lz_s_, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&lz_fork_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&lz_join_, cudaEventDisableTiming) != cudaSuccess) {
        err = "verify: lazy commit stream create failed";
        return false;
    }
    *(volatile uint32_t*) h_pend_ = 0;
    if (cudaEventCreateWithFlags(&commit_done_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_fork_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_join_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_rg_, cudaEventDisableTiming) != cudaSuccess) {
        err = "verify: event create failed";
        return false;
    }
    {
        int least = 0, greatest = 0;
        bool qok = cudaDeviceGetStreamPriorityRange(&least, &greatest) == cudaSuccess;
        for (auto& q : qs_) qok = qok && cudaStreamCreateWithPriority(&q, cudaStreamNonBlocking, greatest) == cudaSuccess;
        for (auto& e : qev_) qok = qok && cudaEventCreateWithFlags(&e, cudaEventDisableTiming) == cudaSuccess;
        if (!qok) { err = "verify: QSA branch stream create failed"; return false; }
    }
    // Check whether 100% of experts across [lb_, le_) are resident in this stage's VRAM cache.
    // When true, every layer plans on device and writes directly into parts_ without any CPU doorbells,
    // wait_flag_ge spins, PCIe empty launches, or moe_hit_add copies.
    all_resident_ = false;
    ar_off_ = false;
    if (h_plan_err_ != nullptr) *(volatile uint32_t*) h_plan_err_ = 0;
    if (tp_sync_ != nullptr) {
        all_resident_ = true;
    } else if (hits.h_res != nullptr && hits.d_res != nullptr && hits.cache_base != nullptr) {
        {
            bool all_ok = true;
            for (int64_t l = lb_; l < le_ && all_ok; ++l) {
                for (int64_t e = 0; e < g.n_expert; ++e) {
                    if (hits.h_res[l * g.n_expert + e] < 0) {
                        all_ok = false;
                        break;
                    }
                }
            }
            ar_forced_ = diagnostics().zero_doorbell;
            all_resident_ = all_ok || ar_forced_;
        }
    }
    device_plan_ = false;
    if (all_resident_ || device_plan_) {
        bool ok2 = true;
        if (device_plan_)
            ok2 = cudaMalloc((void**) &skip_, 64) == cudaSuccess && cudaMemset(skip_, 0, 64) == cudaSuccess;
        if (ok2 && hits.slot_off != nullptr && hits.n_slots > 0) {
            ok2 = cudaMalloc((void**) &slot_off_d_, (size_t) hits.n_slots * sizeof(unsigned long long)) == cudaSuccess &&
                  basalt::core::device_copy(slot_off_d_, hits.slot_off, (size_t) hits.n_slots * sizeof(unsigned long long),
                             cudaMemcpyHostToDevice) == cudaSuccess;
        }
        if (!ok2) { cudaGetLastError(); all_resident_ = false; device_plan_ = false; }
    }
    // the expert map's routed counts: the zero-doorbell graph plans on the device, so its plan kernels count them
    // (a few atomics a layer in a kernel that runs anyway); without the buffer they count nothing
    if (all_resident_ && tally_ == nullptr && g.n_layers > 0 && g.n_expert > 0) {
        const size_t tb = (size_t) g.n_layers * (size_t) g.n_expert * sizeof(uint32_t);
        if (cudaMalloc((void**) &tally_, tb) == cudaSuccess && cudaMemset(tally_, 0, tb) == cudaSuccess) {
            int dev = 0;
            if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
            tally_add(dev, tally_, g.n_layers * g.n_expert);
        } else {
            cudaGetLastError();
            if (tally_) cudaFree(tally_);
            tally_ = nullptr;
        }
    }
    if (tp_sync_ == nullptr && !dm_init(err)) return false;
    // without the counter the router and the plan stay two launches
    if ((all_resident_ || dm_ != nullptr) && route_done_ == nullptr &&
        (cudaMalloc((void**) &route_done_, sizeof(uint32_t)) != cudaSuccess ||
         cudaMemset(route_done_, 0, sizeof(uint32_t)) != cudaSuccess)) {
        cudaGetLastError();
        if (route_done_) cudaFree(route_done_);
        route_done_ = nullptr;
    }
    basalt::log::info("basalt verify", "window up to %d tokens, %.1f MiB of device buffers%s", max_t,
                 (double) arena_b / 1048576.0,
                 tp_sync_ != nullptr ? (tp_rank_ == 0 ? " (TP=2 rank 0: zero-doorbell graph)" : " (TP=2 rank 1: zero-doorbell graph)")
                                     : (all_resident_ ? " (100% VRAM resident: zero-doorbell graph)" : ""));
    return true;
}

}  // namespace basalt::core
