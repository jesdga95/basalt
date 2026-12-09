// src/models/qwen4exp/decode/mtp/lifecycle.cpp - see include/basalt/models/qwen4exp/decode/mtp.hpp.
#include "common.hpp"

namespace basalt::core {

using namespace mtp_detail;

MtpDrafter::~MtpDrafter() {
    const OnDevice on_device(device_);
    if (cs_) cudaStreamSynchronize(cs_);
    if (cs2_) cudaStreamSynchronize(cs2_);
    if (cs3_) cudaStreamSynchronize(cs3_);
    if (ev_done_) cudaEventDestroy(ev_done_);
    for (auto& e : prefill_exec_) if (e) cudaGraphExecDestroy(e);
    for (auto& e : prefill_dev_exec_) if (e) cudaGraphExecDestroy(e);
    if (pf_dev_) cudaFree(pf_dev_);
    if (view_pages_ > 0 && view_count_[0] + view_count_[1] + view_count_[2] + view_count_[3] > 0)
        basalt::log::info("basalt mtp", "slot drafts with the store in place: %llu; through the working K/V: %llu held "
                          "there, %llu with cells the store lacks, %llu past its backed pages",
                          (unsigned long long) view_count_[0], (unsigned long long) view_count_[1],
                          (unsigned long long) view_count_[2], (unsigned long long) view_count_[3]);
    if (pass_count_[0] + pass_count_[2] + pass_count_[3] + pass_count_[4] > 0)
        basalt::log::info("basalt mtp", "slot drafts in one pass: %llu rounds, %llu drafts; rounds slot by slot: %llu the "
                          "layer's paths, %llu a slot not in place, %llu chains",
                          (unsigned long long) pass_count_[0], (unsigned long long) pass_count_[1],
                          (unsigned long long) pass_count_[2], (unsigned long long) pass_count_[3],
                          (unsigned long long) pass_count_[4]);
    if (check_count_[0] > 0)
        basalt::log::info("basalt mtp", "slot pass check: %llu rounds, %llu slot drafts (tier 0 %llu, tier 1 %llu; rounds "
                          "of 1-4 rows %llu, 5-16 %llu, 17-31 %llu, 32+ %llu): drafts differ %llu, probabilities %llu, "
                          "K/V pages %llu",
                          (unsigned long long) check_count_[0], (unsigned long long) check_count_[1],
                          (unsigned long long) check_tier_[0], (unsigned long long) check_tier_[1],
                          (unsigned long long) check_rows_[0], (unsigned long long) check_rows_[1],
                          (unsigned long long) check_rows_[2], (unsigned long long) check_rows_[3],
                          (unsigned long long) check_count_[2], (unsigned long long) check_count_[3],
                          (unsigned long long) check_count_[4]);
    if (pass_arena_) cudaFree(pass_arena_);
    for (KvArena* a : store_arena_) delete a;   // the stores in place before the ranges they borrow
    delete view_work_;
    delete view_scales_;
    delete view_codes_;
    if (view_tabs_) cudaFree(view_tabs_);
    if (view_live_) cudaFree(view_live_);
    if (rstage_) cudaFree(rstage_);
    if (rkeep_) cudaFree(rkeep_);
    if (own_R_) cudaFree(own_R_);
    if (relay_) cudaFree(relay_);
    for (float* r : pend_R_) if (r) cudaFree(r);
    for (auto& row : round_exec_)
        for (auto& e : row) if (e) cudaGraphExecDestroy(e);
    for (auto& row : step_exec_)
        for (auto& e : row) if (e) cudaGraphExecDestroy(e);
    for (auto& row : cond_exec_)
        for (auto& e : row) if (e) cudaGraphExecDestroy(e);
    if (cs_) cudaStreamDestroy(cs_);
    if (cs2_) cudaStreamDestroy(cs2_);
    if (cs3_) cudaStreamDestroy(cs3_);
    if (ev_pf_) cudaEventDestroy(ev_pf_);
    if (ev_pfj_) cudaEventDestroy(ev_pfj_);
    if (ev_fork_) cudaEventDestroy(ev_fork_);
    if (ev_join_) cudaEventDestroy(ev_join_);
    if (dense_) cudaFree(dense_);
    if (experts_) cudaFree(experts_);
    qsa_state_release(st_);
    if (state_arena_) cudaFree(state_arena_);
    if (arena_) cudaFree(arena_);
    if (head_logits_) cudaFree(head_logits_);
    if (dhead_) cudaFree(dhead_);
    if (q4_) cudaFree(q4_);
    if (screen_) cudaFree(screen_);
    if (screen_scr_) cudaFree(screen_scr_);
    if (dvocab_) cudaFree(dvocab_);
    if (dxids_) cudaFree(dxids_);
    if (top_scratch_) cudaFree(top_scratch_);
    if (proxy_) cudaFree(proxy_);
    if (proxy_scratch_) cudaFree(proxy_scratch_);
    if (gstamp_) cudaFree(gstamp_);
    void* hosts[] = {h_tok_, h_step_, h_pos_, h_row_, h_out_, h_prob_, diag_, h_pout_};
    for (void* h : hosts) if (h) cudaFreeHost(h);
}


}
