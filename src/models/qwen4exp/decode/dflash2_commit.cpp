#include "basalt/models/qwen4exp/decode/dflash2.hpp"

#include "basalt/core/device_take.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/qwen4exp/kernels/q80_vhead.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/head_topk.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/window_segs.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/decode/dflash2_checks.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/platform/clock.hpp"

#include <algorithm>
#include <climits>
#include <cstring>
#include <optional>
#include <vector>

namespace basalt::core {

namespace wg = basalt::kernels::wgemm;

int Dflash2Drafter::kv_layers(const Lane& ln, int T) const {
    const int t = std::max(T, 1);
    return std::max(1, std::min({c_.layers, kTapRows / t, ln.kv_rows / t}));
}
void Dflash2Drafter::kv_project(Lane& ln, int T, int l0, int l1, cudaStream_t s) const {
    const int64_t KV = (int64_t) c_.n_kv * c_.head_dim;
    const size_t m = 2 * (size_t) (l1 - l0);
    std::vector<const Mat*> w(m);
    std::vector<int64_t> r(m, KV);
    std::vector<float*> y(m);
    for (int l = l0; l < l1; ++l) {
        const size_t i = 2 * (size_t) (l - l0);
        w[i] = &L_[(size_t) l].k;
        w[i + 1] = &L_[(size_t) l].v;
        y[i] = ln.kb + (size_t) (l - l0) * T * KV;
        y[i + 1] = ln.vb + (size_t) (l - l0) * T * KV;
    }
    gemm(w.data(), r.data(), y.data(), (int) m, n_embd_, ln.act, T, ln.ws, s);
}

uint64_t Dflash2Drafter::ring_set_bytes(const Dflash2Config& c) {
    return (uint64_t) c.layers * 2 * (uint64_t) ring_cells(c) * (uint64_t) c.n_kv * (uint64_t) c.head_dim * 2;
}

void Dflash2Drafter::forget_before(int sess, int64_t pos) {
    std::lock_guard<std::mutex> guard(from_mu_);
    if (sess >= 0 && (size_t) sess < from_.size()) from_[(size_t) sess] = std::max<int64_t>(pos, 0);
}

void Dflash2Drafter::skip_prompt_gap(int sess, int64_t tail) {
    std::lock_guard<std::mutex> guard(from_mu_);
    if (sess >= 0 && (size_t) sess < from_.size() && from_[(size_t) sess] > 0)
        from_[(size_t) sess] = std::max(from_[(size_t) sess], tail);
}

bool Dflash2Drafter::rings_for(int sess, std::string& err) {
    if (sess < 0 || (size_t) sess >= rings_.size()) {
        err = "dflash2: rings for a session the drafter does not hold";
        return false;
    }
    if (has_rings(sess)) return true;
    // one allocation a set: a ring's bytes alone would each round up to the driver's page
    const uint64_t one = (uint64_t) cap_ * (uint64_t) c_.n_kv * (uint64_t) c_.head_dim * 2, bytes = ring_set_bytes();
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
        err = std::string("dflash2: a session's rings: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    if (cudaMemset(p, 0, bytes) != cudaSuccess || cudaStreamSynchronize(nullptr) != cudaSuccess) {
        err = std::string("dflash2: zeroing a session's rings: ") + cudaGetErrorString(cudaGetLastError());
        cudaFree(p);
        return false;
    }
    allocs_.push_back(p);
    uint8_t* base = (uint8_t*) p;
    std::vector<Ring>& rs = rings_[(size_t) sess];
    for (size_t l = 0; l < rs.size(); ++l) {
        rs[l].k = (uint16_t*) (base + (2 * l) * one);
        rs[l].v = (uint16_t*) (base + (2 * l + 1) * one);
    }
    if (sess > 0)
        basalt::log::info("basalt dflash2", "session %d's ring set: %.1f MiB on the device", sess, (double) bytes / 1048576.0);
    return true;
}

// rows [row0, row0 + n) of `taps` (null: the lane's) where the fc's product reads them: in place on the device, mapped host rows
// through one copy into the lane's activations (the product's tiles would each cross the bus for them)
bool Dflash2Drafter::device_taps(Lane& ln, const uint16_t* taps, int row0, int n, cudaStream_t s, const uint16_t*& rows,
                                 std::string& err) {
    const size_t at = (size_t) row0 * (size_t) tap_ld();
    rows = (taps != nullptr ? taps : ln.taps) + at;
    if (taps == nullptr && (&ln != &lane_[1] || lane1_taps_host_ == nullptr)) return true;
    const cudaError_t e = cudaMemcpyAsync(ln.act, rows, (size_t) n * (size_t) tap_ld() * sizeof(uint16_t), cudaMemcpyDefault, s);
    if (e != cudaSuccess) {
        err = std::string("dflash2: a commit's taps: ") + cudaGetErrorString(e);
        (void) cudaGetLastError();
        return false;
    }
    rows = static_cast<const uint16_t*>(ln.act);
    return true;
}

bool Dflash2Drafter::commit(int lane, int sess, int row0, int n, int64_t pos, cudaStream_t s, std::string& err,
                            const uint16_t* taps_override) {
    if (n <= 0) return true;
    // A solo verifier can supply a wider tap array. Its stream has finished the previous
    // window. Start at the ring boundary so no slice overwrites another slice's pinned positions.
    if (lane == 0 && taps_override && !row0 && n > lane_[0].rows && n <= kStages * lane_[0].rows) {
        lane_[0].at = 0;
        const int step = lane_[0].rows;
        for (int i = 0; i < n; i += step)
            if (!commit(0, sess, 0, std::min(step, n - i), pos + i, s, err, taps_override + i * tap_ld())) return false;
        return true;
    }
    if (lane < 0 || lane > 1 || sess < 0 || (size_t) sess >= rings_.size() || row0 < 0 || row0 + n > lane_[lane].rows) {
        err = "dflash2: a commit outside the drafter's rows";
        return false;
    }
    if (!has_rings(sess)) { err = "dflash2: a commit for a session without its rings"; return false; }
    if (lane == 1 && lane_[1].scratch_rows > 0 && n > lane_[1].scratch_rows) {
        const int step = lane_[1].scratch_rows;
        for (int off = 0; off < n; off += step) {
            const int cnt = std::min(step, n - off);
            if (!commit(1, sess, row0 + off, cnt, pos + off, s, err, taps_override)) return false;
        }
        return true;
    }
    { std::lock_guard<std::mutex> guard(from_mu_); from_[(size_t) sess] = std::min(from_[(size_t) sess], pos); }
    Lane& ln = lane_[lane];
    if (lane == 1) s = own_;
    const int64_t N = n_embd_, KV = (int64_t) c_.n_kv * c_.head_dim, K = tap_ld();
    // the staging is a ring: lane 0's stream is synced each round (take), lane 1's commits return once run, and the rows
    // committed between two syncs are far fewer than the ring holds
    const int srows = ln.scratch_rows > 0 ? ln.scratch_rows : ln.rows;
    if (ln.at + n > (int64_t) kStages * srows) ln.at = 0;
    int32_t* hp = ln.h_pos + (size_t) ln.at * 3;
    ln.at += n;
    for (int t = 0; t < n; ++t) hp[t * 3] = hp[t * 3 + 1] = hp[t * 3 + 2] = (int32_t) (pos + t);
    if (const cudaError_t e = cudaMemcpyAsync(ln.pos3, hp, (size_t) n * 3 * 4, cudaMemcpyHostToDevice, s); e != cudaSuccess) {
        err = std::string("dflash2: commit: ") + cudaGetErrorString(e);
        (void) cudaGetLastError();
        return false;
    }
    const uint16_t* rows = nullptr;
    if (!device_taps(ln, taps_override, row0, n, s, rows, err)) return false;
    std::optional<kernels::PdlScope> pdl(std::in_place, true, true);
    {
        const Mat* w[1] = {&fc_};
        const int64_t r[1] = {N};
        float* y[1] = {ln.ctx};
        gemm(w, r, y, 1, K, rows, n, ln.ws, s, kernels::q8mma::Table::Fc);
    }
    wg::norm_pack(ln.ctx, hidden_norm_, c_.eps, N, n, ln.act, nullptr, s);
    kernels::RopeSpec rope;
    rope.rot = c_.head_dim;
    rope.theta = c_.theta;
    const int per = kv_layers(ln, n);
    for (int l0 = 0; l0 < c_.layers; l0 += per) {
        const int l1 = std::min(c_.layers, l0 + per);
        kv_project(ln, n, l0, l1, s);
        for (int l = l0; l < l1; ++l) {
            const Layer& D = L_[(size_t) l];
            const Ring& rg = rings_[(size_t) sess][(size_t) l];
            kernels::attn_qk_prepare(nullptr, ln.kb + (size_t) (l - l0) * n * KV, ln.vb + (size_t) (l - l0) * n * KV, nullptr,
                                     D.k_norm, c_.eps, rope, ln.pos3, n, 0, c_.n_kv, nullptr, rg.k, rg.v, pos, s, c_.head_dim,
                                     false, cap_);
        }
    }
    pdl.reset();
    if (lane == 1 && cudaStreamSynchronize(s) != cudaSuccess) { err = "dflash2: a prompt commit failed"; return false; }
    if (cudaGetLastError() != cudaSuccess) { err = "dflash2: commit failed on the device"; return false; }
    return true;
}

bool Dflash2Drafter::commit_after(cudaEvent_t after, int sess, int n, int64_t pos, cudaStream_t s, std::string& err) {
    if (cudaStreamWaitEvent(early_, after, 0) != cudaSuccess) { err = "dflash2: an early commit could not wait"; return false; }
    if (!commit(0, sess, 0, n, pos, early_, err)) return false;
    if (cudaEventRecord(early_done_, early_) != cudaSuccess || cudaStreamWaitEvent(s, early_done_, 0) != cudaSuccess) {
        err = "dflash2: an early commit could not be joined";
        return false;
    }
    return true;
}

bool Dflash2Drafter::commit_window(const int* sess, const int* row0, const int* n, const int64_t* pos, int count,
                                   cudaStream_t s, std::string& err, const uint16_t* taps_override) {
    int T = 0;
    for (int i = 0; i < count; ++i) {
        if (sess[i] < 0 || (size_t) sess[i] >= rings_.size() || row0[i] < 0 || n[i] < 0 || row0[i] + n[i] > lane_[0].rows) {
            err = "dflash2: a commit outside the drafter's rows";
            return false;
        }
        if (!has_rings(sess[i])) { err = "dflash2: a commit for a session without its rings"; return false; }
        T = std::max(T, row0[i] + n[i]);
    }
    if (T == 0) return true;
    if (count > kernels::kWindowSegsMax || row0[0] != 0) {
        err = "dflash2: a commit's windows do not start at row 0 or exceed the segments of a launch";
        return false;
    }
    for (int i = 0; i + 1 < count; ++i)
        if (row0[i + 1] <= row0[i]) {
            err = "dflash2: a commit's windows are not in row order";
            return false;
        }
    {
        std::lock_guard<std::mutex> guard(from_mu_);
        for (int i = 0; i < count; ++i)
            if (n[i] > 0) from_[(size_t) sess[i]] = std::min(from_[(size_t) sess[i]], pos[i]);
    }
    Lane& ln = lane_[0];
    const int64_t N = n_embd_, KV = (int64_t) c_.n_kv * c_.head_dim, K = tap_ld();
    if (ln.at + T > (int64_t) kStages * ln.rows) {
        if (lane0_ev_recorded_ && lane0_ev_ != nullptr) {
            const cudaError_t q = cudaEventQuery(lane0_ev_);
            if (q == cudaErrorNotReady) {
                if (cudaEventSynchronize(lane0_ev_) != cudaSuccess) {
                    err = "dflash2: waiting on prior lane-0 work failed";
                    return false;
                }
            } else if (q != cudaSuccess) {
                err = "dflash2: querying prior lane-0 event failed";
                return false;
            }
        }
        ln.at = 0;
    }
    int32_t* hp = ln.h_pos + (size_t) ln.at * 3;
    ln.at += T;
    for (int t = 0; t < T; ++t) hp[t * 3] = hp[t * 3 + 1] = hp[t * 3 + 2] = 0;   // rows no slot keeps: projected, not stored
    for (int i = 0; i < count; ++i)
        for (int t = 0; t < n[i]; ++t) {
            int32_t* h = hp + (size_t) (row0[i] + t) * 3;
            h[0] = h[1] = h[2] = (int32_t) (pos[i] + t);
        }
    if (lane0_ev_recorded_ && lane0_ev_ != nullptr && cudaStreamWaitEvent(s, lane0_ev_, 0) != cudaSuccess) {
        err = "dflash2: waiting on lane-0 event failed";
        return false;
    }
    if (const cudaError_t e = cudaMemcpyAsync(ln.pos3, hp, (size_t) T * 3 * 4, cudaMemcpyHostToDevice, s); e != cudaSuccess) {
        err = std::string("dflash2: commit_window: ") + cudaGetErrorString(e);
        (void) cudaGetLastError();
        return false;
    }
    const uint16_t* rows = nullptr;
    if (!device_taps(ln, taps_override, 0, T, s, rows, err)) return false;
    const kernels::PdlScope pdl(true, true);
    {
        const Mat* w[1] = {&fc_};
        const int64_t r[1] = {N};
        float* y[1] = {ln.ctx};
        gemm(w, r, y, 1, K, rows, T, ln.ws, s, kernels::q8mma::Table::Fc);
    }
    wg::norm_pack(ln.ctx, hidden_norm_, c_.eps, N, T, ln.act, nullptr, s);
    kernels::RopeSpec rope;
    rope.rot = c_.head_dim;
    rope.theta = c_.theta;
    const int per = kv_layers(ln, T);
    for (int l = 0; l < c_.layers; ++l) {
        const Layer& D = L_[(size_t) l];
        const int l0 = l - l % per;
        if (l == l0) kv_project(ln, T, l0, std::min(c_.layers, l0 + per), s);
        const float* kb = ln.kb + (size_t) (l - l0) * T * KV;
        const float* vb = ln.vb + (size_t) (l - l0) * T * KV;
        // every slot's rows in one launch: a segment runs from its first row to the next one's, so a window's rejected rows
        // land in cells past the kept ones, which the next block writes before anything reads them (cap_ holds a window's rows over)
        kernels::PrepSegs ps;
        ps.n = count;
        for (int i = 0; i < count; ++i) {
            const Ring& rg = rings_[(size_t) sess[i]][(size_t) l];
            ps.row0[i] = row0[i];
            ps.kc[i] = rg.k;
            ps.vc[i] = rg.v;
            ps.cell_host[i] = pos[i];
        }
        ps.row0[count] = T;
        kernels::attn_qk_prepare_segs(nullptr, kb, vb, nullptr, D.k_norm, c_.eps, rope, ln.pos3, 0, c_.n_kv, nullptr, ps, s,
                                      c_.head_dim, false, cap_);
    }
    if (lane0_ev_ != nullptr) {
        if (cudaEventRecord(lane0_ev_, s) != cudaSuccess) {
            err = "dflash2: recording lane-0 event failed";
            return false;
        }
        lane0_ev_recorded_ = true;
    }
    if (cudaGetLastError() != cudaSuccess) { err = "dflash2: commit failed on the device"; return false; }
    return true;
}

}  // namespace basalt::core
