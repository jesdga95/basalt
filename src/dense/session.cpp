// src/dense/session.cpp - a conversation of the dense stack as a model::ModelSession.
#include "basalt/core/device_copy.hpp"
#include "internal.hpp"

#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/expert_map.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/log.hpp"
#include "basalt/program/expert_spill.hpp"
#include "basalt/vision/encoder_cuda.hpp"
#include "basalt/vision/preprocess.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace basalt::dense {
namespace {

using model::Result;
using model::Status;

Result fail(const std::string& m) { return {Status::Error, m}; }

bool sync_chain(const SessionState& st) {
    if (cudaStreamSynchronize(st.stream) != cudaSuccess) return false;
    for (const SessionState* p = st.peer.get(); p != nullptr; p = p->peer.get())
        if (cudaStreamSynchronize(p->stream) != cudaSuccess) return false;
    return true;
}

}  // namespace

// One session's device state on the card of model `m` (its layers' cells and recurrent state; on the card that holds layer 0
// also the logits, the picks and the drafter's state), on the current device.
bool init_state(Model& m, SessionState& st, std::string& err) {
    cudaGetDevice(&st.dev);
    const Geometry& g = m.g;
    if (cudaStreamCreateWithPriority(&st.stream, cudaStreamNonBlocking, decode_priority()) != cudaSuccess ||
        cudaStreamCreateWithPriority(&st.side, cudaStreamNonBlocking, decode_priority()) != cudaSuccess ||
        cudaEventCreateWithFlags(&st.fork, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&st.join, cudaEventDisableTiming) != cudaSuccess) {
        err = "cannot create a CUDA stream";
        return false;
    }
    // the drafter's state, the logits and the picks on the card that holds layer 0
    const bool head = m.lb == 0, mtp = head && m.o.drafter == Drafter::Mtp, block = head && m.o.drafter == Drafter::Block;
    size_t blockbytes = 0;
    if (block) {
        const BlockDrafter& bd = m.w.dflash;
        blockbytes = bd.layers.size() * 2 * (size_t) (bd.window + 256) * bd.n_kv * bd.head_dim * 2 +
                      (size_t) kWindow * (g.n_embd * 4 + 16) + 64 * 256;
    }
    // with the KV pool the arena holds no cells: each cache reserves the whole context's range and maps it as it is used
    const bool pooled = m.o.kv_pool;
    const bool alt = !pooled || m.sessions_made++ == 0;
    const size_t C = (size_t) g.conv_channels(), HV = (size_t) g.gdn_v_heads;
    st.gdn_floats = (size_t) g.gdn_state * HV * g.gdn_state + C * 3;
    const size_t ng = (size_t) m.n_gdn;
    const uint64_t dev_bytes = session_bytes(g, pooled ? 0 : m.o.max_context, mtp, m.o.kv_format(), m.o.kv_resident, m.lb, m.le) -
                               (alt ? 0 : ng * st.gdn_floats * 4);
    // with the KV pool the session's own buffers are a fixed region of the pool too, mapped while the slot holds a
    // conversation (kv_back), so an idle slot costs nothing
    if (pooled) {
        void* base = st.pooled.add_fixed(dev_bytes + blockbytes, err);
        if (!base) return false;
        st.arena.adopt(base, dev_bytes + blockbytes);
    } else if (!st.arena.reserve(dev_bytes + blockbytes)) {
        err = m.o.arch + ": out of device memory for a session of " + std::to_string((long long) m.o.max_context) +
              " cells (" + std::to_string((unsigned long long) (dev_bytes >> 20)) + " MiB); lower --max-context or --max-running";
        return false;
    }
    if (ng) {
        st.gdn = st.gdn_first = st.arena.take<float>(ng * st.gdn_floats);
        st.gdn_alt = alt ? st.arena.take<float>(ng * st.gdn_floats) : nullptr;
    }
    const size_t cells = (size_t) m.o.max_context * g.n_kv * g.head_dim;
    // with K/V streaming each layer keeps its first `near` cells here and the rest in page-locked host memory
    const int64_t near_cells = resident_cells(m.o.max_context, m.o.kv_resident);
    const size_t n_near = (size_t) near_cells * g.n_kv * g.head_dim, n_far = cells - n_near;
    uint8_t* host = nullptr;
    if (n_far > 0 && m.n_attn > 0) {
        const uint64_t hb = session_host_bytes(g, m.o.max_context, m.o.kv_format(), m.o.kv_resident) / (uint64_t) g.attn_layers() * m.n_attn;
        if (cudaHostAlloc(&st.far_host, hb, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
            cudaGetLastError();
            st.far_host = nullptr;
            err = m.o.arch + ": out of page-locked memory for the streamed K/V (" + std::to_string((unsigned long long) (hb >> 20)) +
                  " MiB); raise --kv-resident or lower --max-context or --max-running";
            return false;
        }
        host = (uint8_t*) st.far_host;
    }
    // the far cells of one layer, carved from the host block (device-mapped: the same address on the card)
    const auto far_view = [&](kernels::KvFar& f) {
        f.at = near_cells;
        if (m.o.kv_int8) {
            f.q8.k = (int8_t*) host;
            f.q8.v = f.q8.k + n_far;
            f.q8.ks = (uint16_t*) (f.q8.v + n_far);
            f.q8.vs = f.q8.ks + n_far / 64;
            host = (uint8_t*) (f.q8.vs + n_far / 64);
        } else {
            f.k = (uint16_t*) host;
            f.v = f.k + n_far;
            host = (uint8_t*) (f.v + n_far);
        }
    };
    const uint64_t kv_row = (uint64_t) g.n_kv * g.head_dim;   // one cell's values
    // with the KV pool every per-position cache of the session shares one range of the whole context, a position's cells
    // side by side (core::PooledKv::add_cells), backed on demand (kv_back); the caches in the order the loop below takes them
    std::vector<void*> cells_at;
    size_t cell_next = 0;
    if (pooled) {
        std::vector<uint64_t> per;
        for (int i = 0; i < m.n_attn; ++i) {
            if (m.o.kv_k8v5) per.insert(per.end(), {kernels::kv8_key_bytes(kv_row), kernels::kv8_value_bytes(kv_row)});
            else if (m.o.kv_quantized())
                per.insert(per.end(), {kernels::kv_code_bytes(kv_row, m.o.kv_fp4), kernels::kv_code_bytes(kv_row, m.o.kv_fp4),
                                       kernels::kv_scale_bytes(kv_row, m.o.kv_fp4), kernels::kv_scale_bytes(kv_row, m.o.kv_fp4)});
            else per.insert(per.end(), {kv_row * 2, kv_row * 2});
        }
        if (mtp) per.insert(per.end(), {kv_row * 2, kv_row * 2});
        if (!per.empty() && st.pooled.add_cells(per, m.o.max_context, cells_at, err) == 0) return false;
    }
    // a per-position cache of `per_cell` bytes a cell: from the arena (its first n_near cells), or the pool range's next
    const auto cache = [&](uint64_t per_cell, uint64_t n_cells) -> void* {
        if (!pooled) return st.arena.take_bytes((size_t) (per_cell * n_cells));
        return cells_at[cell_next++];
    };
    for (int i = 0; i < m.n_attn; ++i) {
        kernels::KvInt8 q8;
        st.far_kv.emplace_back();
        if (n_far > 0) far_view(st.far_kv.back());
        if (m.o.kv_quantized()) {
            const bool f4 = m.o.kv_fp4;
            q8.fp4 = f4;
            q8.k8v5 = m.o.kv_k8v5;
            if (m.o.kv_k8v5) {
                q8.k = (int8_t*) cache(kernels::kv8_key_bytes(kv_row), (uint64_t) near_cells);
                q8.v = (int8_t*) cache(kernels::kv8_value_bytes(kv_row), (uint64_t) near_cells);
            } else {
                q8.k = (int8_t*) cache(kernels::kv_code_bytes(kv_row, f4), (uint64_t) near_cells);
                q8.v = (int8_t*) cache(kernels::kv_code_bytes(kv_row, f4), (uint64_t) near_cells);
                q8.ks = (uint16_t*) cache(kernels::kv_scale_bytes(kv_row, f4), (uint64_t) near_cells);
                q8.vs = (uint16_t*) cache(kernels::kv_scale_bytes(kv_row, f4), (uint64_t) near_cells);
            }
            st.kc.push_back(nullptr);
            st.vc.push_back(nullptr);
            if (!q8.v) {
                err = m.o.arch + ": the KV cache does not fit the session's arena";
                return false;
            }
        } else {
            st.kc.push_back((uint16_t*) cache(kv_row * 2, (uint64_t) near_cells));
            st.vc.push_back((uint16_t*) cache(kv_row * 2, (uint64_t) near_cells));
        }
        q8.cs = st.pooled.stride();   // (the fp16 caches' too)
        st.kq.push_back(q8);
    }
    if (mtp) {
        st.mtp_kc = (uint16_t*) cache(kv_row * 2, (uint64_t) m.o.max_context);
        st.mtp_vc = (uint16_t*) cache(kv_row * 2, (uint64_t) m.o.max_context);
        st.hid = st.arena.take<float>((size_t) kWindow * g.n_embd);
        st.tail = st.arena.take<float>(g.n_embd);
        st.chain = st.arena.take<float>(2 * (size_t) g.n_embd);
        st.lp = st.arena.take<float>((size_t) kWindow * kernels::kLogprobStride);
        st.win_tok = st.arena.take<int32_t>(kWindow);
        if (!st.win_tok) {
            err = m.o.arch + ": the drafter's buffers do not fit the session's arena";
            return false;
        }
    }
    if (block) {
        const BlockDrafter& bd = m.w.dflash;
        st.dctx_cap = bd.window + 256;
        for (size_t l = 0; l < bd.layers.size(); ++l) {
            st.dk.push_back(st.arena.take<uint16_t>((size_t) st.dctx_cap * bd.n_kv * bd.head_dim));
            st.dv.push_back(st.arena.take<uint16_t>((size_t) st.dctx_cap * bd.n_kv * bd.head_dim));
        }
        st.dacc = st.arena.take<float>((size_t) kWindow * g.n_embd);
        st.dids = st.arena.take<int32_t>(kWindow);
        st.dconf = st.arena.take<float>(kWindow);
        st.dq_ids = st.arena.take<int32_t>((size_t) kWindow * kDraftQ);
        st.dq_p = st.arena.take<float>((size_t) kWindow * kDraftQ);
        st.dtree = st.arena.take<kernels::DraftTree>(1);
        st.dtree_out = st.arena.take<kernels::TreeVerifyOut>(1);
        st.win_tok = st.arena.take<int32_t>(kWindow);
        if (!st.win_tok) {
            err = m.o.arch + ": the block drafter's buffers do not fit the session's arena";
            return false;
        }
    }
    if (head) {
        st.logits = st.arena.take<float>((size_t) kWindow * g.n_vocab);
        st.picks = st.arena.take<int32_t>(kWindow);
    }
    st.n_keep = st.arena.take<int32_t>(4);
    if (!st.n_keep || (ng && !st.gdn) || (!st.kc.empty() && !m.o.kv_quantized() && !st.vc.back())) {
        err = m.o.arch + ": a session's buffers do not fit its arena";
        return false;
    }
    if (pooled) {   // what a running slot takes from the pool at least: its own region, a step of every cache, its graphs
        st.pooled.set_unmapped(kSessionGraphs);
        m.last_fixed = st.pooled.least_backing();
    }
    // (a pooled region is cleared as it is mapped)
    if (!pooled && ng && cudaMemsetAsync(st.gdn, 0, ng * st.gdn_floats * 4, st.stream) != cudaSuccess) {
        err = "clearing the recurrent state failed";
        return false;
    }
    return cudaStreamSynchronize(st.stream) == cudaSuccess;
}

// The session's own window graphs gone (captured again on their next run, at the same addresses).
void drop_graphs(SessionState& st) {
    for (cudaGraphExec_t& e : st.mtp_wg)
        if (e) {
            cudaGraphExecDestroy(e);
            e = nullptr;
        }
    for (auto& per_buffer : st.wg)
        for (cudaGraphExec_t& e : per_buffer)
            if (e) {
                cudaGraphExecDestroy(e);
                e = nullptr;
            }
    for (auto& per_buffer : st.tree_wg)
        for (cudaGraphExec_t& e : per_buffer)
            if (e) {
                cudaGraphExecDestroy(e);
                e = nullptr;
            }
    for (cudaGraphExec_t& e : st.bd_wg)
        if (e) {
            cudaGraphExecDestroy(e);
            e = nullptr;
        }
    for (cudaGraphExec_t& e : st.bctx_wg)
        if (e) {
            cudaGraphExecDestroy(e);
            e = nullptr;
        }
}

// What init_state made, on the current device (the arena frees itself).
void free_state(SessionState& st) {
    drop_graphs(st);
    if (st.stream) cudaStreamDestroy(st.stream);
    if (st.side) cudaStreamDestroy(st.side);
    if (st.fork) cudaEventDestroy(st.fork);
    if (st.join) cudaEventDestroy(st.join);
    if (st.far_host) cudaFreeHost(st.far_host);
}

namespace {

class Session final : public model::BatchSession {
public:
    explicit Session(Model& m) : m_(m), g_(m.g) {}
    ~Session() override {
        if (shape_windows_) basalt::log::info("basalt dense tree", "windows %lld, nodes %lld, branches %lld", shape_windows_, shape_nodes_, shape_branches_);
        st_.peer.reset();
        free_state(st_);
        if (done_) cudaEventDestroy(done_);
        if (d_hist_) cudaFree(d_hist_);
        if (h_picks_) cudaFreeHost(h_picks_);
    }

    bool init(std::string& err) {
        drafter_ = m_.o.drafter == Drafter::Mtp;
        block_ = m_.o.drafter == Drafter::Block;
        if (!init_state(m_, st_, err)) return false;
        if (m_.split && !split_session(m_, st_, err)) return false;
        if (cudaHostAlloc((void**) &h_picks_, kWindow * sizeof(int32_t), cudaHostAllocPortable) != cudaSuccess) {
            err = "out of page-locked memory";
            return false;
        }
        lp_scratch_.resize(1);
        return true;
    }

    int max_window() const override {
        return block_ || drafter_ ? std::clamp(m_.o.spec, 1, kWindow) : 1;
    }

    bool copy_drafts() const override { return max_window() > 1; }
    MtpHist* hist_out_ = nullptr;   // set by a batched settle: the drafter's history is collected here, not run

    // The block drafter's width for n drafts: its own block, or wider (up to the window) right after a window that kept
    // most of a block, so a run of accepted drafts can grow past the block; the policy reads each draft's confidence.
    int block_width(int n) const {
        if (m_.w.dflash.sel_u_scale) return m_.w.dflash.block;
        return wide_ ? std::clamp(n + 1, m_.w.dflash.block, kWindow) : m_.w.dflash.block;
    }

    // The drafter's chain after `anchor` (the token at `pos`): step 0 pairs main's last normed row (cell pos - 1) with
    // the anchor, each later step its own output with the draft before it; all on the stream, read by draft_end.
    Result draft_begin(int32_t anchor, int64_t pos, int n) override {
        n_draft_ = 0;
        // drafts need cells past the next window's: a pool too short for them leaves this window undrafted
        if (Result b = kv_back(std::min<int64_t>(pos + n + 1, m_.o.max_context)); !b.ok())
            return b.status == Status::Refused ? Result{} : b;
        if (block_) {
            // the GDN commit runs beside the drafter (which reads none of its rows); the stream waits for it after
            // the drafter's work, so whatever comes next sees the committed state
            struct Join {
                Session& s;
                ~Join() { s.join_commit(); }
            } join{*this};
            if (Result s = settle(pos, true); !s.ok()) return s;
            if (max_window() < 2) return {};
            std::string err;
            // a block's drafts cost about one pass at any count, so it offers all of them whatever was asked (a wide
            // block the whole window) and the policy picks the window from their chances
            n = wide_ ? max_window() - 1 : std::clamp(n, 1, max_window() - 1);
            int width = block_width(n);
            const int64_t room = m_.o.max_context - pos;
            if (room < m_.w.dflash.block) return {};   // near the context's end: fall back to plain decode
            if (width > room) width = (int) room;
            if (!block_draft(m_, st_, anchor, pos, width, err)) return fail(err);
            n_draft_ = std::min(width - 1, max_window() - 1);
            return {};
        }
        if (!drafter_) return {Status::NotImplemented, m_.o.arch + ": no drafter is loaded"};
        if (Result s = settle(pos); !s.ok()) return s;
        if (Result r = draft_chain(anchor, pos, n, st_.stream); !r.ok()) return r;
        // sessions drafting one at a time share the model's window scratch on their own streams: finish before the next begins
        if (cudaStreamSynchronize(st_.stream) != cudaSuccess) return fail(m_.o.arch + ": " + cudaGetErrorString(cudaGetLastError()));
        return {};
    }

    // The MTP chain of n drafts after `anchor` (the token at `pos`), queued on `s`.
    Result draft_chain(int32_t anchor, int64_t pos, int n, cudaStream_t s) {
        if (max_window() < 2 || pos < 1 || m_.o.max_context - pos <= 1) return {};
        if (st_.tail_cell != pos - 1) return fail(m_.o.arch + ": the drafter has no row before position " + std::to_string((long long) pos));
        n = (int) std::min<int64_t>(std::clamp(n, 1, max_window() - 1), m_.o.max_context - pos - 1);
        std::string err;
        cudaMemcpyAsync(st_.win_tok, &anchor, sizeof(int32_t), cudaMemcpyHostToDevice, s);
        const float* hid = st_.tail;
        const int32_t* tok = st_.win_tok;
        for (int k = 0; k < n; ++k) {
            float* out = st_.chain + (size_t) (k & 1) * g_.n_embd;
            float* lp = st_.lp + (size_t) k * kernels::kLogprobStride;
            if (!mtp_step(m_, st_, k, hid, tok, pos - 1 + k, out, lp, err, k == 0 ? st_.tail_pos3 : nullptr, s)) return fail(err);
            hid = out;
            tok = reinterpret_cast<const int32_t*>(lp + 2);
        }
        st_.tail_cell = -1;   // cell pos - 1 holds the right pair now
        n_draft_ = n;
        return {};
    }

    // Several sessions' MTP chains back to back on the first one's stream (they share the model's window scratch): each other
    // session's stream hands over what its chain reads, and waits for the chains before its draft_end reads its own.
    Result draft_batch_mtp(model::ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n, int count) {
        if (count <= 1 || m_.split) return ModelSession::draft_batch(peers, anchors, pos, n, count);
        std::vector<Session*> ss((size_t) count);
        for (int i = 0; i < count; ++i) {
            ss[(size_t) i] = dynamic_cast<Session*>(peers[i]);
            if (!ss[(size_t) i] || &ss[(size_t) i]->m_ != &m_) return ModelSession::draft_batch(peers, anchors, pos, n, count);
        }
        for (int i = 0; i < count; ++i)
            if (!ss[(size_t) i]->done_ && cudaEventCreateWithFlags(&ss[(size_t) i]->done_, cudaEventDisableTiming) != cudaSuccess)
                return fail(m_.o.arch + ": no event");
        // each session's settle (its commit), its drafter history collected; then every history as one batch on the first
        // session's stream, after every session's settle
        const cudaStream_t s0 = ss[0]->st_.stream;
        std::vector<MtpHist> hist((size_t) count);
        for (int i = 0; i < count; ++i) {
            ss[(size_t) i]->hist_out_ = &hist[(size_t) i];
            const Result r = ss[(size_t) i]->settle(pos[i]);
            ss[(size_t) i]->hist_out_ = nullptr;
            if (!r.ok()) return r;
            cudaEventRecord(ss[(size_t) i]->done_, ss[(size_t) i]->st_.stream);
            cudaStreamWaitEvent(s0, ss[(size_t) i]->done_, 0);
        }
        {
            std::vector<MtpHist> act;
            for (const MtpHist& h : hist)
                if (h.st) act.push_back(h);
            std::string err;
            for (size_t a = 0; a < act.size();) {   // passes of at most Model::rows rows and kWindowSegsMax segments
                size_t b = a;
                int rows = 0;
                while (b < act.size() && (int) (b - a) < kernels::kWindowSegsMax && rows + act[b].n + 1 <= m_.rows)
                    rows += act[b++].n + 1;
                if (b == a) ++b;
                if (!mtp_history_batch(m_, act.data() + a, (int) (b - a), s0, err)) return fail(err);
                a = b;
            }
            for (const MtpHist& h : act)   // the last kept row waits for the token after it
                cudaMemcpyAsync(h.st->tail, h.st->hid + (size_t) (h.n - 1) * g_.n_embd, (size_t) g_.n_embd * sizeof(float),
                                cudaMemcpyDeviceToDevice, s0);
        }
        // the chains step by step, every chain that goes on as one row of a batched drafter step (mtp_batch)
        std::vector<int> want((size_t) count, 0);
        int most = 0;
        for (int i = 0; i < count; ++i) {
            Session& se = *ss[(size_t) i];
            se.n_draft_ = 0;
            if (se.max_window() < 2 || pos[i] < 1 || m_.o.max_context - pos[i] <= 1) continue;
            if (se.st_.tail_cell != pos[i] - 1) return fail(m_.o.arch + ": the drafter has no row before position " + std::to_string((long long) pos[i]));
            want[(size_t) i] = (int) std::min<int64_t>(std::clamp(n[i], 1, se.max_window() - 1), m_.o.max_context - pos[i] - 1);
            if (Result b = se.kv_back(pos[i] + want[(size_t) i] + 1); !b.ok()) {   // a pool too short for drafts: none
                if (b.status != Status::Refused) return b;
                want[(size_t) i] = 0;
                continue;
            }
            cudaMemcpyAsync(se.st_.win_tok, &anchors[i], sizeof(int32_t), cudaMemcpyHostToDevice, s0);
            most = std::max(most, want[(size_t) i]);
        }
        std::vector<MtpRow> rows;
        std::string err;
        for (int k = 0; k < most; ++k) {
            rows.clear();
            for (int i = 0; i < count; ++i) {
                if (k >= want[(size_t) i]) continue;
                SessionState& st = ss[(size_t) i]->st_;
                const int H = g_.n_embd;
                MtpRow r;
                r.st = &st;
                r.hid = k == 0 ? st.tail : st.chain + (size_t) ((k - 1) & 1) * H;
                r.tok = k == 0 ? st.win_tok : reinterpret_cast<const int32_t*>(st.lp + (size_t) (k - 1) * kernels::kLogprobStride + 2);
                r.c0 = pos[i] - 1 + k;
                r.pos3 = k == 0 ? st.tail_pos3 : nullptr;
                r.out = st.chain + (size_t) (k & 1) * H;
                r.lp = st.lp + (size_t) k * kernels::kLogprobStride;
                rows.push_back(r);
            }
            for (size_t a = 0; a < rows.size(); a += (size_t) kernels::kWindowSegsMax) {
                const int chunk = (int) std::min<size_t>((size_t) kernels::kWindowSegsMax, rows.size() - a);
                if (!mtp_batch(m_, rows.data() + a, chunk, s0, err)) return fail(err);
            }
        }
        for (int i = 0; i < count; ++i)
            if (want[(size_t) i] > 0) {
                ss[(size_t) i]->st_.tail_cell = -1;   // cell pos - 1 holds the right pair now
                ss[(size_t) i]->n_draft_ = want[(size_t) i];
            }
        cudaEventRecord(ss[0]->done_, s0);
        for (int i = 1; i < count; ++i) cudaStreamWaitEvent(ss[(size_t) i]->st_.stream, ss[0]->done_, 0);
        return {};
    }

    // The block drafter for several sessions in passes of as many blocks as a batch window holds: each session is settled
    // on its own stream (m_.ws_done orders shared scratch uses on the GPU), the passes run on the first active session's
    // stream, and the others' streams wait for them before their draft_end reads.
    Result draft_batch(model::ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n,
                       int count) override {
        if (count <= 0) return {};
        if (count == 1) return peers[0]->draft_begin(anchors[0], pos[0], n[0]);
        if (drafter_) return draft_batch_mtp(peers, anchors, pos, n, count);
        if (!block_ || 2 * m_.w.dflash.block > m_.rows) return ModelSession::draft_batch(peers, anchors, pos, n, count);
        std::vector<Session*> ss((size_t) count);
        for (int i = 0; i < count; ++i) {
            ss[(size_t) i] = dynamic_cast<Session*>(peers[i]);
            if (!ss[(size_t) i] || &ss[(size_t) i]->m_ != &m_) return fail(m_.o.arch + ": a draft batch of sessions of another model");
            ss[(size_t) i]->n_draft_ = 0;
        }
        struct JoinAll {   // every settled session's commit joins before leaving, even on error
            const std::vector<Session*>& ss;
            ~JoinAll() {
                for (Session* s : ss) s->join_commit();
            }
        } join_all{ss};
        for (int i = 0; i < count; ++i)
            if (Result r = ss[(size_t) i]->settle(pos[i], true); !r.ok()) return r;   // its commit beside the rest
        if (max_window() < 2) return {};
        // a slot's next window shares the batch's rows: no more drafts than its share takes
        const int share = std::max(1, std::min(max_window(), m_.rows / count) - 1);
        std::vector<Session*> act_ss;
        std::vector<SessionState*> act_sts;
        std::vector<int32_t> act_anchors;
        std::vector<int64_t> act_pos;
        std::vector<int> act_width;
        act_ss.reserve((size_t) count);
        act_sts.reserve((size_t) count);
        act_anchors.reserve((size_t) count);
        act_pos.reserve((size_t) count);
        act_width.reserve((size_t) count);
        for (int i = 0; i < count; ++i) {
            const int64_t room = m_.o.max_context - pos[i];
            if (room < m_.w.dflash.block) continue;   // near the context's end: this slot skips drafting
            const int ni = std::clamp(n[i], 1, share);
            int w = ss[(size_t) i]->block_width(ni);
            if (w > room) w = (int) room;
            act_ss.push_back(ss[(size_t) i]);
            act_sts.push_back(&ss[(size_t) i]->st_);
            act_anchors.push_back(anchors[i]);
            act_pos.push_back(pos[i]);
            act_width.push_back(w);
        }
        if (act_ss.empty()) return {};
        if (!done_ && cudaEventCreateWithFlags(&done_, cudaEventDisableTiming) != cudaSuccess) return fail(m_.o.arch + ": no event");
        std::string err;
        const int n_act = (int) act_ss.size();
        const cudaStream_t s0 = act_sts[0]->stream;
        for (int i = 0; i < n_act;) {
            int k = 0, rows = 0;
            while (i + k < n_act && rows + act_width[(size_t) (i + k)] <= m_.rows) rows += act_width[(size_t) (i + k++)];
            if (!block_draft_batch(m_, act_sts.data() + i, act_anchors.data() + i, act_pos.data() + i, act_width.data() + i, k, err, s0)) {
                (void) cudaStreamSynchronize(s0);
                (void) cudaGetLastError();
                return fail(err);
            }
            i += k;
        }
        cudaEventRecord(done_, s0);
        for (int i = 1; i < n_act; ++i) cudaStreamWaitEvent(act_sts[(size_t) i]->stream, done_, 0);
        for (int i = 0; i < count; ++i)
            if (!ss[(size_t) i]->join_commit()) return fail(m_.o.arch + ": a layer split runs on at most 8 cards");
        for (int i = 0; i < n_act; ++i) act_ss[(size_t) i]->n_draft_ = std::min(share, act_width[(size_t) i] - 1);   // all the block's, as solo
        return {};
    }

    Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&) override {
        if (block_) {
            if (m_.w.dflash.sel_u_scale != nullptr && st_.dtree != nullptr && st_.dgreedy) {
                if (n_draft_ <= 0) {
                    n = 0;
                    has_tree_ = false;
                    return {};
                }
                if (cudaMemcpyAsync(&h_dtree_, st_.dtree, sizeof(kernels::DraftTree), cudaMemcpyDeviceToHost, st_.stream) != cudaSuccess ||
                    cudaStreamSynchronize(st_.stream) != cudaSuccess)
                    return fail(m_.o.arch + ": the UBTree drafter failed");
                if (h_dtree_.n_nodes < 2 || h_dtree_.n_nodes > kWindow)
                    return fail(m_.o.arch + ": invalid UBTree node count");
                if (h_dtree_.parent[0] != -1 || h_dtree_.depth[0] != 0)
                    return fail(m_.o.arch + ": invalid UBTree root");
                int leaf = 0;
                for (int t = 0; t < h_dtree_.n_nodes; ++t) {
                    const int pnode = h_dtree_.parent[t];
                    if (t > 0 && (pnode < 0 || pnode >= t || h_dtree_.depth[t] != h_dtree_.depth[pnode] + 1))
                        return fail(m_.o.arch + ": invalid UBTree ancestry");
                    if (h_dtree_.depth[t] > h_dtree_.depth[leaf]) leaf = t;
                }
                const int length = std::clamp(h_dtree_.depth[leaf] + 1, 1, kWindow);
                // Sparse alternatives do not pay for a tree pass when almost the whole proposal is one causal path.
                if (length < h_dtree_.n_nodes && length * 8 >= h_dtree_.n_nodes * 7) {
                    int32_t path[kWindow];
                    for (int t = length - 1, u = leaf; t >= 0; --t, u = h_dtree_.parent[u]) path[t] = h_dtree_.tokens[u];
                    h_dtree_.n_nodes = length;
                    for (int t = 0; t < length; ++t) {
                        h_dtree_.tokens[t] = path[t];
                        h_dtree_.parent[t] = t - 1;
                        h_dtree_.depth[t] = t;
                    }
                }
                n = std::min(h_dtree_.n_nodes - 1, max_n);
                for (int i = 0; i < n; ++i) {
                    ids[i] = h_dtree_.tokens[i + 1];
                    conf[i] = 2.0f;
                }
                has_tree_ = (n > 0);
                return {};
            }
            has_tree_ = false;
            n = std::min(n_draft_, max_n);
            if (n <= 0) {
                n = 0;
                return {};
            }
            if (cudaMemcpyAsync(ids, st_.dids, (size_t) n * sizeof(int32_t), cudaMemcpyDeviceToHost, st_.stream) != cudaSuccess ||
                cudaMemcpyAsync(conf, st_.dconf, (size_t) n * sizeof(float), cudaMemcpyDeviceToHost, st_.stream) != cudaSuccess ||
                cudaStreamSynchronize(st_.stream) != cudaSuccess)
                return fail(m_.o.arch + ": the block drafter failed");
            return {};
        }
        if (!drafter_) return {Status::NotImplemented, m_.o.arch + ": no drafter is loaded"};
        float h[kWindow * kernels::kLogprobStride];
        n = std::min(n_draft_, max_n);
        if (n <= 0) {
            n = 0;
            return {};
        }
        if (cudaMemcpyAsync(h, st_.lp, (size_t) n_draft_ * kernels::kLogprobStride * sizeof(float), cudaMemcpyDeviceToHost,
                            st_.stream) != cudaSuccess || cudaStreamSynchronize(st_.stream) != cudaSuccess)
            return fail(m_.o.arch + ": the drafter failed");
        for (int k = 0; k < n; ++k) {
            const float* r = h + (size_t) k * kernels::kLogprobStride;
            int32_t id;
            std::memcpy(&id, r + 2, sizeof id);
            ids[k] = id;
            conf[k] = std::exp(r[3]);
        }
        return {};
    }

    Result decode_window(const model::DecodeRequest& r) override {
        if (r.n_tokens < 1 || r.n_tokens > kWindow) return fail(m_.o.arch + ": a decode window of " + std::to_string(r.n_tokens) + " rows");
        if (r.pos + r.n_tokens > m_.o.max_context) return fail(m_.o.arch + ": the window passes the context");
        if (Result b = kv_back(r.pos + r.n_tokens); !b.ok()) return b;
        if (Result s = settle(r.pos); !s.ok()) return s;
        const int T = r.n_tokens;
        const bool use_tree = has_tree_ && r.tree_accepted != nullptr && T >= 2 && T <= h_dtree_.n_nodes && r.tokens[0] == h_dtree_.tokens[0];
        bool branch_tree = false;
        if (use_tree)
            for (int t = 1; t < T; ++t) branch_tree = branch_tree || h_dtree_.parent[t] != t - 1;
        if (use_tree && !core::diagnostics().draft_log.empty()) {
            ++shape_windows_;
            shape_nodes_ += T;
            for (int t = 1; t < T; ++t) shape_branches_ += h_dtree_.parent[t] != t - 1;
        }
        has_tree_ = false;
        int32_t pos3[kWindow * 3];
        for (int t = 0; t < T; ++t) {
            const int32_t p = (int32_t) (r.pos + (use_tree ? h_dtree_.depth[t] : t) + st_.rope_delta);
            pos3[t * 3] = pos3[t * 3 + 1] = pos3[t * 3 + 2] = p;
        }
        std::string err;
        model::DecodeRequest r_draw = r;
        std::vector<int32_t> tree_history;
        if (use_tree) {
            r_draw.drawn_drafts = false;
            if (r.history && r.history_len > 0) {
                const int h = r.history_len;
                tree_history.resize((size_t) T * h);
                std::copy_n(r.history, h, tree_history.data());
                for (int t = 1; t < T; ++t) {
                    const int32_t* parent = tree_history.data() + (size_t) h_dtree_.parent[t] * h;
                    int32_t* row = tree_history.data() + (size_t) t * h;
                    std::copy_n(parent + 1, h - 1, row);
                    row[h - 1] = h_dtree_.tokens[t];
                }
                r_draw.history = tree_history.data();
            }
        }
        if (!prepare_draw(r_draw, err)) return fail(err);
        if (use_tree) sampling_.row_offsets = st_.dtree->depth;
        if (drafter_) cudaMemcpyAsync(st_.win_tok, r.tokens, (size_t) T * sizeof(int32_t), cudaMemcpyHostToDevice, st_.stream);
        const bool check_tree = !use_tree && st_.dtree && T > 1 && core::exp_flag("dense-tree-check") > 0;
        kernels::DraftTree chain{};
        if (check_tree) {
            chain.n_nodes = T;
            for (int t = 0; t < T; ++t) {
                chain.tokens[t] = r.tokens[t];
                chain.parent[t] = t - 1;
                chain.depth[t] = t;
                chain.mask[t] = t == 31 ? ~0u : (1u << (t + 1)) - 1;
            }
            if (cudaMemcpyAsync(st_.dtree, &chain, sizeof(chain), cudaMemcpyHostToDevice, st_.stream) != cudaSuccess)
                return fail(m_.o.arch + ": copying the diagnostic tree failed");
        }
        // A tree whose every node extends its predecessor is the ordinary causal window.
        if (!forward_window(m_, st_, r.tokens, T, r.pos, pos3, err, branch_tree || check_tree ? st_.dtree : nullptr)) return fail(err);
        draw(T);
        const bool spec_tree = use_tree && !sampling_.greedy && sampling_.temperature > 0.0f &&
                               sampling_.draw_drafts && st_.dtree_out != nullptr;
        kernels::TreeVerifyOut h_tv{};
        if (spec_tree) {
            kernels::tree_verify_sample(st_.logits, (int) g_.n_vocab, T, st_.dtree, st_.picks,
                                        sampling_.temperature, sampling_.seed, sampling_.counter, st_.dtree_out, st_.stream);
            cudaMemcpyAsync(&h_tv, st_.dtree_out, sizeof(h_tv), cudaMemcpyDeviceToHost, st_.stream);
        }
        if (r.logits && !use_tree) cudaMemcpyAsync(r.logits, st_.logits + (size_t) (T - 1) * g_.n_vocab, (size_t) g_.n_vocab * 4,
                                      cudaMemcpyDeviceToHost, st_.stream);
        cudaMemcpyAsync(h_picks_, st_.picks, (size_t) T * sizeof(int32_t), cudaMemcpyDeviceToHost, st_.stream);
        if (core::window_sync::host_sync(st_.stream) != cudaSuccess) return fail(m_.o.arch + ": " + cudaGetErrorString(cudaGetLastError()));
        if (use_tree) {
            int path[kWindow];
            int32_t out_tok[kWindow];
            int L = 0;
            if (spec_tree) {
                L = std::clamp((int) h_tv.len, 1, T);
                for (int k = 0; k < L; ++k) {
                    path[k] = h_tv.path[k];
                    out_tok[k] = h_tv.tokens[k];
                }
            } else {
                int cur = 0;
                while (L < T) {
                    path[L] = cur;
                    const int32_t tok = h_picks_[cur];
                    out_tok[L] = tok;
                    ++L;
                    int child = -1;
                    for (int c = cur + 1; c < T; ++c) {
                        if (h_dtree_.parent[c] == cur && h_dtree_.tokens[c] == tok) {
                            child = c;
                            break;
                        }
                    }
                    if (child < 0) break;
                    cur = child;
                }
            }
            // Compact accepted tree path slots (path[k] -> k) for k = 1..L-1 so settle() commits cleanly.
            bool need_compact = false;
            for (int k = 1; k < L; ++k) need_compact = need_compact || (path[k] != k);
            if (need_compact) {
                const cudaStream_t s = st_.stream;
                const int H = g_.n_embd, C = g_.conv_channels(), HV = g_.gdn_v_heads;
                WindowScratch& b = m_.ws;
                kernels::TreePath tp{};
                tp.len = L;
                for (int k = 0; k < L; ++k) tp.idx[k] = path[k];
                kernels::compact_tree_rec(st_.dacc, H, b.rec_h, b.rec_qkv, b.rec_gate, b.rec_beta, m_.n_gdn, m_.rows, C, HV, tp, s);
                const uint64_t kv_row = (uint64_t) g_.n_kv * g_.head_dim;
                kernels::KvCompactPlan plan{};
                auto add_plane = [&](void* ptr, size_t st_b, size_t nb) {
                    if (plan.n_planes < kernels::KvCompactPlan::kMaxPlanes) {
                        const int idx = plan.n_planes++;
                        plan.ptr[idx] = (uint8_t*) ptr;
                        plan.stride[idx] = st_b;
                        plan.bytes[idx] = (uint32_t) nb;
                    }
                };
                for (int ai = 0; ai < m_.n_attn; ++ai) {
                    if (m_.o.kv_quantized()) {
                        const kernels::KvInt8& q8 = st_.kq[(size_t) ai];
                        const size_t cs = q8.cs;
                        if (q8.k8v5) {
                            const size_t kb = kernels::kv8_key_bytes(kv_row), vb = kernels::kv8_value_bytes(kv_row);
                            add_plane(q8.k, cs ? cs : kb, kb);
                            add_plane(q8.v, cs ? cs : vb, vb);
                        } else {
                            const size_t cb = kernels::kv_code_bytes(kv_row, q8.fp4);
                            const size_t sb = kernels::kv_scale_bytes(kv_row, q8.fp4);
                            add_plane(q8.k, cs ? cs : cb, cb);
                            add_plane(q8.v, cs ? cs : cb, cb);
                            add_plane(q8.ks, cs ? cs : sb, sb);
                            add_plane(q8.vs, cs ? cs : sb, sb);
                        }
                    } else {
                        const size_t rb = (size_t) kv_row * 2;
                        const size_t st_b = st_.pooled.stride() ? st_.pooled.stride() : rb;
                        add_plane(st_.kc[(size_t) ai], st_b, rb);
                        add_plane(st_.vc[(size_t) ai], st_b, rb);
                    }
                }
                kernels::compact_tree_kv(plan, r.pos, tp, s);
            }
            pend_pos_ = r.pos;
            pend_T_ = L;
            for (int k = 0; k < L; ++k) output_row_[k] = path[k];
            if (r.logits && (cudaMemcpyAsync(r.logits, st_.logits + (size_t) path[L - 1] * g_.n_vocab,
                                              (size_t) g_.n_vocab * sizeof(float), cudaMemcpyDeviceToHost, st_.stream) != cudaSuccess ||
                             cudaStreamSynchronize(st_.stream) != cudaSuccess))
                return fail(m_.o.arch + ": the accepted tree logits copy failed");
            *r.tree_accepted = L - 1;
            if (r.row_tokens) std::copy(out_tok, out_tok + L, r.row_tokens);
            if (r.next_token) *r.next_token = out_tok[L - 1];
            return {};
        }
        pend_pos_ = r.pos;
        pend_T_ = T;
        if (r.row_tokens) std::copy(h_picks_, h_picks_ + T, r.row_tokens);
        if (r.next_token) *r.next_token = h_picks_[T - 1];
        return {};
    }

    int batch_rows() const override { return m_.rows; }
    // the dense stack's products are compute-bound past a few rows: from kOneRowSlots slots a round takes one row a slot
    // (no drafts, and a one-row window writes its state in place, so no state commit either)
    int round_rows(int slots) const override {
        if (g_.moe_experts == 0) return slots >= kOneRowSlots ? slots : kRoundRows;
        return std::min(m_.rows, std::max(kRoundRows, 2 * slots));   // past 32 slots two rows a slot (a draft each)
    }

protected:
    // ---- several sessions' windows as one batch, on model/batch_driver.hpp: each session is settled (its commit on its side
    // stream, all of them side by side) and its draw prepared as decode_window does, the rows run together on the first
    // session's stream, each session draws from its own logits

    const char* batch_name() const override { return m_.o.arch.c_str(); }
    bool batch_ready() const override { return max_window() <= kernels::kDecMaxT; }
    int64_t batch_context() const override { return m_.o.max_context; }
    model::BatchShared& batch_shared() override { return m_.batch; }
    cudaStream_t batch_stream() const override { return st_.stream; }
    // a layer split's forward runs its two cards' graphs itself (forward_batch)
    bool batch_captured() const override { return !m_.split; }
    bool batch_key_per_seg() const override { return false; }
    bool batch_key_sessions() const override { return false; }

    bool batch_reserve(const model::DecodeRequest& r, std::string& err) override {
        if (r.n_tokens < 1 || r.n_tokens > kWindow) {
            err = "a decode window of " + std::to_string(r.n_tokens) + " rows";
            return false;
        }
        if (Result b = kv_back(r.pos + r.n_tokens); !b.ok()) {
            err = b.message;
            return false;
        }
        if (Result s = settle(r.pos, true); !s.ok()) {
            err = s.message;
            return false;
        }
        if (!join_commit()) {
            err = m_.o.arch + ": a layer split runs on at most 8 cards";
            return false;
        }
        for (const SessionState* p = st_.peer.get(); p != nullptr; p = p->peer.get())
            if (core::window_sync::host_sync(p->stream) != cudaSuccess) {
            err = cudaGetErrorString(cudaGetLastError());
            return false;
        }
        batch_use_tree_ = has_tree_ && r.tree_accepted != nullptr && r.n_tokens >= 2 &&
                          r.n_tokens <= h_dtree_.n_nodes && r.tokens[0] == h_dtree_.tokens[0];
        has_tree_ = false;
        model::DecodeRequest r_draw = r;
        if (batch_use_tree_) r_draw.drawn_drafts = false;
        if (!prepare_draw(r_draw, err)) return false;
        if (batch_use_tree_) sampling_.row_offsets = st_.dtree->depth;
        return true;
    }

    static BatchSeg seg_of(const model::BatchView& v, int i) {
        Session& se = *static_cast<Session*>(v.ss[i]);
        return {&se.st_, v.w.segs[(size_t) i].rows, v.w.segs[(size_t) i].pos0,
                se.batch_use_tree_ ? se.st_.dtree : nullptr};
    }

    // every row's token and rope position (its session's offset), the drafter's window tokens
    void batch_pack(const model::BatchView& v, std::vector<BatchSeg>& segs, std::vector<int32_t>& pos3) const {
        segs.resize((size_t) v.n);
        pos3.clear();
        for (int i = 0; i < v.n; ++i) {
            const Session& se = *static_cast<const Session*>(v.ss[i]);
            segs[(size_t) i] = seg_of(v, i);
            const SessionState& st = *segs[(size_t) i].st;
            for (int t = 0; t < segs[(size_t) i].T; ++t) {
                const int32_t p = (int32_t) (segs[(size_t) i].pos + (se.batch_use_tree_ ? se.h_dtree_.depth[t] : t) + st.rope_delta);
                pos3.insert(pos3.end(), {p, p, p});
            }
        }
    }

    bool batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key& key, std::string& err) override {
        if (v.n < 1 || v.n > kernels::kWindowSegsMax) {
            err = "dense batch window of " + std::to_string(v.n) + " segments exceeds kWindowSegsMax (" +
                  std::to_string(kernels::kWindowSegsMax) + ")";
            return false;
        }
        for (int i = 0; i < v.n; ++i) {
            Session& se = *static_cast<Session*>(v.ss[i]);
            if (se.drafter_)
                cudaMemcpyAsync(se.st_.win_tok, v.reqs[i].tokens, (size_t) v.reqs[i].n_tokens * sizeof(int32_t), cudaMemcpyHostToDevice, v.stream);
        }
        if (m_.split) return true;   // forward_batch stages both cards
        std::vector<BatchSeg> segs;
        std::vector<int32_t> pos3;
        batch_pack(v, segs, pos3);
        stage_batch(m_, segs.data(), v.n, v.w.tokens.data(), pos3.data());
        key = batch_graph_key(m_, segs.data(), v.n);
        return true;
    }

    bool batch_forward(const model::BatchView& v, std::string& err) override {
        std::vector<BatchSeg> segs;
        std::vector<int32_t> pos3;
        batch_pack(v, segs, pos3);
        if (m_.split) return forward_batch(m_, segs.data(), v.n, v.w.tokens.data(), pos3.data(), err);
        batch_body(m_, segs.data(), v.n);
        return true;
    }

    void batch_take(const model::BatchView& v, int i) override {
        const model::DecodeRequest& r = v.reqs[i];
        const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
        const WindowScratch& b = m_.ws;
        const size_t row = (size_t) sg.row0, T = (size_t) sg.rows, H = (size_t) g_.n_embd;
        if (m_.o.drafter == Drafter::Block)
            cudaMemcpyAsync(st_.dacc, b.dacc + row * H, T * H * sizeof(float), cudaMemcpyDeviceToDevice, v.stream);
        if (st_.hid)
            cudaMemcpyAsync(st_.hid, b.xn + row * H, T * H * sizeof(float), cudaMemcpyDeviceToDevice, v.stream);
        cudaMemcpyAsync(st_.logits, b.hl + row * g_.n_vocab, T * g_.n_vocab * sizeof(float), cudaMemcpyDeviceToDevice, v.stream);
        pend_pos_ = r.pos;
        pend_T_ = r.n_tokens;
        if (r.logits) cudaMemcpyAsync(r.logits, st_.logits + (size_t) (r.n_tokens - 1) * g_.n_vocab, (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost, v.stream);
    }

    const int32_t* batch_draw(const model::BatchView& v, int i, std::string& err) override {
        const model::DecodeRequest& r = v.reqs[i];
        const int T = r.n_tokens;
        draw(T, v.stream);
        cudaMemcpyAsync(h_picks_, st_.picks, (size_t) T * sizeof(int32_t), cudaMemcpyDeviceToHost, v.stream);
        if (batch_use_tree_) {
            batch_use_tree_ = false;
            if (cudaStreamSynchronize(v.stream) != cudaSuccess) {
                err = m_.o.arch + ": " + cudaGetErrorString(cudaGetLastError());
                return nullptr;
            }
            int path[kWindow];
            int32_t out_tok[kWindow];
            int cur = 0, L = 0;
            while (L < T) {
                path[L] = cur;
                const int32_t tok = h_picks_[cur];
                out_tok[L] = tok;
                ++L;
                int child = -1;
                for (int c = cur + 1; c < T; ++c) {
                    if (h_dtree_.parent[c] == cur && h_dtree_.tokens[c] == tok) {
                        child = c;
                        break;
                    }
                }
                if (child < 0) break;
                cur = child;
            }
            bool need_compact = false;
            for (int k = 1; k < L; ++k) need_compact = need_compact || (path[k] != k);
            if (need_compact) {
                const int H = g_.n_embd, C = g_.conv_channels(), HV = g_.gdn_v_heads;
                WindowScratch& b = m_.ws;
                kernels::TreePath tp{};
                tp.len = L;
                for (int k = 0; k < L; ++k) tp.idx[k] = path[k];
                const size_t r0c = (size_t) st_.rec_row * C, r0v = (size_t) st_.rec_row * HV;
                kernels::compact_tree_rec(st_.dacc, H, b.rec_h + r0c, b.rec_qkv + r0c, b.rec_gate + r0v,
                                          b.rec_beta + r0v, m_.n_gdn, m_.rows, C, HV, tp, v.stream);
                const uint64_t kv_row = (uint64_t) g_.n_kv * g_.head_dim;
                kernels::KvCompactPlan plan{};
                auto add_plane = [&](void* ptr, size_t st_b, size_t nb) {
                    if (plan.n_planes < kernels::KvCompactPlan::kMaxPlanes) {
                        const int idx = plan.n_planes++;
                        plan.ptr[idx] = (uint8_t*) ptr;
                        plan.stride[idx] = st_b;
                        plan.bytes[idx] = (uint32_t) nb;
                    }
                };
                for (int ai = 0; ai < m_.n_attn; ++ai) {
                    if (m_.o.kv_quantized()) {
                        const kernels::KvInt8& q8 = st_.kq[(size_t) ai];
                        const size_t cs = q8.cs;
                        if (q8.k8v5) {
                            const size_t kb = kernels::kv8_key_bytes(kv_row), vb = kernels::kv8_value_bytes(kv_row);
                            add_plane(q8.k, cs ? cs : kb, kb);
                            add_plane(q8.v, cs ? cs : vb, vb);
                        } else {
                            const size_t cb = kernels::kv_code_bytes(kv_row, q8.fp4);
                            const size_t sb = kernels::kv_scale_bytes(kv_row, q8.fp4);
                            add_plane(q8.k, cs ? cs : cb, cb);
                            add_plane(q8.v, cs ? cs : cb, cb);
                            add_plane(q8.ks, cs ? cs : sb, sb);
                            add_plane(q8.vs, cs ? cs : sb, sb);
                        }
                    } else {
                        const size_t rb = (size_t) kv_row * 2;
                        const size_t st_b = st_.pooled.stride() ? st_.pooled.stride() : rb;
                        add_plane(st_.kc[(size_t) ai], st_b, rb);
                        add_plane(st_.vc[(size_t) ai], st_b, rb);
                    }
                }
                kernels::compact_tree_kv(plan, r.pos, tp, v.stream);
            }
            pend_T_ = L;
            for (int k = 0; k < L; ++k) output_row_[k] = path[k];
            if (r.tree_accepted) *r.tree_accepted = L - 1;
            std::copy(out_tok, out_tok + L, h_picks_);
            return h_picks_;
        }
        return h_picks_ + (T - v.head[i]);   // the driver reads the window's last head[i] rows
    }

public:
    int prefill_window_rows() const override { return m_.split || m_.prompt_split ? 0 : kChunk; }

    Result prefill_chunk(const model::PrefillRequest& r) override {
        if (r.n_tokens == 0) return {};
        const core::OnDevice on(m_.dev);   // the read may run on a worker thread (beside other sessions' windows)
        if (Result b = kv_back(r.pos + r.n_tokens); !b.ok()) return b;
        if (r.n_tokens < 0 || r.pos < 0 || r.pos + r.n_tokens > m_.o.max_context) return fail(m_.o.arch + ": the prompt passes the context");
        if (Result s = settle(r.pos); !s.ok()) return s;
        if (m_.split && !drafter_) {   // the layer split: the chunks pipelined over the two cards
            std::string err;
            if (!split_read(m_, st_, r.tokens, r.n_tokens, r.pos, r.progress, r.stop, err)) return fail(err);
            return {};
        }
        if (m_.prompt_split) {   // a long prompt across the cards (the prompt split)
            std::string err;
            if (prompt_split_read(*m_.prompt_split, m_, st_, r.tokens, r.n_tokens, r.pos, r.progress, r.stop, err)) return {};
            if (!err.empty()) return fail(err);
        }
        // the chunks run on the model's prompt stream (the lowest priority: decode windows of other sessions may run beside
        // them), after whatever the session queued; the session's own stream waits for them
        const cudaStream_t ps = m_.pre_stream;
        cudaEventRecord(m_.pre_in, st_.stream);
        cudaStreamWaitEvent(ps, m_.pre_in, 0);
        struct OnPrompt {
            SessionState& st;
            Model& m;
            cudaStream_t own, ps;
            ~OnPrompt() {
                cudaEventRecord(m.pre_out, ps);
                cudaStreamWaitEvent(own, m.pre_out, 0);
                st.stream = own;
            }
        } on_prompt{st_, m_, st_.stream, ps};
        st_.stream = ps;
        std::vector<int32_t> pos3;
        if (std::string e; !m_.ensure_chunk(e)) return fail(e);   // sets m_.chunk
        for (int at = 0; at < r.n_tokens;) {
            // the canonical chunk grid: a chunk ends at the next multiple of the chunk of the absolute position, or at the end of
            // the read, so a prompt's chunks are the same however its reads are cut (a resumed read, a batch admission's)
            const int64_t p = r.pos + at;
            const int n = (int) std::min<int64_t>(m_.chunk - p % m_.chunk, r.n_tokens - at);
            pos3.resize((size_t) n * 3);
            for (int t = 0; t < n; ++t) pos3[(size_t) t * 3] = pos3[(size_t) t * 3 + 1] = pos3[(size_t) t * 3 + 2] = (int32_t) (p + t + st_.rope_delta);
            std::string err;
            if (!forward_chunk(m_, st_, r.tokens + at, nullptr, n, p, pos3.data(), err, r.beside)) return fail(err);
            if (cudaStreamSynchronize(st_.stream) != cudaSuccess) return fail(m_.o.arch + ": " + cudaGetErrorString(cudaGetLastError()));
            at += n;
            if (r.progress) r.progress(at);
            if (at < r.n_tokens && r.stop && r.stop()) break;
        }
        return {};
    }

    bool reads_patches() const override { return m_.encoder != nullptr; }

    Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::ImageGrid& grid) override {
        if (!m_.encoder) return {Status::NotImplemented, m_.o.arch + ": started without --vision"};
        vision::Image img;
        std::string err;
        if (!vision::decode_image(data, bytes, img, err)) return fail(err);
        const vision::Geometry geo;
        const vision::Size sz = vision::fit_size(img.w, img.h, geo);
        std::vector<float> planar, patches;
        vision::normalize_planar(vision::to_canvas(img, sz), planar);
        vision::patchify(planar, sz, geo, patches);
        if (Result r = encode_patches(patches, sz.w, sz.h, rows); !r.ok()) return r;
        n_rows = (int) (rows.size() / (size_t) g_.n_embd);
        grid = {sz.w / (geo.patch * geo.merge), sz.h / (geo.patch * geo.merge)};
        return {};
    }

    Result encode_patches(const std::vector<float>& patches, int w, int h, std::vector<float>& rows) override {
        if (!m_.encoder) return {Status::NotImplemented, m_.o.arch + ": started without --vision"};
        std::string err;
        if (!m_.vision_attach((w / 16) * (h / 16) / 4, err)) return fail(err);
        if (!m_.encoder->encode(patches, vision::Size{w, h}, rows)) return fail("the vision encoder failed: " + m_.encoder->last_error());
        return {};
    }

    void images_done() override { m_.vision_detach(); }

    Result prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid image_grid) override {
        if (n_rows == 0) return {};
        if (n_rows < 0 || pos < 0 || pos + n_rows > m_.o.max_context) return fail(m_.o.arch + ": the image passes the context");
        if (Result b = kv_back(pos + n_rows); !b.ok()) return b;
        if (Result s = settle(pos); !s.ok()) return s;
        // one grid of merged rows: row j at (t, h, w) = (p, p + j / nx, p + j % nx), the text after it at p + max(nx, ny)
        const int64_t p = pos + st_.rope_delta;
        const int nx = image_grid.nx > 0 ? image_grid.nx : 0, ny = image_grid.ny > 0 ? image_grid.ny : 0;
        const bool grid = nx > 0 && ny > 0 && (int64_t) nx * ny == n_rows;
        std::vector<int32_t> pos3;
        if (std::string e; !m_.ensure_chunk(e)) return fail(e);   // sets m_.chunk
        for (int at = 0; at < n_rows;) {
            const int n = std::min(m_.chunk, n_rows - at);
            pos3.resize((size_t) n * 3);
            for (int t = 0; t < n; ++t) {
                const int j = at + t;
                pos3[(size_t) t * 3] = (int32_t) (grid ? p : p + j);
                pos3[(size_t) t * 3 + 1] = (int32_t) (grid ? p + j / nx : p + j);
                pos3[(size_t) t * 3 + 2] = (int32_t) (grid ? p + j % nx : p + j);
            }
            std::string err;
            if (!forward_chunk(m_, st_, nullptr, rows + (size_t) at * g_.n_embd, n, pos + at, pos3.data(), err)) return fail(err);
            if (cudaStreamSynchronize(st_.stream) != cudaSuccess) return fail(m_.o.arch + ": " + cudaGetErrorString(cudaGetLastError()));
            at += n;
        }
        if (grid) st_.rope_delta += std::max(nx, ny) - n_rows;
        return {};
    }

    // The running state for the shared checkpoint transfer: the head {rope_delta, pos, tail_cell, valid} on the host,
    // then the regions the engine moves itself: the GDN state, the drafter's waiting row, and the block drafter's
    // context rings per layer (K, V) whole as they lie. A ring holds cell c at slot c % capacity, so a restore at the
    // same position finds every cell where it was; `valid` says how many cells below the position are this
    // conversation's.
    static constexpr size_t kHeadBytes = 4 * sizeof(int64_t);
    size_t block_ring_bytes() const { return (size_t) st_.dctx_cap * m_.w.dflash.n_kv * m_.w.dflash.head_dim * sizeof(uint16_t); }
    size_t running_bytes() const override {
        size_t ng = (size_t) m_.n_gdn;
        for (const Model* c = m_.split_model; c != nullptr; c = c->split_model) ng += (size_t) c->n_gdn;
        return kHeadBytes + ng * st_.gdn_floats * 4 + (drafter_ ? (size_t) g_.n_embd * 4 : 0) +
               (block_ ? st_.dk.size() * 2 * block_ring_bytes() : 0);
    }

    Result running_state(int64_t pos, bool save, core::RunningState& s) override {
        if (save) {
            if (Result r = settle(pos); !r.ok()) return r;
            const int64_t W = block_ ? std::min<int64_t>(m_.w.dflash.window, st_.dctx_cap) : 0;
            const int64_t valid = std::clamp<int64_t>(pos - st_.dctx_from, 0, std::min<int64_t>(W, pos));
            const int64_t head[4] = {st_.rope_delta, pos, st_.tail_cell, valid};
            s.head.assign((const uint8_t*) head, (const uint8_t*) head + sizeof head);
        } else {
            s.head.assign(kHeadBytes, 0);
        }
        s.regions.clear();
        if (const size_t n = (size_t) m_.n_gdn * st_.gdn_floats * 4) s.regions.push_back({st_.gdn, n});
        if (drafter_) s.regions.push_back({st_.tail, (size_t) g_.n_embd * 4});
        if (block_)
            for (size_t l = 0; l < st_.dk.size(); ++l) {
                s.regions.push_back({st_.dk[l], block_ring_bytes()});
                s.regions.push_back({st_.dv[l], block_ring_bytes()});
            }
        s.stream = st_.stream;
        s.peer_regions.clear();
        s.further.clear();
        bool first_later = true;
        if (!each_later_card([&](Model& card, SessionState& ss, int dev) {
            if (card.n_gdn == 0) return;
            const core::DeviceRegion region{ss.gdn, (size_t) card.n_gdn * ss.gdn_floats * 4};
            if (first_later) {
                s.peer_regions.push_back(region);
                s.peer_stream = ss.stream;
                s.peer_device = dev;
                first_later = false;
                return;
            }
            core::RunningState::LaterCard later;
            later.regions.push_back(region);
            later.stream = ss.stream;
            later.device = dev;
            s.further.push_back(std::move(later));
        })) return fail(m_.o.arch + ": a layer split runs on at most 8 cards");
        return {};
    }

    Result running_restored(int64_t pos, const uint8_t* head) override {
        pend_T_ = 0;
        int64_t h[4];
        std::memcpy(h, head, sizeof h);
        const int64_t W = block_ ? std::min<int64_t>(m_.w.dflash.window, st_.dctx_cap) : 0;
        if (h[1] != pos || h[3] < 0 || h[3] > W || h[3] > pos) {
            st_.dctx_from = pos;   // the block drafter's cells are not this conversation's
            return fail("restoring the state failed: its head does not match the position");
        }
        st_.rope_delta = h[0];
        st_.tail_cell = h[2];
        st_.tail_pos3[0] = st_.tail_pos3[1] = st_.tail_pos3[2] = (int32_t) (st_.tail_cell + st_.rope_delta);
        st_.dctx_from = pos - h[3];
        return {};
    }

    // No cache to lend: all it holds is state the driver moves to host memory. Both cards' work is finished first.
    Result set_low_memory(bool, int64_t&) override {
        if (!sync_chain(st_)) return fail(m_.o.arch + ": " + cudaGetErrorString(cudaGetLastError()));
        return {};
    }

    // a layer's cells: fp16 K and V (format 1), or int8 codes with fp16 scales per 64 values (format 2); the MTP
    // drafter's own layer is fp16 and comes last
    size_t row_bytes(bool int8) const { return (size_t) g_.n_kv * g_.head_dim * (int8 ? 1 : 2); }
    // a quantized cache's K bytes per position, and how many code bytes one scale byte covers (int8: 32, NVFP4: 8)
    size_t q_row() const {
        const size_t values = (size_t) g_.n_kv * g_.head_dim;
        return m_.o.kv_k8v5 ? kernels::kv8_key_bytes(values) : kernels::kv_code_bytes(values, m_.o.kv_fp4);
    }
    // K8V5's V blocks are not the same size as its K blocks; every other format's V row matches its K row
    size_t v_row() const {
        return m_.o.kv_k8v5 ? kernels::kv8_value_bytes((size_t) g_.n_kv * g_.head_dim) : q_row();
    }
    size_t q_per_scale() const { return m_.o.kv_fp4 ? 8 : 32; }
    // the format a parked conversation's layer records: fp16 1, int8 2, NVFP4 3, K8V5 4
    int q_format() const { return m_.o.kv_k8v5 ? 4 : m_.o.kv_fp4 ? 3 : 2; }
    // the conversation's attention layers: the main card's, then the second card's (a layer split); kv_state maps i to its
    // card's state and its index there
    size_t kv_layers() const {
        size_t n = st_.kc.size();
        for (const SessionState* p = st_.peer.get(); p != nullptr; p = p->peer.get()) n += p->kc.size();
        return n;
    }
    const SessionState& kv_state(size_t& i) const {
        const SessionState* s = &st_;
        while (s->peer && i >= s->kc.size()) {
            i -= s->kc.size();
            s = s->peer.get();
        }
        return *s;
    }
    // ---- the KV pool (model/adapter.hpp, core/pooled_kv.hpp): the caches' first `positions` cells backed from the model's pool
    Result kv_back(int64_t positions) override {
        if (st_.pooled.empty()) return {};
        const core::OnDevice on(m_.dev);
        bool refused = false;
        std::string err;
        // new pages are cleared on the model's clear stream (the greatest priority, nothing queued on it)
        if (st_.pooled.back(std::min<int64_t>(positions, m_.o.max_context), m_.kv_pool, m_.clear_stream, refused, err)) return {};
        return {refused ? Status::Refused : Status::Error, m_.o.arch + ": " + err};
    }
    // a slot that holds nothing gives back its own buffers and its window graphs (their memory is counted in the pool's)
    void kv_trim(int64_t positions) override {
        const core::OnDevice on(m_.dev);
        if (positions <= 0 && !st_.pooled.empty()) {
            if (!sync_chain(st_)) return;
            drop_graphs(st_);
        }
        st_.pooled.trim(positions, m_.kv_pool);
    }
    uint64_t kv_floor_bytes(int, int64_t positions) const override { return st_.pooled.pages_growth(positions); }
    std::string kv_pool_line() const override {
        if (st_.pooled.empty()) return {};
        char line[200];
        std::snprintf(line, sizeof line, "KV pool %.0f of %.0f MiB free, this slot backs %lld positions (%.0f MiB)",
                      (double) m_.kv_pool.pool.free() / 1048576.0, (double) m_.kv_pool.pool.budget() / 1048576.0,
                      (long long) st_.pooled.backed(), (double) st_.pooled.backing() / 1048576.0);
        return line;
    }
    int64_t kv_bytes() const override { return st_.pooled.empty() ? -1 : (int64_t) st_.pooled.backing(); }

    size_t cells_bytes(int64_t positions) const override {
        const size_t main = m_.o.kv_k8v5 ? q_row() + v_row()
                          : m_.o.kv_int8 ? 2 * (q_row() + q_row() / q_per_scale())
                                         : 2 * row_bytes(false);
        return (size_t) positions * (kv_layers() * main + (drafter_ ? 2 * row_bytes(false) : 0));
    }

    Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) override {
        if (positions < 0 || positions > m_.o.max_context) return fail(m_.o.arch + ": invalid cell count");
        if (!sync_chain(st_)) return fail(m_.o.arch + ": " + cudaGetErrorString(cudaGetLastError()));
        kv.clear();
        // a layer's array: its first `split` bytes on the card (`dev`, cells cs_now apart), the rest streamed (`far`, host memory)
        int64_t cs_now = 0;
        const auto down = [&](const void* dev, const void* far_buf, size_t split, core::ConversationBuffer& to, size_t bytes, size_t row) {
            to.resize_for_overwrite(bytes);
            return to.visit(0, to.size(), [&](uint8_t* p, size_t n, size_t at) {
                const size_t a = at < split ? std::min(n, split - at) : 0;
                return (a == 0 || core::cells_copy(p, (uint8_t*) dev, at, a, row, cs_now, true)) &&
                       (a == n || basalt::core::device_copy(p + a, (const uint8_t*) far_buf + (at + a - split), n - a, cudaMemcpyDefault) == cudaSuccess);
            });
        };
        for (size_t i = 0; i < kv_layers() + (drafter_ ? 1 : 0); ++i) {
            const bool mtp = i == kv_layers();
            size_t j = i;
            const SessionState& ls = mtp ? st_ : kv_state(j);
            const core::OnDevice on(ls.dev);
            cs_now = ls.pooled.stride();
            const bool quant = !mtp && m_.o.kv_quantized();
            const bool k5 = !mtp && m_.o.kv_k8v5;
            core::ConversationKv k;
            k.format = quant ? (k5 ? 4 : q_format()) : 1;
            k.cells = positions;
            k.heads = g_.n_kv;
            k.head_dim = g_.head_dim;
            k.page_size = 1;
            const size_t rows = (size_t) positions * (quant ? q_row() : row_bytes(false));
            const size_t vrows = (size_t) positions * (quant ? v_row() : row_bytes(false));
            const size_t row_one = quant ? q_row() : row_bytes(false);
            const kernels::KvFar f = mtp ? kernels::KvFar{} : ls.far_kv[j];
            const size_t split = (size_t) std::min<int64_t>(f.at, positions) * row_one;
            const size_t vsplit = (size_t) std::min<int64_t>(f.at, positions) * (quant ? v_row() : row_bytes(false));
            bool ok;
            if (quant) {
                const kernels::KvInt8& q = ls.kq[j];
                ok = down(q.k, f.q8.k, split, k.k, rows, q_row()) && down(q.v, f.q8.v, vsplit, k.v, vrows, v_row());
                if (ok && !k5)
                    ok = down(q.ks, f.q8.ks, split / q_per_scale(), k.k_scale, rows / q_per_scale(), q_row() / q_per_scale()) &&
                         down(q.vs, f.q8.vs, split / q_per_scale(), k.v_scale, rows / q_per_scale(), q_row() / q_per_scale());
            } else {
                ok = down(mtp ? st_.mtp_kc : ls.kc[j], f.k, split, k.k, rows, row_bytes(false)) &&
                     down(mtp ? st_.mtp_vc : ls.vc[j], f.v, split, k.v, rows, row_bytes(false));
            }
            if (!ok) return fail("reading the KV cells back failed");
            kv.push_back(std::move(k));
        }
        return {};
    }

    Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) override {
        if (!sync_chain(st_)) return fail(m_.o.arch + ": " + cudaGetErrorString(cudaGetLastError()));
        if (kv.size() != kv_layers() + (drafter_ ? 1 : 0)) return fail(m_.o.arch + ": a parked conversation has other caches");
        if (positions < 0 || positions > m_.o.max_context) return fail(m_.o.arch + ": a parked conversation is longer than the context");
        if (Result b = kv_back(positions); !b.ok()) return b;
        int64_t cs_now = 0;
        const auto up = [&](void* dev, void* far_buf, size_t split, const core::ConversationBuffer& from, size_t bytes, size_t row) {
            return from.size() >= bytes && from.visit(0, bytes, [&](const uint8_t* p, size_t n, size_t at) {
                const size_t a = at < split ? std::min(n, split - at) : 0;
                return (a == 0 || core::cells_copy(const_cast<uint8_t*>(p), (uint8_t*) dev, at, a, row, cs_now, false)) &&
                       (a == n || basalt::core::device_copy((uint8_t*) far_buf + (at + a - split), p + a, n - a, cudaMemcpyDefault) == cudaSuccess);
            });
        };
        for (size_t i = 0; i < kv.size(); ++i) {
            const bool mtp = i == kv_layers();
            size_t j = i;
            const SessionState& ls = mtp ? st_ : kv_state(j);
            const core::OnDevice on(ls.dev);
            cs_now = ls.pooled.stride();
            const bool quant = !mtp && m_.o.kv_quantized();
            const bool k5 = !mtp && m_.o.kv_k8v5;
            const core::ConversationKv& k = kv[i];
            if (k.format != (quant ? (k5 ? 4 : q_format()) : 1) || k.heads != g_.n_kv || k.head_dim != g_.head_dim)
                return fail(m_.o.arch + ": a parked conversation has other caches");
            const size_t rows = (size_t) positions * (quant ? q_row() : row_bytes(false));
            const size_t vrows = (size_t) positions * (quant ? v_row() : row_bytes(false));
            const size_t row_one = quant ? q_row() : row_bytes(false);
            const kernels::KvFar f = mtp ? kernels::KvFar{} : ls.far_kv[j];
            const size_t split = (size_t) std::min<int64_t>(f.at, positions) * row_one;
            const size_t vsplit = (size_t) std::min<int64_t>(f.at, positions) * (quant ? v_row() : row_bytes(false));
            bool ok;
            if (quant) {
                const kernels::KvInt8& q = ls.kq[j];
                ok = up(q.k, f.q8.k, split, k.k, rows, q_row()) && up(q.v, f.q8.v, vsplit, k.v, vrows, v_row());
                if (ok && !k5)
                    ok = up(q.ks, f.q8.ks, split / q_per_scale(), k.k_scale, rows / q_per_scale(), q_row() / q_per_scale()) &&
                         up(q.vs, f.q8.vs, split / q_per_scale(), k.v_scale, rows / q_per_scale(), q_row() / q_per_scale());
            } else {
                ok = up(mtp ? st_.mtp_kc : ls.kc[j], f.k, split, k.k, rows, row_bytes(false)) &&
                     up(mtp ? st_.mtp_vc : ls.vc[j], f.v, split, k.v, rows, row_bytes(false));
            }
            if (!ok) return fail(m_.o.arch + ": a parked conversation has other caches");
        }
        pend_T_ = 0;
        return {};
    }

    Result set_logit_bias(const float* bias) override {
        bias_on_ = bias != nullptr;
        if (!bias_on_) return {};
        std::string e;
        if (!device_bias(d_bias_, bias, e)) return fail(e);
        return {};
    }

    Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) override {
        if (row < 0 || row >= kWindow) return fail("resample_row: row out of range");
        const int orig_row = row;
        row = output_row_[row];
        std::string e;
        if (allow_mask && !device_mask(d_mask_, allow_mask, e)) return fail(e);
        if (bias && !device_bias(d_resample_bias_, bias, e)) return fail(e);
        kernels::SamplerParams sp = sampling_;
        sp.logit_bias = bias ? d_resample_bias_ : (bias_on_ ? d_bias_ : nullptr);
        sp.allow_mask = allow_mask ? d_mask_ : nullptr;
        sp.counter += (uint64_t) orig_row;
        sp.n_drawn = 0;   // the row is drawn again under the mask, whatever its draft was
        kernels::sample_tokens(st_.logits + (size_t) row * g_.n_vocab, 1, g_.n_vocab,
                               history_len_ > 0 ? d_hist_ + (size_t) row * history_len_ : nullptr, history_len_, sp,
                               st_.picks, st_.stream);
        if (cudaMemcpyAsync(h_picks_, st_.picks, sizeof(int32_t), cudaMemcpyDeviceToHost, st_.stream) != cudaSuccess ||
            cudaStreamSynchronize(st_.stream) != cudaSuccess)
            return fail("the masked draw failed");
        token = h_picks_[0];
        return {};
    }

    Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override {
        if (n <= 0 || row0 < 0 || row0 + n > kWindow) return fail("row_logprobs: rows out of range");
        std::string e;
        if (!lp_buffers(e)) return fail(e);
        float* d_out = lp_buf_ + kernels::row_logprobs_scratch_floats(kWindow, g_.n_vocab);
        int32_t* d_picks = reinterpret_cast<int32_t*>(d_out + (size_t) kWindow * kernels::kLogprobStride);
        if (cudaMemcpyAsync(d_picks, picks, (size_t) n * sizeof(int32_t), cudaMemcpyHostToDevice, st_.stream) != cudaSuccess)
            return fail("row_logprobs: the picks copy failed");
        bool contiguous = true;
        for (int i = 1; i < n; ++i) contiguous = contiguous && output_row_[row0 + i] == output_row_[row0] + i;
        if (contiguous) {
            kernels::row_logprobs(st_.logits + (size_t) output_row_[row0] * g_.n_vocab, n, g_.n_vocab, d_picks, top, d_out, lp_buf_, st_.stream);
        } else {
            for (int i = 0; i < n; ++i)
                kernels::row_logprobs(st_.logits + (size_t) output_row_[row0 + i] * g_.n_vocab, 1, g_.n_vocab,
                                      d_picks + i, top, d_out + (size_t) i * kernels::kLogprobStride, lp_buf_, st_.stream);
        }
        if (cudaMemcpyAsync(out, d_out, (size_t) n * kernels::kLogprobStride * sizeof(float), cudaMemcpyDeviceToHost,
                            st_.stream) != cudaSuccess || cudaStreamSynchronize(st_.stream) != cudaSuccess)
            return fail("row_logprobs: the kernel failed");
        return {};
    }

    Result copy_logits(int row, float* out) override {
        if (row < 0 || row >= kWindow) return fail("copy_logits: row out of range");
        cudaStreamSynchronize(st_.stream);
        if (basalt::core::device_copy(out, st_.logits + (size_t) output_row_[row] * g_.n_vocab, (size_t) g_.n_vocab * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
            return fail("the logits copy failed");
        return {};
    }

    // The weights as the server's map: each layer's pack bytes, at home on the card that runs it (the main card's VRAM, or a
    // later card of the layer split as a peer). The dense stack keeps no layer in RAM (host_weight_bytes=0).
    bool weight_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override {
        const std::vector<uint64_t>& bytes = m_.o.layer_bytes;
        if (bytes.empty()) return false;
        std::vector<uint8_t> home(bytes.size(), (uint8_t) core::ExpertHome::Vram);
        for (size_t il = 0; il < bytes.size(); ++il)
            for (const Model* card = m_.split_model; card != nullptr; card = card->split_model)
                if ((int) il >= card->lb && (int) il < card->le) home[il] = (uint8_t) core::ExpertHome::Peer;
        total = 0;
        for (const uint64_t b : bytes) total += (int64_t) b;
        core::weight_map_build(bytes, home, homes, routed);
        return true;
    }

    std::string info_words() const override {
        const std::string kv = m_.o.kv_k8v5 ? "kv=k8v5" : m_.o.kv_fp4 ? "kv=nvfp4" : m_.o.kv_int8 ? "kv=int8" : "kv=fp16";
        // a dense model has no routed experts, so none can sit on the SSD (the community check reads this)
        // host_weight_bytes: model weights held in host RAM, none for the dense stack (the community check refuses a row if
        // any). gpu_weight_bytes is what the load log calls "GiB on the GPU". The token embedding and the --vision dynamic encoder wait in host RAM by design and are told apart.
        const uint64_t host_vision = m_.encoder ? m_.encoder->weights_bytes() : 0;
        return kv + " gpu_weight_bytes=" + std::to_string(m_.o.gpu_weight_bytes) + " host_weight_bytes=0 host_embedding_bytes=" + std::to_string(m_.o.host_embedding_bytes) +
               " host_vision_bytes=" + std::to_string(host_vision) +
               " " + program::spill_words({}) + (block_ ? " drafter=block" : drafter_ ? " drafter=mtp" : "");
    }
    int64_t disk_min_tokens() const override { return 4096; }

private:
    // Every card after the one that holds layer 0: its model, its session, and the device that session lives on.
    // False when the chain is longer than 8 cards.
    template <class Fn>
    bool each_later_card(Fn fn) {
        Model* model = m_.split_model;
        SessionState* st = st_.peer.get();
        int dev = m_.split_dev;
        for (int n = 0; model != nullptr && st != nullptr; ++n) {
            if (n >= 7) return false;   // seven cards after the main one is an 8-card split
            fn(*model, *st, dev);
            dev = model->split_dev;
            model = model->split_model;
            st = st->peer.get();
        }
        return true;
    }
    // The last window's accepted rows go into the recurrent state once the next call says where it starts.
    bool join_commit() {
        if (!commit_pending_) return true;
        if (m_.n_gdn) cudaStreamWaitEvent(st_.stream, st_.join, 0);
        if (!each_later_card([&](Model& card, SessionState& ss, int dev) {
                if (card.n_gdn == 0) return;
                const core::OnDevice on(dev);
                cudaStreamWaitEvent(ss.stream, ss.join, 0);
            })) return false;
        commit_pending_ = false;
        return true;
    }
    // `defer`: the commit's join is left to the caller (join_commit), which queues work beside it first
    Result settle(int64_t pos, bool defer = false) {
        if (pos == 0) {   // a new conversation: the running state starts empty
            pend_T_ = 0;
            st_.rope_delta = 0;
            st_.tail_cell = -1;
            st_.tail_pos3[0] = st_.tail_pos3[1] = st_.tail_pos3[2] = 0;
            st_.dctx_from = 0;
            wide_ = false;
            st_.alt_ready = false;
            st_.state_written = false;
            if (m_.n_gdn &&
                cudaMemsetAsync(st_.gdn, 0, (size_t) m_.n_gdn * st_.gdn_floats * 4, st_.stream) != cudaSuccess)
                return fail("clearing the recurrent state failed");
            bool cleared = true;
            if (!each_later_card([&](Model& card, SessionState& ss, int dev) {
                const core::OnDevice on(dev);
                ss.alt_ready = false;
                ss.state_written = false;
                if (card.n_gdn &&
                    cudaMemsetAsync(ss.gdn, 0, (size_t) card.n_gdn * ss.gdn_floats * 4, ss.stream) != cudaSuccess)
                    cleared = false;
            })) return fail(m_.o.arch + ": a layer split runs on at most 8 cards");
            if (!cleared) return fail("clearing the recurrent state failed");
            return {};
        }
        if (pend_T_ == 0) {
            st_.alt_ready = false;
            if (!each_later_card([&](Model&, SessionState& ss, int) { ss.alt_ready = false; }))
                return fail(m_.o.arch + ": a layer split runs on at most 8 cards");
            return {};
        }
        const int64_t n = pos - pend_pos_;
        pend_T_ = std::max(pend_T_, 0);
        const int T = pend_T_;
        pend_T_ = 0;
        if (n < 0 || n > T) return fail(m_.o.arch + ": position " + std::to_string((long long) pos) + " is not reachable from the last window");
        wide_ = n >= std::max(2, m_.w.dflash.block - 2);
        // a one-row window wrote the state after the row into the other buffer; keeping the row swaps it in
        const bool keep_row = T == 1 && n == 1;
        const auto take_row = [&](SessionState& s) {
            if (!(keep_row && s.alt_ready)) return false;
            std::swap(s.gdn, s.gdn_alt);
            return true;
        };
        const bool swapped = take_row(st_);
        st_.alt_ready = false;
        // a batch window of one row wrote its state in place: the row is kept (it cannot be undone) and only the conv
        // history is committed
        const bool written = st_.state_written;
        st_.state_written = false;
        if (written && n != 1) return fail(m_.o.arch + ": a one-row window's state was written in place and its row is not kept");
        if (n > 0 && !swapped && m_.n_gdn) {
            cudaEventRecord(st_.fork, st_.stream);
            cudaStreamWaitEvent(st_.side, st_.fork, 0);
            commit_window(m_, st_, (int) n, st_.side, written);
            cudaEventRecord(st_.join, st_.side);
            commit_pending_ = true;
        }
        if (!each_later_card([&](Model& card, SessionState& ss, int dev) {
            const core::OnDevice on(dev);
            const bool card_swapped = take_row(ss);
            ss.alt_ready = false;
            const bool card_written = ss.state_written;
            ss.state_written = false;
            if (n > 0 && !card_swapped && card.n_gdn) {
                cudaEventRecord(ss.fork, ss.stream);
                cudaStreamWaitEvent(ss.side, ss.fork, 0);
                commit_window(card, ss, (int) n, ss.side, card_written);
                cudaEventRecord(ss.join, ss.side);
                commit_pending_ = true;
            }
        })) return fail(m_.o.arch + ": a layer split runs on at most 8 cards");
        if (commit_pending_ && !defer && !join_commit()) return fail(m_.o.arch + ": a layer split runs on at most 8 cards");
        if (block_ && n > 0) {   // the kept rows become the block drafter's context
            std::string err;
            if (!block_ctx_window(m_, st_, (int) n, pend_pos_, err)) return fail(err);
        }
        if (drafter_ && n > 0 && hist_out_ != nullptr) {   // the batched settle runs the history for several sessions at once
            *hist_out_ = {&st_, (int) n, pend_pos_, st_.tail_cell == pend_pos_ - 1};
            st_.tail_cell = pend_pos_ + n - 1;   // (the tail row moves once the batch has run)
            st_.tail_pos3[0] = st_.tail_pos3[1] = st_.tail_pos3[2] = (int32_t) (st_.tail_cell + st_.rope_delta);
            return {};
        }
        if (drafter_ && n > 0) {
            // the drafter's history: the waiting row with the window's first token, then each kept row with the next
            std::string err;
            if (st_.tail_cell == pend_pos_ - 1 &&
                !mtp_window(m_, st_, st_.tail, st_.win_tok, 1, pend_pos_ - 1, nullptr, nullptr, err, st_.tail_pos3))
                return fail(err);
            if (n > 1 && !mtp_window(m_, st_, st_.hid, st_.win_tok + 1, (int) n - 1, pend_pos_, nullptr, nullptr, err)) return fail(err);
            cudaMemcpyAsync(st_.tail, st_.hid + (size_t) (n - 1) * g_.n_embd, (size_t) g_.n_embd * sizeof(float),
                            cudaMemcpyDeviceToDevice, st_.stream);
            st_.tail_cell = pend_pos_ + n - 1;
            st_.tail_pos3[0] = st_.tail_pos3[1] = st_.tail_pos3[2] = (int32_t) (st_.tail_cell + st_.rope_delta);
        }
        return {};
    }

    bool device_bias(float*& dev, const float* host, std::string& err) {
        const size_t bytes = (size_t) g_.n_vocab * sizeof(float);
        if (dev == nullptr) {
            void* v = nullptr;
            if (cudaMalloc(&v, bytes) != cudaSuccess) { err = "out of device memory for a logit bias"; return false; }
            owned_.emplace_back(v);
            dev = (float*) v;
        }
        // on the sampling stream itself: a plain cudaMemcpy does not order against it, so a draw could read the previous bias
        if (cudaMemcpyAsync(dev, host, bytes, cudaMemcpyHostToDevice, st_.stream) != cudaSuccess) { err = "the logit bias upload failed"; return false; }
        return true;
    }

    bool device_mask(uint32_t*& dev, const uint32_t* host, std::string& err) {
        const size_t bytes = (((size_t) g_.n_vocab + 31u) / 32u) * sizeof(uint32_t);
        if (dev == nullptr) {
            void* v = nullptr;
            if (cudaMalloc(&v, bytes) != cudaSuccess) { err = "out of device memory for a grammar mask"; return false; }
            owned_.emplace_back(v);
            dev = (uint32_t*) v;
        }
        if (cudaMemcpyAsync(dev, host, bytes, cudaMemcpyHostToDevice, st_.stream) != cudaSuccess) { err = "the grammar mask upload failed"; return false; }
        return true;
    }

    bool lp_buffers(std::string& err) {
        if (lp_buf_) return true;
        const size_t f = kernels::row_logprobs_scratch_floats(kWindow, g_.n_vocab) + (size_t) kWindow * (kernels::kLogprobStride + 1);
        void* v = nullptr;
        if (cudaMalloc(&v, f * sizeof(float)) != cudaSuccess) { err = "out of device memory for logprobs"; return false; }
        owned_.emplace_back(v);
        lp_buf_ = (float*) v;
        return true;
    }

    // How the window's picks are drawn: the shared sampler (greedy when the request does not sample).
    bool prepare_draw(const model::DecodeRequest& r, std::string& err) {
        for (int t = 0; t < kWindow; ++t) output_row_[t] = t;
        history_len_ = 0;
        sampling_ = kernels::SamplerParams{};
        sampling_.greedy = true;
        if (r.sampling != nullptr) sampling_ = *r.sampling;
        sampling_.logit_bias = bias_on_ ? d_bias_ : nullptr;
        history_len_ = r.history != nullptr ? r.history_len : 0;
        const bool sampled = !sampling_.greedy && sampling_.temperature > 0.0f;
        const bool narrow = kernels::sampler_list_len(sampling_.top_k, g_.n_vocab) <= kernels::kSamplerNarrowMax;
        st_.dgreedy = (m_.w.dflash.sel_u_scale != nullptr) || !sampled || !sampling_.draw_drafts;
        if (sampled && !narrow && !kernels::sampler_wide_reserve(g_.n_vocab, st_.stream)) {
            err = "out of device memory for the sampler";
            return false;
        }
        // Speculative sampling: the block drafter draws its drafts from its own distribution and a window of them keeps
        // each by min(1, p / q), else draws the residual (sampler.hpp): the tokens are distributed as the model's, and a
        // drafter that spreads its guesses like the model keeps more of them than its best guesses would.  Greedy requests
        // and a request with its own seed keep the drafter's best candidates and the plain draws.
        st_.dtemp = block_ && sampled && sampling_.draw_drafts ? sampling_.temperature : 0.0f;
        st_.dseed = sampling_.seed;
        if (r.drawn_drafts && st_.dtemp > 0.0f && r.n_tokens > 1) {
            sampling_.drafts = st_.dids;
            sampling_.q_ids = st_.dq_ids;
            sampling_.q_p = st_.dq_p;
            sampling_.q_n = m_.w.dflash.top_k;
            sampling_.n_drawn = r.n_tokens - 1;
        }
        if (history_len_ > 0) {
            const size_t need = (size_t) std::max(history_len_, kHistoryCap) * kWindow;
            if (need > d_hist_cap_) {
                core::window_sync::host_sync(st_.stream);
                void* v = nullptr;
                if (cudaMalloc(&v, need * sizeof(int32_t)) != cudaSuccess) {
                    (void) cudaGetLastError();
                    err = "out of device memory for the penalties";
                    return false;
                }
                if (d_hist_) cudaFree(d_hist_);
                d_hist_ = (int32_t*) v;
                d_hist_cap_ = need;
            }
            if (cudaMemcpyAsync(d_hist_, r.history, (size_t) r.n_tokens * (size_t) history_len_ * sizeof(int32_t),
                                cudaMemcpyHostToDevice, st_.stream) != cudaSuccess) {
                (void) cudaGetLastError();
                err = "the penalty history upload failed";
                return false;
            }
        }
        return true;
    }

    void draw(int T) { draw(T, st_.stream); }
    void draw(int T, cudaStream_t stream) {
        kernels::sample_tokens(st_.logits, T, g_.n_vocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sampling_,
                               st_.picks, stream);
    }

    struct DevFree {
        void operator()(void* p) const { cudaFree(p); }
    };

    static constexpr int kHistoryCap = 4096;
    static constexpr int kOneRowSlots = 16;
    static constexpr int kRoundRows = 64;   // the rows a round of few slots fills (one window gemm group)
    Model& m_;
    const Geometry& g_;
    SessionState st_;
    int32_t* h_picks_ = nullptr;
    bool drafter_ = false, block_ = false;
    int n_draft_ = 0;
    kernels::DraftTree h_dtree_{};
    bool has_tree_ = false;
    bool batch_use_tree_ = false;
    long long shape_windows_ = 0, shape_nodes_ = 0, shape_branches_ = 0;
    int output_row_[kWindow]{};
    cudaEvent_t done_ = nullptr;   // a batched drafter pass, for the other sessions' streams
    bool commit_pending_ = false;  // the GDN commit runs on st_.side, not yet joined to st_.stream
    bool wide_ = false;            // the last settled window kept most of a block (block - 2 rows or more)
    int64_t pend_pos_ = 0;
    int pend_T_ = 0;
    kernels::SamplerParams sampling_{};
    bool bias_on_ = false;
    int history_len_ = 0;
    float *d_bias_ = nullptr, *d_resample_bias_ = nullptr, *lp_buf_ = nullptr;
    uint32_t* d_mask_ = nullptr;
    int32_t* d_hist_ = nullptr;
    size_t d_hist_cap_ = 0;
    std::vector<int> lp_scratch_;
    std::vector<std::unique_ptr<void, DevFree>> owned_;
};

}  // namespace

std::unique_ptr<model::ModelSession> make_session(Model& m, std::string& err) {
    auto s = std::make_unique<Session>(m);
    if (!s->init(err)) return nullptr;
    return s;
}

}  // namespace basalt::dense
