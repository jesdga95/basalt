// src/prefill/peer_share.cpp - multi-GPU: a second card's share of a prompt chunk's routed experts.
//
// Per layer the main card quantizes the activations and moves them to the second card directly over peer-to-peer DMA
// when enabled (falling back to mapped host memory otherwise). A layer's experts are staged in groups of at most
// launch_experts, a new one also where the caller starts one (group i in staging buffer i % stage_bufs), each group's
// rows run in launches of at most launch_rows rows (launch j in buffer set j % bufs), and up to four streams carry them:
//   stage    (second card): a group's blobs into its staging buffer (copies device-to-device or over its own link, or
//                           the caller's staging); the first groups of a layer whose experts are known early start before
//                           its routing (`prepare`);
//   products (second card): gather each launch's rows locally (copying activations from mapped host memory first when
//                           peer access is unavailable), gate/up, the caller's step, down (or the caller's products);
//   out      (second card): copy result rows into mapped host memory;
//   rows     (main card):   a kernel on a high-priority stream reads result rows from mapped host memory so neither
//                           activations nor rows queue behind expert copies on the main card's copy engine.
// Events order the reuse of each buffer, so no host thread waits; the host's per-layer tables alternate between two sets,
// which the caller's next-but-one layer may rewrite only after `join` (each layer starts after the main card's stream
// reached it).
#include "peer_share_internal.hpp"

#include "basalt/core/card_link.hpp"
#include "basalt/kernels/elementwise.hpp"

namespace basalt::prefill {
using namespace peer_share_detail;
namespace {

// The groups of `experts`: [first, end) runs of at most `per` experts (and at most `ram_per` staged RAM experts when
// `zero_copy` reads peer-resident experts in place), a new one also at an expert that starts one.
std::vector<std::pair<size_t, size_t>> cut_groups(const std::vector<PeerShare::Expert>& experts, int per, int ram_per,
                                                  bool zero_copy) {
    std::vector<std::pair<size_t, size_t>> g;
    int ram_in = 0;
    for (size_t i = 0; i < experts.size(); ++i) {
        const int is_ram = (!zero_copy || !experts[i].on_peer) ? 1 : 0;
        const bool start = g.empty() || experts[i].group || (i - g.back().first == (size_t) per) ||
                           (ram_per > 0 && ram_in + is_ram > ram_per);
        if (start) {
            g.push_back({i, i + 1});
            ram_in = is_ram;
        } else {
            g.back().second = i + 1;
            ram_in += is_ram;
        }
    }
    return g;
}

}  // namespace

// Queues the copies of `blobs` into staging buffer `b`, once the last group there is done.
void PeerShare::Impl::stage_group(const Layer& L, const std::vector<std::pair<const uint8_t*, bool>>& blobs, int b) {
    const core::OnDevice od(peer);
    note_err(cudaStreamWaitEvent(s_stage, ev_free[b], 0));
    if (L.stage) {
        L.stage(blobs, stage[b], s_stage);
        note_err(cudaGetLastError());
    } else if (use_zero_copy(L, blobs.size())) {
        mmq::GatherGroup gg;
        gg.first = 0;
        gg.n = (int) blobs.size();
        size_t slot = 0;
        for (size_t i = 0; i < blobs.size(); ++i) {
            if (blobs[i].second) {
                gg.blob[i] = blobs[i].first;
            } else {
                uint8_t* dst_b = stage[b] + L.stride * slot++;
                note_err(cudaMemcpyAsync(dst_b, blobs[i].first, L.blob_bytes, cudaMemcpyHostToDevice, s_stage));
                gg.blob[i] = dst_b;
            }
        }
        mmq::point_group(gg, L.up_at, L.down_off, w_ptrs[b], s_stage, L.tail_off,
                         L.tail_off ? (void*) (stage[b] + L.tail_at) : nullptr);
        note_err(cudaGetLastError());
    } else {
        for (size_t i = 0; i < blobs.size(); ++i)
            note_err(cudaMemcpyAsync(stage[b] + L.stride * i, blobs[i].first, L.blob_bytes,
                                     blobs[i].second ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice, s_stage));
    }
    note_err(cudaEventRecord(ev_staged[b], s_stage));
    flush_stream(s_stage);
}

// The MMQ (or custom_products) products of one launch.
void PeerShare::Impl::products(const Layer& L, const Launch& l, int sb, int b, bool wait_out, cudaStream_t ps) {
    if (L.custom_products) {
        if (wait_out) note_err(cudaStreamWaitEvent(ps, ev_out[b], 0));
        if (!L.custom_products(l, ps)) note_err(cudaErrorInvalidValue);
        return;
    }
    mmq::gather_q8(l.act, l.n_tokens, l.tok, xq, l.rows, d.n_embd, ps);
    const bool zc = use_zero_copy(L, (size_t) d.launch_experts);
    mmq::Product p;
    p.w = zc ? nullptr : (l.stage + L.gu_stride * (size_t) l.q0);
    p.w_ptrs = zc ? (w_ptrs[sb] + l.q0) : nullptr;
    p.type = L.gu_type;
    p.w_rows = 2 * d.n_ff;
    p.w_cols = d.n_embd;
    p.expert_bytes = L.gu_stride;
    p.n = l.n;
    p.xq = xq;
    p.bounds = l.bounds;
    p.ids = ident;
    p.total_rows = l.rows;
    p.max_rows = l.max_rows;
    p.dst = gu;
    p.ld_dst = p.w_rows;
    const bool split_gu = (L.up_type >= 0 && L.up_type != L.gu_type) ||
                          (zc && L.up_at != 0 && L.up_at != mmq::matrix_bytes(L.gu_type, d.n_ff, d.n_embd));
    if (split_gu) {   // gate rows, then up rows of their own type or non-adjacent in-place offset
        p.w_rows = d.n_ff;
        ctx->run(p, ps);
        if (zc) p.w_ptrs = w_ptrs[sb] + mmq::kGatherGroupMax + l.q0;
        else p.w = (const uint8_t*) p.w + L.up_at;
        if (L.up_type >= 0) p.type = L.up_type;
        p.dst = gu + d.n_ff;
    }
    ctx->run(p, ps);
    if (L.act_quant) {
        L.act_quant(gu, hq, l, ps);
    } else {
        if (!ensure_act()) return;
        L.act(gu, h, l, ps);
        mmq::quantize(h, nullptr, hq, L.d_type, d.n_ff, d.n_ff, l.rows, ps);
    }
    if (wait_out) cudaStreamWaitEvent(ps, ev_out[b], 0);   // the last rows out of this buffer have left
    mmq::Product q = p;
    q.w = zc ? nullptr : (l.stage + L.down_off + L.d_stride * (size_t) l.q0);
    q.w_ptrs = zc ? (w_ptrs[sb] + 2 * mmq::kGatherGroupMax + l.q0) : nullptr;
    q.type = L.d_type;
    q.w_rows = d.n_embd;
    q.w_cols = d.n_ff;
    q.expert_bytes = L.d_stride;
    q.xq = hq;
    q.dst = l.out;
    q.ld_dst = d.n_embd;
    ctx->run(q, ps);
}

PeerShare::PeerShare() = default;
PeerShare::~PeerShare() = default;

const PeerShare::Dims& PeerShare::dims() const { return m_->d; }

bool PeerShare::open(int main_device, int peer_device, const Dims& d, std::string& err) {
    if (d.bufs < 2 || d.bufs > kMaxBufs || d.stage_bufs < 1 || d.stage_bufs > kMaxStageBufs) {
        err = "peer share: 2 or 3 launch buffers, 1 to 32 staging buffers";
        return false;
    }
    if (d.reduce_tokens < 0 || d.reduce_tokens > d.max_tokens || (d.reduce_primary && d.reduce_tokens > 0)) {
        err = "peer share: invalid preallocated reduction size";
        return false;
    }
    auto m = std::make_unique<Impl>();
    m->d = d;
    m->stage_count = d.stage_bufs;
    m->p2p_m2p = core::can_access_peer(main_device, peer_device);
    m->p2p_p2m = d.custom_products && core::can_access_peer(peer_device, main_device);
    bool ok = true;
    std::vector<void*> pv, hv;
    {
        m->peer = peer_device;
        const core::OnDevice od(peer_device);
        const size_t xq_i = 1 + 2 * (size_t) d.stage_bufs;
        const size_t out0_i = xq_i + 1;
        const size_t gu_i = out0_i + 1;
        const size_t hq_i = gu_i + (d.fused_act ? 1 : 2);
        size_t p_idx = 0;
        layout(d, [&](size_t b) {
            void* p = nullptr;
            if (ok && cudaMalloc(&p, b) == cudaSuccess) {
                pv.push_back(p);
                if (d.reduce_primary && p_idx == 0) m->d_act = p;
                else if (d.reduce_primary && d.custom_products && p_idx == xq_i) m->h_scratch = p;
                else if (d.reduce_primary && d.custom_products && p_idx == out0_i) m->out[0] = (float*) p;
                else if (d.reduce_primary && !d.custom_products && p_idx == xq_i) m->xq = p;
                else if (d.reduce_primary && !d.custom_products && p_idx == out0_i) m->out[0] = (float*) p;
                else if (d.reduce_primary && !d.custom_products && p_idx == gu_i) m->gu = (float*) p;
                else if (d.reduce_primary && !d.custom_products && p_idx == hq_i) m->hq = p;
                else m->dev_peer.push_back(p);
            } else {
                ok = false;
            }
            ++p_idx;
        }, [](size_t) {});
        ok = ok && cudaStreamCreateWithFlags(&m->s_stage, cudaStreamNonBlocking) == cudaSuccess &&
             cudaStreamCreateWithFlags(&m->s_prod, cudaStreamNonBlocking) == cudaSuccess &&
             cudaStreamCreateWithFlags(&m->s_out, cudaStreamNonBlocking) == cudaSuccess &&
             cudaEventCreateWithFlags(&m->ev_xin, cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&m->ev_acc_out, cudaEventDisableTiming) == cudaSuccess;
        for (int b = 0; ok && b < d.stage_bufs; ++b)
            ok = ok && cudaEventCreateWithFlags(&m->ev_staged[(size_t) b], cudaEventDisableTiming) == cudaSuccess &&
                 cudaEventCreateWithFlags(&m->ev_free[(size_t) b], cudaEventDisableTiming) == cudaSuccess;
        for (int b = 0; ok && b < kMaxBufs; ++b)
            for (cudaEvent_t* e : {&m->ev_done[b], &m->ev_out[b]})
                ok = ok && cudaEventCreateWithFlags(e, cudaEventDisableTiming) == cudaSuccess;
        if (m->p2p_p2m) {
            for (int b = 0; ok && b < d.bufs; ++b)
                ok = ok && cudaEventCreateWithFlags(&m->ev_p2p_ret[b], cudaEventDisableTiming) == cudaSuccess;
        }
        if (ok) {
            size_t i = 0;
            m->d_act = pv[i++];
            m->d_act_bytes = d.act_bytes;
            m->active_launch_rows = d.launch_rows;
            for (int b = 0; b < d.stage_bufs; ++b) {
                m->stage[b] = (uint8_t*) pv[i++];
                m->w_ptrs[b] = (const void**) pv[i++];
            }
            const int peer_out_bufs = d.reduce_primary ? 1 : d.bufs;
            if (d.custom_products) {
                m->h_scratch = pv[i++];
                for (int b = 0; b < peer_out_bufs; ++b) m->out[b] = (float*) pv[i++];
            } else {
                m->xq = pv[i++];
                for (int b = 0; b < peer_out_bufs; ++b) m->out[b] = (float*) pv[i++];
                m->gu = (float*) pv[i++];
                if (!d.fused_act) m->h = (float*) pv[i++];
                m->hq = pv[i++];
            }
            m->ident = (int32_t*) pv[i++];
            m->tok_dev = (int32_t*) pv[i++];
            m->pair_dev = (int32_t*) pv[i++];
            m->w_dev = (float*) pv[i++];
            m->bounds_dev = (int32_t*) pv[i++];
            if (d.reduce_tokens > 0) {
                m->d_acc = (float*) pv[i++];
                m->d_acc_bytes = (size_t) d.reduce_tokens * (size_t) d.n_embd * 4;
                m->d_acc_fixed = true;
            }
            if (!d.custom_products) m->ctx = std::make_unique<mmq::Context>();
            mmq::iota(m->ident, std::max<int64_t>(d.launch_rows, (int64_t) d.launch_experts + 1), m->s_prod);
            ok = cudaStreamSynchronize(m->s_prod) == cudaSuccess;
        }
    }
    {
        m->main = main_device;
        const core::OnDevice od(main_device);
        int lo = 0, hi = 0;
        cudaDeviceGetStreamPriorityRange(&lo, &hi);
        ok = ok && cudaStreamCreateWithPriority(&m->s_main, cudaStreamNonBlocking, hi) == cudaSuccess &&
             cudaStreamCreateWithPriority(&m->s_rows, cudaStreamNonBlocking, hi) == cudaSuccess &&
             cudaEventCreateWithFlags(&m->ev_x, cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&m->ev_xq, cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&m->ev_end, cudaEventDisableTiming) == cudaSuccess;
        for (int b = 0; ok && b < kMaxBufs; ++b) ok = cudaEventCreateWithFlags(&m->ev_rows[b], cudaEventDisableTiming) == cudaSuccess;
        ok = ok && cudaMalloc(&m->dxq, main_dxq_bytes(d)) == cudaSuccess;
        if (m->p2p_m2p) {
            if (const size_t wb = main_w_bounce_bytes(d); wb > 0)
                ok = ok && cudaMalloc(&m->dw_main, wb) == cudaSuccess;
        }
        if (m->p2p_p2m) {
            m->ret_rows = p2p_ret_rows(d);
            const size_t rb = main_p2p_ret_bytes(d);
            for (int b = 0; ok && b < d.bufs; ++b)
                ok = ok && cudaMalloc(&m->d_ret[b], rb) == cudaSuccess;
        }
        layout(d, [](size_t) {}, [&](size_t b) {
            void* p = nullptr;
            if (ok && cudaHostAlloc(&p, b, cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess)
                hv.push_back(p), m->host.push_back(p);
            else ok = false;
        });
        if (ok) {
            size_t i = 0;
            m->hxq = hv[i++];
            m->hw = (float*) hv[i++];
            for (int b = 0; b < d.bufs; ++b) m->hrows[b] = (float*) hv[i++];
            for (int s = 0; s < 2; ++s) {
                m->tok_h[s] = (int32_t*) hv[i++];
                m->pair_h[s] = (int32_t*) hv[i++];
                m->bounds_h[s] = (int32_t*) hv[i++];
            }
        }
    }
    if (!ok) {
        (void) cudaGetLastError();
        err = "out of memory for the second card's prompt share";
        return false;
    }
    Impl* w = m.get();
    m->worker = std::thread([w] { w->work(); });
    m_ = std::move(m);
    return true;
}

void PeerShare::prepare(const Layer& L, const std::vector<Expert>& experts) {
    Impl& m = *m_;
    m.prepared = 0;
    m.prepared_sb.clear();
    m.prepared_blobs.clear();
    const bool zc = m.use_zero_copy(L, (size_t) m.d.launch_experts);
    const std::vector<std::pair<size_t, size_t>> cut = cut_groups(experts, m.d.launch_experts, ram_per_buf(m.d), zc);
    const int n_sb = m.active_stage_bufs();
    for (size_t k = 0; k < cut.size() && m.prepared < n_sb; ++k, ++m.prepared) {
        const auto [i0, i1] = cut[k];
        std::vector<std::pair<const uint8_t*, bool>> blobs;
        for (size_t i = i0; i < i1; ++i) {
            blobs.emplace_back(experts[i].blob, experts[i].on_peer);
            m.prepared_blobs.push_back(experts[i].blob);
        }
        const int sb = m.next_sb;
        m.next_sb = (m.next_sb + 1) % n_sb;
        m.prepared_sb.push_back(sb);
        Impl* w = &m;
        m.post([w, L, blobs = std::move(blobs), sb] { w->stage_group(L, blobs, sb); });
    }
}

bool PeerShare::run(const Layer& L, const float* x, int n_tokens, const std::vector<Expert>& experts, float* dst,
                    void* main_stream, std::string& err, Reduce* reduce, void* input_ready_event) {
    Impl& m = *m_;
    const Dims& d = m.d;
    int prepared = m.prepared;
    m.prepared = 0;
    if (reduce) reduce->active = false;
    const size_t act_copy = (size_t) n_tokens * act_row_stride(d);
    const int rpb = ram_per_buf(d);
    if (d.custom_products != static_cast<bool>(L.custom_products) ||
        (d.act_row_bytes > 0) != static_cast<bool>(L.prep_act)) {
        err = "peer share: layer hooks do not match the share's dimensions";
        return false;
    }
    if ((!L.stage && (L.blob_bytes > L.stride || L.stride * (size_t) rpb > d.group_bytes)) ||
        n_tokens > d.max_tokens || act_copy > d.act_bytes) {
        err = "peer share: a layer does not fit the share's buffers";
        return false;
    }
    for (size_t i = 0; i < m.prepared_blobs.size() && prepared > 0; ++i)
        if (i >= experts.size() || experts[i].blob != m.prepared_blobs[i]) {
            err = "peer share: the experts differ from the prepared ones";
            return false;
        }
    // the groups and their launches: this layer's table set, rows launch by launch in expert order
    const int s = m.set;
    m.set ^= 1;
    int32_t* tok = m.tok_h[s];
    int32_t* pair = m.pair_h[s];
    int32_t* bounds = m.bounds_h[s];
    bool all_pairs = reduce && reduce->w_main && reduce->acc_dst && reduce->w_count > 0 && reduce->w_count <= d.max_rows;
    if (all_pairs && n_tokens > 0 && (int) m.tok_stamp.size() < n_tokens) m.tok_stamp.assign((size_t) n_tokens, 0u);
    struct Cut {
        int64_t r0 = 0, rows = 0, max_rows = 0;
        int b0 = 0, q0 = 0, n = 0;                    // its bounds in the table; its first expert in the group and how many
    };
    struct Group {
        size_t i0 = 0, i1 = 0;
        std::vector<Cut> launches;
    };
    std::vector<Group> groups;
    int64_t r = 0, nb = 0;
    const int64_t max_b = max_launches(d) * (d.launch_experts + 1);
    const bool zc = m.use_zero_copy(L, (size_t) d.launch_experts);
    const auto gcuts = cut_groups(experts, d.launch_experts, rpb, zc);
    const size_t acc_bytes = n_tokens > 0 ? (size_t) n_tokens * (size_t) d.n_embd * 4 : 0;
    if (d.reduce_primary && m.stage_count > d.stage_bufs && n_tokens > 0 && !gcuts.empty() &&
        (target_launch_rows(d, n_tokens) > m.active_launch_rows || m.d_act_bytes < act_copy ||
         (all_pairs && m.d_acc_bytes < acc_bytes))) {
        m.free_extra_stage();
        prepared = 0;
    }
    int64_t launch_cap = d.launch_rows;
    if (d.reduce_primary && n_tokens > 0 && !gcuts.empty()) {
        if (!m.ensure_launch_bufs(m.fit_launch_rows(n_tokens, all_pairs))) {
            err = "peer share: out of memory for peer launch buffers";
            return false;
        }
        launch_cap = m.active_launch_rows;
    }
    for (const auto& [i0, i1] : gcuts) {
        Group g;
        g.i0 = i0;
        g.i1 = i1;
        // the group's rows, cut into launches of at most launch_rows rows
        Cut l;
        int k0 = 0;
        for (size_t i = g.i0; i < g.i1;) {
            const Expert& e = experts[i];
            if (l.n == 0) {
                if (nb + d.launch_experts + 1 > max_b) {
                    err = "peer share: too many launches";
                    return false;
                }
                l.r0 = r;
                l.b0 = (int) nb;
                l.q0 = (int) (i - g.i0);
                bounds[nb++] = 0;
            }
            const int take = (int) std::min<int64_t>(e.n - k0, launch_cap - l.rows);
            if (r + take > d.max_rows) {
                err = "peer share: more rows than the chunk has";
                return false;
            }
            std::copy_n(e.tok + k0, take, tok + r);
            if (take > 0 && all_pairs) {
                if (!e.pair) {
                    all_pairs = false;
                } else {
                    if (k0 == 0 && ++m.tok_gen == 0) {
                        std::fill(m.tok_stamp.begin(), m.tok_stamp.end(), 0u);
                        m.tok_gen = 1;
                    }
                    const uint32_t mark = m.tok_gen;
                    for (int j = 0; j < take; ++j) {
                        const int32_t tj = e.tok[k0 + j], pj = e.pair[k0 + j];
                        if (tj < 0 || tj >= n_tokens || pj < 0 || pj >= reduce->w_count ||
                            m.tok_stamp[(size_t) tj] == mark) {
                            all_pairs = false;
                            break;
                        }
                        m.tok_stamp[(size_t) tj] = mark;
                        pair[r + j] = pj;
                    }
                }
            }
            r += take;
            l.rows += take;
            l.max_rows = std::max<int64_t>(l.max_rows, take);
            ++l.n;
            bounds[nb++] = (int32_t) l.rows;
            k0 += take;
            if (k0 == e.n) {
                ++i;
                k0 = 0;
            }
            if (l.rows == launch_cap || i == g.i1) {   // the launch is full, or the group ends
                if (l.rows > 0) g.launches.push_back(l);
                else nb = l.b0;
                l = Cut{};
            }
        }
        groups.push_back(std::move(g));
    }
    if (r > 0 && !m.ensure_act_dev(act_copy)) {
        err = "peer share: out of memory for peer activations";
        return false;
    }
    const bool use_reduce = all_pairs && r > n_tokens && n_tokens > 0 && m.ensure_reduce(acc_bytes);
    const int nonreduce_bufs = (!use_reduce && r > 0) ? m.ensure_nonreduce_out() : d.bufs;
    if (use_reduce) {
        reduce->active = true;
        m.ensure_extra_stage(prepared);
    }
    const int64_t w_count = use_reduce ? reduce->w_count : 0;
    float* const acc_dst = use_reduce ? reduce->acc_dst : nullptr;
    if (r > 0) {   // the layer's activations to the peer directly (P2P) or via mapped host memory
        const core::OnDevice od(m.main);
        cudaError_t me = cudaSuccess;
        auto take = [&](cudaError_t e) { if (e != cudaSuccess && me == cudaSuccess) me = e; };
        cudaEvent_t ready_ev = (cudaEvent_t) input_ready_event;
        if (!ready_ev) {
            take(cudaEventRecord(m.ev_x, (cudaStream_t) main_stream));
            ready_ev = m.ev_x;
        }
        take(cudaStreamWaitEvent(m.s_main, ready_ev, 0));
        take(cudaStreamWaitEvent(m.s_rows, ready_ev, 0));
        take(cudaStreamWaitEvent(m.s_main, m.ev_xin, 0));
        if (use_reduce) {
            if (m.p2p_m2p) {
                if (m.dw_main) {
                    take(cudaMemcpyAsync(m.dw_main, reduce->w_main, (size_t) w_count * 4, cudaMemcpyDeviceToDevice, m.s_main));
                    take(cudaMemcpyPeerAsync(m.w_dev, m.peer, m.dw_main, m.main, (size_t) w_count * 4, m.s_main));
                } else {
                    take(cudaMemcpyPeerAsync(m.w_dev, m.peer, reduce->w_main, m.main, (size_t) w_count * 4, m.s_main));
                }
            } else {
                take(cudaMemcpyAsync(m.hw, reduce->w_main, (size_t) w_count * 4, cudaMemcpyDeviceToHost, m.s_main));
            }
        }
        uint8_t* const act_dst = (uint8_t*) (m.p2p_m2p ? m.d_act : m.hxq);
        const cudaMemcpyKind act_kind = m.p2p_m2p ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost;
        if (d.act_row_bytes > 0 && L.prep_act) {
            for (int64_t r0 = 0; r0 < n_tokens; r0 += kQuantRows) {
                const int64_t nr = std::min<int64_t>(kQuantRows, n_tokens - r0);
                L.prep_act(x + (size_t) r0 * (size_t) d.n_embd, (int) nr, m.dxq, m.s_main);
                take(cudaGetLastError());
                if (m.p2p_m2p)
                    take(cudaMemcpyPeerAsync(act_dst + (size_t) r0 * d.act_row_bytes, m.peer, m.dxq, m.main,
                                             (size_t) nr * d.act_row_bytes, m.s_main));
                else
                    take(cudaMemcpyAsync(act_dst + (size_t) r0 * d.act_row_bytes, m.dxq,
                                         (size_t) nr * d.act_row_bytes, cudaMemcpyDeviceToHost, m.s_main));
            }
        } else {
            // block column kb of row r lies at (kb n_tokens + r) blocks: a piece's rows are a strided copy
            const size_t kb = (size_t) mmq::q8_blocks(d.n_embd);
            const size_t bb = (mmq::q8_bytes(1, d.n_embd) - mmq::q8_bytes(0, d.n_embd)) / kb;   // bytes of one block
            for (int64_t r0 = 0; r0 < n_tokens; r0 += kQuantRows) {
                const int64_t nr = std::min<int64_t>(kQuantRows, n_tokens - r0);
                mmq::quantize(x + (size_t) r0 * (size_t) d.n_embd, nullptr, m.dxq, L.gu_type, d.n_embd, d.n_embd, nr, m.s_main);
                take(cudaGetLastError());
                take(cudaMemcpy2DAsync(act_dst + (size_t) r0 * bb, (size_t) n_tokens * bb, m.dxq, (size_t) nr * bb,
                                       (size_t) nr * bb, kb, act_kind, m.s_main));
            }
        }
        take(cudaEventRecord(m.ev_xq, m.s_main));
        const cudaError_t q = cudaStreamQuery(m.s_main);
        if (q != cudaSuccess && q != cudaErrorNotReady) take(q);
        if (me != cudaSuccess) {
            err = std::string("peer share: ") + cudaGetErrorString(me);
            return false;
        }
    }
    // the staging buffer index for each group: the prepared ones, then new ones
    std::vector<int> sbs(groups.size());
    std::vector<std::vector<std::pair<const uint8_t*, bool>>> blobs(groups.size());
    const int n_sb = m.active_stage_bufs();
    for (size_t gi = 0; gi < groups.size(); ++gi) {
        if ((int) gi < prepared) {
            sbs[gi] = m.prepared_sb[gi];
        } else {
            sbs[gi] = m.next_sb;
            m.next_sb = (m.next_sb + 1) % n_sb;
            for (size_t i = groups[gi].i0; i < groups[gi].i1; ++i) blobs[gi].emplace_back(experts[i].blob, experts[i].on_peer);
        }
    }
    Impl* w = &m;
    m.post([w, L, n_tokens, act_copy, acc_bytes, use_reduce, nonreduce_bufs, w_count, acc_dst, dst, r, nb, tok, pair, bounds, prepared,
            groups = std::move(groups), sbs = std::move(sbs), blobs = std::move(blobs)] {
        Impl& m = *w;
        const Dims& d = m.d;
        const cudaStream_t mr = m.s_rows, ps = m.s_prod, so = m.s_out;
        // Peer-to-main P2P return via main-card cudaMalloc bounce buffers (d_ret[rb]) + local D2D on main: keeps
        // hardware P2P DMA even when caller dst/acc_dst resides in owner-only VMM slots without peer VMM access.
        auto return_p2p = [&](float* dst_main, const float* src_peer, int64_t rows, cudaEvent_t done_ev) {
            const int64_t step = m.ret_rows;
            for (int64_t r0 = 0; r0 < rows; r0 += step) {
                const int rb = (int) (m.ret_seq++ % (uint64_t) d.bufs);
                const int64_t nr = std::min<int64_t>(step, rows - r0);
                const size_t bytes = (size_t) nr * (size_t) d.n_embd * 4;
                const core::OnDevice op(m.peer);
                m.note_err(cudaStreamWaitEvent(so, m.ev_rows[rb], 0));
                m.note_err(cudaMemcpyPeerAsync(m.d_ret[rb], m.main, src_peer + (size_t) r0 * (size_t) d.n_embd,
                                               m.peer, bytes, so));
                m.note_err(cudaEventRecord(m.ev_p2p_ret[rb], so));
                m.flush_stream(so);
                const core::OnDevice om(m.main);
                m.note_err(cudaStreamWaitEvent(mr, m.ev_p2p_ret[rb], 0));
                m.note_err(cudaMemcpyAsync(dst_main + (size_t) r0 * (size_t) d.n_embd, m.d_ret[rb], bytes,
                                           cudaMemcpyDeviceToDevice, mr));
                m.note_err(cudaEventRecord(m.ev_rows[rb], mr));
                m.flush_stream(mr);
            }
            const core::OnDevice op(m.peer);
            m.note_err(cudaEventRecord(done_ev, so));
            m.flush_stream(so);
        };
        if (r > 0) {
            const core::OnDevice od(m.peer);
            m.note_err(cudaMemcpyAsync(m.tok_dev, tok, (size_t) r * 4, cudaMemcpyHostToDevice, ps));
            if (use_reduce) m.note_err(cudaMemcpyAsync(m.pair_dev, pair, (size_t) r * 4, cudaMemcpyHostToDevice, ps));
            m.note_err(cudaMemcpyAsync(m.bounds_dev, bounds, (size_t) nb * 4, cudaMemcpyHostToDevice, ps));
            if (use_reduce) {
                m.note_err(cudaStreamWaitEvent(ps, m.ev_acc_out, 0));
                m.note_err(cudaMemsetAsync(m.d_acc, 0, acc_bytes, ps));
                m.note_err(cudaStreamWaitEvent(ps, m.ev_out[0], 0));
            }
            m.note_err(cudaStreamWaitEvent(ps, m.ev_xq, 0));
            if (!m.p2p_m2p) {
                if (use_reduce) m.note_err(cudaMemcpyAsync(m.w_dev, m.hw, (size_t) w_count * 4, cudaMemcpyHostToDevice, ps));
                if (act_copy > 0) m.note_err(cudaMemcpyAsync(m.d_act, m.hxq, act_copy, cudaMemcpyHostToDevice, ps));
                m.note_err(cudaEventRecord(m.ev_xin, ps));
            }
            m.flush_stream(ps);
        }
        for (size_t gi = 0; gi < groups.size(); ++gi) {
            const Group& g = groups[gi];
            const int sb = sbs[gi];
            if ((int) gi >= prepared) m.stage_group(L, blobs[gi], sb);
            const core::OnDevice od(m.peer);
            if (!g.launches.empty()) m.note_err(cudaStreamWaitEvent(ps, m.ev_staged[sb], 0));
            for (const Cut& l : g.launches) {
                const int b = use_reduce ? 0 : (int) (m.launch++ % (uint64_t) nonreduce_bufs);
                Launch lv;
                lv.stage = m.stage[sb];
                lv.q0 = l.q0;
                lv.n = l.n;
                lv.tok = m.tok_dev + l.r0;
                lv.bounds = m.bounds_dev + l.b0;
                lv.rows = l.rows;
                lv.max_rows = l.max_rows;
                lv.act = m.d_act;
                lv.n_tokens = n_tokens;
                lv.out = m.out[b];
                lv.w_ptrs = m.w_ptrs[sb] + l.q0;
                lv.ident = m.ident;
                lv.scratch = m.h_scratch;
                m.products(L, lv, sb, b, /*wait_out=*/!use_reduce, ps);
                m.note_err(cudaGetLastError());
                if (use_reduce) {
                    for (int q = 0; q < l.n; ++q) {
                        const int32_t er0 = bounds[l.b0 + q], er1 = bounds[l.b0 + q + 1];
                        if (er1 > er0) {
                            kernels::accum_weighted_rows(m.d_acc, m.out[0] + (size_t) er0 * (size_t) d.n_embd,
                                                         m.tok_dev + l.r0 + er0, m.w_dev, m.pair_dev + l.r0 + er0,
                                                         er1 - er0, d.n_embd, ps);
                            m.note_err(cudaGetLastError());
                        }
                    }
                    m.flush_stream(ps);
                } else {
                    m.note_err(cudaEventRecord(m.ev_done[b], ps));
                    m.flush_stream(ps);
                    const size_t bytes = (size_t) l.rows * (size_t) d.n_embd * 4;
                    m.note_err(cudaStreamWaitEvent(so, m.ev_done[b], 0));
                    if (m.p2p_p2m) {
                        return_p2p(dst + (size_t) l.r0 * (size_t) d.n_embd, m.out[b], l.rows, m.ev_out[b]);
                    } else {
                        // the rows out, once the main card has copied the last ones from there
                        m.note_err(cudaStreamWaitEvent(so, m.ev_rows[b], 0));
                        m.note_err(cudaMemcpyAsync(m.hrows[b], m.out[b], bytes, cudaMemcpyDeviceToHost, so));
                        m.note_err(cudaEventRecord(m.ev_out[b], so));
                        m.flush_stream(so);
                        const core::OnDevice om(m.main);
                        m.note_err(cudaStreamWaitEvent(mr, m.ev_out[b], 0));
                        kernels::copy_from_mapped(dst + (size_t) l.r0 * (size_t) d.n_embd, m.hrows[b],
                                                  (int64_t) (bytes / 4), mr);
                        m.note_err(cudaGetLastError());
                        m.note_err(cudaEventRecord(m.ev_rows[b], mr));
                        m.flush_stream(mr);
                    }
                }
            }
            // the staging buffer is free once the group's products are done (or at once, without rows)
            if (g.launches.empty()) {
                m.note_err(cudaEventRecord(m.ev_free[sb], m.s_stage));
                m.flush_stream(m.s_stage);
            } else {
                m.note_err(cudaEventRecord(m.ev_free[sb], ps));
                m.flush_stream(ps);
            }
        }
        if (m.p2p_m2p && r > 0) {
            const core::OnDevice op(m.peer);
            m.note_err(cudaEventRecord(m.ev_xin, ps));
            m.flush_stream(ps);
        }
        if (use_reduce) {
            const core::OnDevice op(m.peer);
            m.note_err(cudaEventRecord(m.ev_done[0], ps));
            m.flush_stream(ps);
            m.note_err(cudaStreamWaitEvent(so, m.ev_done[0], 0));
            if (m.p2p_p2m) {
                return_p2p(acc_dst, m.d_acc, n_tokens, m.ev_acc_out);
            } else {
                // Keep D2H -> copy_from_mapped chunks small (~1024 rows) so return pipelining starts early even when
                // launch_rows is wide.
                const int64_t ret_rows = std::min<int64_t>(d.launch_rows, 1024);
                for (int64_t t0 = 0; t0 < n_tokens; t0 += ret_rows) {
                    const int b = (int) (m.launch++ % (uint64_t) d.bufs);
                    const int64_t nt = std::min<int64_t>(ret_rows, n_tokens - t0);
                    const size_t bytes = (size_t) nt * (size_t) d.n_embd * 4;
                    m.note_err(cudaStreamWaitEvent(so, m.ev_rows[b], 0));
                    m.note_err(cudaMemcpyAsync(m.hrows[b], m.d_acc + (size_t) t0 * (size_t) d.n_embd, bytes,
                                               cudaMemcpyDeviceToHost, so));
                    m.note_err(cudaEventRecord(m.ev_out[b], so));
                    m.flush_stream(so);
                    const core::OnDevice om(m.main);
                    m.note_err(cudaStreamWaitEvent(mr, m.ev_out[b], 0));
                    kernels::copy_from_mapped(acc_dst + (size_t) t0 * (size_t) d.n_embd, m.hrows[b],
                                              (int64_t) (bytes / 4), mr);
                    m.note_err(cudaGetLastError());
                    m.note_err(cudaEventRecord(m.ev_rows[b], mr));
                    m.flush_stream(mr);
                }
                m.note_err(cudaEventRecord(m.ev_acc_out, so));
                m.flush_stream(so);
            }
            m.note_err(cudaGetLastError());
        } else {
            const core::OnDevice op(m.peer);
            m.note_err(cudaGetLastError());
        }
        const core::OnDevice od(m.main);
        m.note_err(cudaEventRecord(m.ev_end, mr));
        m.flush_stream(mr);
        m.note_err(cudaGetLastError());
    });
    return true;
}

bool PeerShare::join(void* stream, std::string& err) {
    m_->drain();
    if (m_->err != cudaSuccess) {
        const cudaError_t e = m_->err;
        m_->err = cudaSuccess;
        err = std::string("peer share: ") + cudaGetErrorString(e);
        return false;
    }
    const core::OnDevice od(m_->main);
    const cudaError_t we = cudaStreamWaitEvent((cudaStream_t) stream, m_->ev_end, 0);
    if (we != cudaSuccess) {
        err = std::string("peer share: ") + cudaGetErrorString(we);
        return false;
    }
    return true;
}

void* PeerShare::done_event() const { return m_ ? (void*) m_->ev_end : nullptr; }
bool PeerShare::p2p_active() const { return m_ && m_->p2p_m2p && (!m_->d.custom_products || m_->p2p_p2m); }

}  // namespace basalt::prefill
