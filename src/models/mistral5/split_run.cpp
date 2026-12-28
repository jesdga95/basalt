// src/models/mistral5/split_run.cpp - see split_run.hpp: the per-card split state, the mapped-pinned hand-off and its
// window generations.
#include "models/mistral5/split_run.hpp"

#include "models/mistral5/model.hpp"

#include "basalt/core/card_link.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/elementwise.hpp"
#include <algorithm>
#include <cstring>
#include <map>
#include <utility>

namespace basalt::models::mistral5 {

uint64_t split_handoff_streams_bytes(int rows, int n_embd) {
    if (rows <= 0 || n_embd <= 0) return 0;
    return (uint64_t) rows * (uint64_t) kStreams * (uint64_t) n_embd * sizeof(float);
}

uint64_t split_handoff_bytes(int cards, int rows, int n_embd, bool same) {
    if (same || cards < 2) return 0;
    const uint64_t stream = split_handoff_streams_bytes(rows, n_embd);
    if (stream == 0) return 0;
    // n - 1 inter-card buffers and one return buffer.
    return (uint64_t) cards * stream;
}

int split_prompt_chunk_rows(int requested, const std::vector<int>& card_chunk_rows) {
    if (requested <= 0 || card_chunk_rows.empty()) return 0;
    int rows = requested;
    for (const int n : card_chunk_rows) {
        if (n <= 0) return 0;
        rows = std::min(rows, n);
    }
    return rows;
}

std::vector<int> split_prompt_card_order(int cards) {
    std::vector<int> order;
    if (cards <= 0) return order;
    order.reserve((size_t) cards);
    for (int c = 0; c < cards; ++c) order.push_back(c);
    return order;
}

bool split_prompt_peer_copy(int src_dev, int dst_dev, bool same) { return !same && src_dev != dst_dev; }

uint64_t split_hop_bytes(int rows, int n_embd, SplitHopTransport transport) {
    if (transport == SplitHopTransport::kLegacyMapped) return 0;
    return 4 * split_handoff_streams_bytes(rows, n_embd);
}

int split_prompt_hop_cap_rows(int rows, uint64_t prompt_transport_bytes, int n_embd) {
    if (rows <= 0 || n_embd <= 0 || prompt_transport_bytes == 0) return 0;
    const uint64_t per_row = 4ull * (uint64_t) kStreams * (uint64_t) n_embd * sizeof(float);
    const uint64_t cap = prompt_transport_bytes / per_row;
    return cap >= (uint64_t) rows ? rows : (int) cap;
}

uint64_t split_card_keep_bytes(bool card0_device, int reserve_mib) {
    return kSplitMargin + (card0_device && reserve_mib > 0 ? (uint64_t) reserve_mib * (1ull << 20) : 0);
}
int split_async_slice_count(int rows, int slice) {
    if (rows <= 0 || slice <= 0) return 0;
    return (rows + slice - 1) / slice;
}

int split_async_slice_take(int rows, int offset, int slice) {
    if (rows <= 0 || slice <= 0 || offset < 0 || offset >= rows) return 0;
    return std::min(slice, rows - offset);
}

AsyncHostBounceObserver& async_host_bounce_observer_for_test() {
    static AsyncHostBounceObserver observer;
    return observer;
}

int& async_host_bounce_fail_slice_for_test() {
    static int fail_slice = -1;
    return fail_slice;
}

std::vector<SplitHopTransport>& split_hop_transport_override_for_test() {
    static std::vector<SplitHopTransport> override_hops;
    return override_hops;
}

std::vector<SplitHopTransport> split_hop_policy(const std::vector<int>& devices, bool same,
                                                const std::function<bool(int, int)>& can_peer,
                                                const std::vector<bool>& optional_fits) {
    const size_t n = devices.size();
    std::vector<SplitHopTransport> out(n, SplitHopTransport::kLegacyMapped);
    if (same || n < 2) return out;
    std::map<std::pair<int, int>, bool> cache;
    const auto probe = [&](int a, int b) -> bool {
        if (a == b || !can_peer) return false;
        const std::pair<int, int> key{a, b};
        if (const auto it = cache.find(key); it != cache.end()) return it->second;
        const bool ok = can_peer(a, b);
        cache.emplace(key, ok);
        return ok;
    };
    for (size_t c = 0; c < n; ++c) {
        if (c < optional_fits.size() && !optional_fits[c]) {
            out[c] = SplitHopTransport::kLegacyMapped;
            continue;
        }
        const int src_dev = devices[c];
        const int dst_dev = devices[(c + 1) % n];
        if (src_dev == dst_dev) {
            out[c] = SplitHopTransport::kLegacyMapped;
            continue;
        }
        const bool src_peer = probe(src_dev, dst_dev);
        const bool dst_peer = probe(dst_dev, src_dev);
        out[c] = split_hop_transport(src_dev, dst_dev, false, src_peer, dst_peer);
    }
    return out;
}

namespace {

void destroy_hop(SplitHop& h, int src_dev, int dst_dev) {
    {
        const core::OnDevice on(src_dev);
        for (int i = 0; i < 2; ++i) {
            if (h.ready[i]) {
                (void) cudaEventDestroy(h.ready[i]);
                h.ready[i] = nullptr;
            }
            if (h.pinned[i]) {
                (void) cudaFreeHost(h.pinned[i]);
                h.pinned[i] = nullptr;
            }
        }
    }
    {
        const core::OnDevice on(dst_dev);
        for (int i = 0; i < 2; ++i) {
            if (h.consumed[i]) {
                (void) cudaEventDestroy(h.consumed[i]);
                h.consumed[i] = nullptr;
            }
            if (h.dst_dev[i]) {
                (void) cudaFree(h.dst_dev[i]);
                h.dst_dev[i] = nullptr;
            }
        }
    }
    h.transport = SplitHopTransport::kLegacyMapped;
    h.slot = 0;
    h.bytes = 0;
    (void) cudaGetLastError();
}

bool init_hop(SplitHop& h, int src_dev, int dst_dev, uint64_t bytes, SplitHopTransport transport) {
    destroy_hop(h, src_dev, dst_dev);
    if (transport == SplitHopTransport::kLegacyMapped || bytes == 0) return true;
    h.transport = transport;
    h.bytes = bytes;
    h.slot = 0;
    bool ok = true;
    {
        const core::OnDevice on(src_dev);
        for (int i = 0; i < 2 && ok; ++i) {
            if (cudaEventCreateWithFlags(&h.ready[i], cudaEventDisableTiming) != cudaSuccess) ok = false;
            if (ok && transport == SplitHopTransport::kAsyncMapped) {
                if (cudaHostAlloc((void**) &h.pinned[i], (size_t) bytes, cudaHostAllocPortable) != cudaSuccess)
                    ok = false;
            }
        }
    }
    if (ok) {
        const core::OnDevice on(dst_dev);
        for (int i = 0; i < 2 && ok; ++i) {
            if (cudaEventCreateWithFlags(&h.consumed[i], cudaEventDisableTiming) != cudaSuccess) ok = false;
            if (ok && transport == SplitHopTransport::kPeer &&
                cudaMalloc(&h.dst_dev[i], (size_t) bytes) != cudaSuccess) ok = false;
        }
    }
    if (!ok) {
        destroy_hop(h, src_dev, dst_dev);
        return false;
    }
    return true;
}

/// Device bytes a hop allocates on its destination card: two kPeer staging
/// slots, none for kAsyncMapped (pinned host only) or kLegacyMapped.
uint64_t hop_dst_device_bytes(SplitHopTransport transport, uint64_t bytes) {
    return transport == SplitHopTransport::kPeer ? 2 * bytes : 0;
}

}  // namespace

SplitShared::~SplitShared() {
    if (!cards.empty()) sync();
    const int n = (int) cards.size();
    for (int c = 0; c < n; ++c) {
        const int dst = (c + 1) % n;
        if (c < (int) window_hops.size()) destroy_hop(window_hops[(size_t) c], cards[(size_t) c].dev, cards[(size_t) dst].dev);
        if (c < (int) prompt_hops.size()) destroy_hop(prompt_hops[(size_t) c], cards[(size_t) c].dev, cards[(size_t) dst].dev);
    }
    window_hops.clear();
    prompt_hops.clear();
    for (Card& cd : cards) {
        const core::OnDevice on(cd.dev);
        for (cudaEvent_t e : cd.stage_ev)
            if (e) cudaEventDestroy(e);
        if (cd.fork_ev) cudaEventDestroy(cd.fork_ev);
        if (cd.join_ev) cudaEventDestroy(cd.join_ev);
        if (cd.done) cudaEventDestroy(cd.done);
        if (cd.side) cudaStreamDestroy(cd.side);
        if (cd.own_stream && cd.stream) cudaStreamDestroy(cd.stream);
        for (void* p : cd.bufs)
            if (p) cudaFree(p);
        if (cd.io_h) cudaFreeHost(cd.io_h);
    }
    if (!cards.empty()) {
        const core::OnDevice on(cards[0].dev);
        for (void* p : host)
            if (p) cudaFreeHost(p);
    }
}

bool SplitShared::sync_all() const {
    bool ok = true;
    for (const Card& cd : cards) {
        const core::OnDevice on(cd.dev);
        if (cd.stream && cudaStreamSynchronize(cd.stream) != cudaSuccess) ok = false;
        if (cd.side && cudaStreamSynchronize(cd.side) != cudaSuccess) ok = false;
    }
    return ok;
}

bool SplitShared::sync() const { return sync_all(); }

bool SplitShared::init(const Mistral5Model& m, cudaStream_t main_stream, std::string& err) {
    const int n = m.cards();
    const int rows = m.window_rows();
    same_ = m.split_same();
    cards.assign((size_t) std::max(n, 0), Card{});
    into.assign((size_t) std::max(n, 0), Hand{});
    ret = Hand{};
    window_hops.assign((size_t) std::max(n, 0), SplitHop{});
    prompt_hops.assign((size_t) std::max(n, 0), SplitHop{});
    prompt_legacy_src_.assign((size_t) std::max(n, 0), nullptr);
    prompt_optional_fits_.assign((size_t) std::max(n, 0), false);
    prompt_transport_budget_.assign((size_t) std::max(n, 0), 0);
    prompt_attempted_bytes_.assign((size_t) std::max(n, 0), 0);
    reserve_mib_ = 0;
    window_rows_ = rows;
    n_embd_ = (int) m.geo().n_embd;
    for (int c = 0; c < n; ++c) {
        Card& cd = cards[(size_t) c];
        cd.dev = m.card_device(c);
        const core::OnDevice on(cd.dev);
        const auto where = " on CUDA" + std::to_string(cd.dev);
        if (c == 0) {
            cd.stream = main_stream;
        } else {
            if (same_ && c > 0) {
                // No stream, side stream, fork/join events or Work of its own: every
                // range runs on card 0's stream/Work, and body_range borrows card 0's
                // side stream and fork/join events for the fork. sync_all()/the
                // destructor drain card 0's side, so no actual side stream is left
                // writing when buffers are released.
                if (cudaEventCreateWithFlags(&cd.done, cudaEventDisableTiming) != cudaSuccess) {
                    cudaGetLastError();
                    err = "cannot create an event" + where;
                    return false;
                }
                continue;
            }
            if (cudaStreamCreateWithFlags(&cd.stream, cudaStreamNonBlocking) != cudaSuccess) {
                cudaGetLastError();
                err = "cannot create a stream" + where;
                return false;
            }
            cd.own_stream = true;
        }
        int prio_least = 0, prio_greatest = 0;
        if (cudaDeviceGetStreamPriorityRange(&prio_least, &prio_greatest) != cudaSuccess) {
            cudaGetLastError();
            prio_greatest = 0;
        }
        if (cudaStreamCreateWithPriority(&cd.side, cudaStreamNonBlocking, prio_greatest) != cudaSuccess ||
            cudaEventCreateWithFlags(&cd.fork_ev, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&cd.join_ev, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&cd.done, cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            err = "cannot create an event" + where;
            return false;
        }
        for (cudaEvent_t& e : cd.stage_ev)
            if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
                cudaGetLastError();
                err = "cannot create an event" + where;
                return false;
            }
        if (!work_layout_for_card(cd.work, m.geo(), c, rows, m.context(), &cd.bufs, nullptr)) {
            cudaGetLastError();
            err = "out of device memory for the split's card scratch" + where;
            return false;
        }
        void* io = nullptr;
        if (cudaHostAlloc(&io, (size_t) kStage * 3 * (size_t) rows * 4, cudaHostAllocDefault) != cudaSuccess) {
            cudaGetLastError();
            err = "cannot pin the split's staging" + where;
            return false;
        }
        cd.io_h = static_cast<int32_t*>(io);
    }
    if (!same_ && n >= 2) {
        const int E = (int) m.geo().n_embd;
        const uint64_t bytes = split_handoff_bytes(n, rows, E, false);
        if (bytes > 0) {
            const core::OnDevice on(m.card_device(0));
            void* p = nullptr;
            if (cudaHostAlloc(&p, (size_t) bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
                cudaGetLastError();
                err = "out of page-locked memory for the split's hand-off";
                return false;
            }
            host.push_back(p);
            std::memset(p, 0, (size_t) bytes);
            void* d = nullptr;
            if (cudaHostGetDevicePointer(&d, p, 0) != cudaSuccess) {
                cudaGetLastError();
                err = "the split's hand-off is not mapped";
                return false;
            }
            uint8_t* hb = static_cast<uint8_t*>(p);
            uint8_t* db = static_cast<uint8_t*>(d);
            const uint64_t stream_bytes = split_handoff_streams_bytes(rows, E);
            uint8_t* hs = hb;
            uint8_t* ds = db;
            for (int c = 1; c < n; ++c) {
                Hand& h = into[(size_t) c];
                h.streams = reinterpret_cast<float*>(hs);
                h.streams_dev = reinterpret_cast<float*>(ds);
                hs += stream_bytes;
                ds += stream_bytes;
            }
            ret.streams = reinterpret_cast<float*>(hs);
            ret.streams_dev = reinterpret_cast<float*>(ds);
        }
    }
    return true;
}

bool SplitShared::init_optional_hops(const Mistral5Model& m, std::string& err) {
    (void) err;
    const int n = (int) cards.size();
    reserve_mib_ = m.reserve_mib();
    if (same_ || n < 2 || window_rows_ <= 0 || n_embd_ <= 0) return true;
    const SplitOptionalPlan& opt = m.split_optional_plan();
    prompt_optional_fits_.assign((size_t) n, false);
    prompt_transport_budget_.assign((size_t) n, 0);
    prompt_attempted_bytes_.assign((size_t) n, 0);
    std::vector<bool> window_fits((size_t) n, false);
    if (opt.cards.size() == (size_t) n) {
        for (int c = 0; c < n; ++c) {
            window_fits[(size_t) c] = opt.cards[(size_t) c].window_transport > 0;
            prompt_transport_budget_[(size_t) c] = opt.cards[(size_t) c].prompt_transport;
            prompt_optional_fits_[(size_t) c] = prompt_transport_budget_[(size_t) c] > 0;
        }
    }
    std::vector<int> devs((size_t) n, 0);
    for (int c = 0; c < n; ++c) devs[(size_t) c] = cards[(size_t) c].dev;
    const uint64_t stream_bytes = split_handoff_streams_bytes(window_rows_, n_embd_);
    std::vector<SplitHopTransport> policy = split_hop_policy(
        devs, same_, [](int a, int b) { return core::can_access_peer(a, b); }, window_fits);
    const auto& override_hops = split_hop_transport_override_for_test();
    if (override_hops.size() == (size_t) n) {
        for (int c = 0; c < n; ++c) {
            if (!window_fits[(size_t) c]) {
                policy[(size_t) c] = SplitHopTransport::kLegacyMapped;
                continue;
            }
            SplitHopTransport want = override_hops[(size_t) c];
            const int dst = (c + 1) % n;
            if (want == SplitHopTransport::kPeer && devs[(size_t) c] != devs[(size_t) dst] &&
                !(core::can_access_peer(devs[(size_t) c], devs[(size_t) dst]) &&
                  core::can_access_peer(devs[(size_t) dst], devs[(size_t) c]))) {
                want = SplitHopTransport::kAsyncMapped;
            }
            policy[(size_t) c] = want;
        }
    }
    std::map<int, uint64_t> dev_reserved;
    for (int c = 0; c < n; ++c) {
        const int src_dev = devs[(size_t) c];
        const int dst_dev = devs[(size_t) ((c + 1) % n)];
        const SplitHopTransport tr = policy[(size_t) c];
        if (tr != SplitHopTransport::kLegacyMapped && stream_bytes > 0) {
            const uint64_t dst_extra = hop_dst_device_bytes(tr, stream_bytes);
            const uint64_t src_free = core::card_free_bytes(src_dev);
            const uint64_t dst_free = core::card_free_bytes(dst_dev);
            const uint64_t src_need = split_card_keep_bytes(!cards.empty() && src_dev == cards[0].dev, reserve_mib_) +
                                      dev_reserved[src_dev];
            const uint64_t dst_need = split_card_keep_bytes(!cards.empty() && dst_dev == cards[0].dev, reserve_mib_) +
                                      dev_reserved[dst_dev] + dst_extra;
            if (src_free <= src_need || dst_free <= dst_need ||
                !init_hop(window_hops[(size_t) c], src_dev, dst_dev, stream_bytes, tr)) {
                window_hops[(size_t) c].transport = SplitHopTransport::kLegacyMapped;
            } else {
                dev_reserved[dst_dev] += dst_extra;
            }
        }
    }
    return true;
}

bool SplitShared::stage(int card, const int32_t* tokens, int rows, int64_t pos0, std::string& err, int adapter_idx) {
    if (card < 0 || card >= (int) cards.size()) {
        err = "a split window named a missing card";
        return false;
    }
    Card& cd = cards[(size_t) card];
    Work& w = cd.work;
    if (rows < 0 || rows > w.R) {
        err = "a split window has more rows than the card's scratch";
        return false;
    }
    const int slot = (int) (cd.stage_n++ % (uint64_t) kStage);
    if (core::window_sync::host_sync(cd.stage_ev[slot]) != cudaSuccess) {
        err = "the split staging failed";
        return false;
    }
    int32_t* io = cd.io_h + (size_t) slot * 3 * (size_t) w.R;
    for (int i = 0; i < rows; ++i) {
        io[i] = tokens ? tokens[i] : 0;
        io[w.R + i] = (int32_t) (pos0 + i);
    }
    if (adapter_idx >= 0) std::fill_n(io + 2 * w.R, w.R, adapter_idx);
    if (cudaMemcpyAsync(w.io, io, (size_t) (adapter_idx >= 0 ? 3 : 2) * (size_t) w.R * 4, cudaMemcpyHostToDevice, cd.stream) != cudaSuccess ||
        cudaEventRecord(cd.stage_ev[slot], cd.stream) != cudaSuccess) {
        cudaGetLastError();
        err = "the split staging copy failed";
        return false;
    }
    return true;
}

SplitHopTransport SplitShared::window_hop_transport(int src_card) const {
    if (src_card < 0 || src_card >= (int) window_hops.size()) return SplitHopTransport::kLegacyMapped;
    return window_hops[(size_t) src_card].transport;
}

SplitHopTransport SplitShared::prompt_hop_transport(int src_card) const {
    if (src_card < 0 || src_card >= (int) prompt_hops.size()) return SplitHopTransport::kLegacyMapped;
    return prompt_hops[(size_t) src_card].transport;
}

bool SplitShared::ensure_prompt_hops(int rows, std::string& err) {
    (void) err;
    const int n = (int) cards.size();
    if (same_ || n < 2 || rows <= 0 || n_embd_ <= 0) return true;
    std::vector<int> devs((size_t) n, 0);
    for (int c = 0; c < n; ++c) devs[(size_t) c] = cards[(size_t) c].dev;
    std::vector<SplitHopTransport> policy = split_hop_policy(
        devs, same_, [](int a, int b) { return core::can_access_peer(a, b); }, prompt_optional_fits_);
    const auto& override_hops = split_hop_transport_override_for_test();
    if (override_hops.size() == (size_t) n) {
        for (int c = 0; c < n; ++c) {
            if (c >= (int) prompt_transport_budget_.size() || prompt_transport_budget_[(size_t) c] == 0 ||
                c >= (int) prompt_optional_fits_.size() || !prompt_optional_fits_[(size_t) c]) {
                policy[(size_t) c] = SplitHopTransport::kLegacyMapped;
                continue;
            }
            SplitHopTransport want = override_hops[(size_t) c];
            const int dst = (c + 1) % n;
            if (want == SplitHopTransport::kPeer && devs[(size_t) c] != devs[(size_t) dst] &&
                !(core::can_access_peer(devs[(size_t) c], devs[(size_t) dst]) &&
                  core::can_access_peer(devs[(size_t) dst], devs[(size_t) c]))) {
                want = SplitHopTransport::kAsyncMapped;
            }
            policy[(size_t) c] = want;
        }
    }
    // Per-hop desired size: kPeer hops hold a full chunk (capped by the planned
    // prompt_transport budget); kAsyncMapped hops hold only one slice, since
    // copy_host_async moves the chunk in kSplitAsyncSliceRows slices. Rows
    // above a peer hop's cap stay on the legacy-mapped fallback in
    // send/recv_prompt_hop (bytes > h.bytes), so a larger chunk never
    // allocates past the plan or into card 0's reserve.
    std::vector<uint64_t> desired((size_t) n, 0);
    for (int c = 0; c < n; ++c) {
        const uint64_t budget = c < (int) prompt_transport_budget_.size() ? prompt_transport_budget_[(size_t) c] : 0;
        if (budget == 0 || policy[(size_t) c] == SplitHopTransport::kLegacyMapped) continue;
        if (policy[(size_t) c] == SplitHopTransport::kAsyncMapped) {
            const uint64_t slice_bytes =
                split_handoff_streams_bytes(std::min(rows, kSplitAsyncSliceRows), n_embd_);
            desired[(size_t) c] = slice_bytes <= budget ? slice_bytes : 0;
        } else {
            desired[(size_t) c] = split_handoff_streams_bytes(split_prompt_hop_cap_rows(rows, budget, n_embd_), n_embd_);
        }
    }
    if ((int) prompt_hops.size() == n && (int) prompt_attempted_bytes_.size() == n) {
        bool need = false;
        for (int c = 0; c < n && !need; ++c)
            // A different desired size retries even if a larger size was
            // attempted and fell back: a smaller chunk may fit.
            need = desired[(size_t) c] > 0 && prompt_hops[(size_t) c].bytes < desired[(size_t) c] &&
                   prompt_attempted_bytes_[(size_t) c] != desired[(size_t) c];
        if (!need) return true;
    }
    // Drain all card streams before reallocating prompt hop rings.
    if (!sync()) {
        err = "the split prompt's stream sync failed before transport reallocation";
        return false;
    }
    for (int c = 0; c < n; ++c) {
        const int dst = (c + 1) % n;
        if (c < (int) prompt_hops.size())
            destroy_hop(prompt_hops[(size_t) c], cards[(size_t) c].dev, cards[(size_t) dst].dev);
    }
    prompt_hops.assign((size_t) n, SplitHop{});
    prompt_attempted_bytes_.assign((size_t) n, 0);
    std::map<int, uint64_t> dev_reserved;
    for (int c = 0; c < n; ++c) {
        prompt_attempted_bytes_[(size_t) c] = desired[(size_t) c];
        const int src_dev = devs[(size_t) c];
        const int dst_dev = devs[(size_t) ((c + 1) % n)];
        const SplitHopTransport tr = policy[(size_t) c];
        const uint64_t bytes = desired[(size_t) c];
        if (tr == SplitHopTransport::kLegacyMapped || bytes == 0) continue;
        // hop_dst_device_bytes charges kPeer destination buffers to dst_dev
        // and returns 0 for kAsyncMapped: its one-slice desired is pinned host
        // staging, not destination device bytes (as the planner charges it).
        const uint64_t dst_extra = hop_dst_device_bytes(tr, bytes);
        const uint64_t src_free = core::card_free_bytes(src_dev);
        const uint64_t dst_free = core::card_free_bytes(dst_dev);
        const uint64_t src_need = split_card_keep_bytes(!cards.empty() && src_dev == cards[0].dev, reserve_mib_) +
                                 dev_reserved[src_dev];
        const uint64_t dst_need = split_card_keep_bytes(!cards.empty() && dst_dev == cards[0].dev, reserve_mib_) +
                                 dev_reserved[dst_dev] + dst_extra;
        if (src_free <= src_need || dst_free <= dst_need ||
            !init_hop(prompt_hops[(size_t) c], src_dev, dst_dev, bytes, tr)) {
            prompt_hops[(size_t) c].transport = SplitHopTransport::kLegacyMapped;
        } else {
            dev_reserved[dst_dev] += dst_extra;
        }
    }
    return true;
}

bool SplitShared::send_window_hop(int src_card, const float* src_streams, int rows, cudaStream_t src_stream, std::string& err) {
    const int n = (int) cards.size();
    if (src_card < 0 || src_card >= n) {
        err = "mistral5: invalid split hop source card";
        return false;
    }
    const int dst_card = (src_card + 1) % n;
    const int64_t elems = (int64_t) rows * (int64_t) kStreams * (int64_t) n_embd_;
    const size_t bytes = (size_t) elems * sizeof(float);
    SplitHop& h = window_hops[(size_t) src_card];
    if (h.transport == SplitHopTransport::kLegacyMapped) {
        const Hand& out = dst_card == 0 ? ret : into[(size_t) dst_card];
        basalt::kernels::copy_from_mapped(out.streams_dev, src_streams, elems, (void*) src_stream);
        if (const cudaError_t e = cudaEventRecord(cards[(size_t) src_card].done, src_stream); e != cudaSuccess) {
            err = std::string("mistral5: the split window's card ") + std::to_string(src_card) +
                  " event failed: " + cudaGetErrorString(e);
            return false;
        }
        return true;
    }
    const int s = h.slot & 1;
    if (const cudaError_t e = cudaStreamWaitEvent(src_stream, h.consumed[s], 0); e != cudaSuccess) {
        err = std::string("mistral5: split hop ") + std::to_string(src_card) +
              " consumed wait failed: " + cudaGetErrorString(e);
        return false;
    }
    if (h.transport == SplitHopTransport::kPeer) {
        basalt::kernels::copy_peer(h.dst_dev[s], src_streams, elems, (void*) src_stream);
        if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
            err = std::string("mistral5: split hop ") + std::to_string(src_card) +
                  " copy_peer failed: " + cudaGetErrorString(e);
            return false;
        }
    } else {
        if (const cudaError_t e = cudaMemcpyAsync(h.pinned[s], src_streams, bytes, cudaMemcpyDeviceToHost, src_stream);
            e != cudaSuccess) {
            err = std::string("mistral5: split hop ") + std::to_string(src_card) +
                  " async D2H failed: " + cudaGetErrorString(e);
            return false;
        }
    }
    if (const cudaError_t e = cudaEventRecord(h.ready[s], src_stream); e != cudaSuccess) {
        err = std::string("mistral5: split hop ") + std::to_string(src_card) +
              " ready event failed: " + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool SplitShared::recv_window_hop(int src_card, float* dst_streams, int rows, cudaStream_t dst_stream, std::string& err) {
    const int n = (int) cards.size();
    if (src_card < 0 || src_card >= n) {
        err = "mistral5: invalid split hop source card";
        return false;
    }
    const int dst_card = (src_card + 1) % n;
    const int64_t elems = (int64_t) rows * (int64_t) kStreams * (int64_t) n_embd_;
    const size_t bytes = (size_t) elems * sizeof(float);
    SplitHop& h = window_hops[(size_t) src_card];
    if (h.transport == SplitHopTransport::kLegacyMapped) {
        if (const cudaError_t e = cudaStreamWaitEvent(dst_stream, cards[(size_t) src_card].done, 0); e != cudaSuccess) {
            err = std::string("mistral5: the split window's wait for card ") + std::to_string(src_card) +
                  " failed: " + cudaGetErrorString(e);
            return false;
        }
        const Hand& in_h = dst_card == 0 ? ret : into[(size_t) dst_card];
        basalt::kernels::copy_from_mapped(dst_streams, in_h.streams_dev, elems, (void*) dst_stream);
        return true;
    }
    const int s = h.slot & 1;
    if (const cudaError_t e = cudaStreamWaitEvent(dst_stream, h.ready[s], 0); e != cudaSuccess) {
        err = std::string("mistral5: split hop ") + std::to_string(src_card) +
              " ready wait failed: " + cudaGetErrorString(e);
        return false;
    }
    if (h.transport == SplitHopTransport::kPeer) {
        if (const cudaError_t e = cudaMemcpyAsync(dst_streams, h.dst_dev[s], bytes, cudaMemcpyDeviceToDevice, dst_stream);
            e != cudaSuccess) {
            err = std::string("mistral5: split hop ") + std::to_string(src_card) +
                  " dst D2D failed: " + cudaGetErrorString(e);
            return false;
        }
    } else {
        if (const cudaError_t e = cudaMemcpyAsync(dst_streams, h.pinned[s], bytes, cudaMemcpyHostToDevice, dst_stream);
            e != cudaSuccess) {
            err = std::string("mistral5: split hop ") + std::to_string(src_card) +
                  " async H2D failed: " + cudaGetErrorString(e);
            return false;
        }
    }
    if (const cudaError_t e = cudaEventRecord(h.consumed[s], dst_stream); e != cudaSuccess) {
        err = std::string("mistral5: split hop ") + std::to_string(src_card) +
              " consumed event failed: " + cudaGetErrorString(e);
        return false;
    }
    h.slot = (h.slot + 1) & 1;
    return true;
}

bool SplitShared::send_prompt_hop(int src_card, const float* src_streams, int rows, cudaStream_t src_stream, std::string& err) {
    const int n = (int) cards.size();
    if (src_card < 0 || src_card >= n) {
        err = "mistral5: invalid split prompt hop source card";
        return false;
    }
    const int64_t elems = (int64_t) rows * (int64_t) kStreams * (int64_t) n_embd_;
    const size_t bytes = (size_t) elems * sizeof(float);
    SplitHop& h = prompt_hops[(size_t) src_card];
    if (h.transport == SplitHopTransport::kLegacyMapped || (uint64_t) bytes > h.bytes) {
        prompt_legacy_src_[(size_t) src_card] = src_streams;
        if (const cudaError_t e = cudaEventRecord(cards[(size_t) src_card].done, src_stream); e != cudaSuccess) {
            err = "the split prompt's card hand-off event failed";
            return false;
        }
        return true;
    }
    const int s = h.slot & 1;
    if (const cudaError_t e = cudaStreamWaitEvent(src_stream, h.consumed[s], 0); e != cudaSuccess) {
        err = "the split prompt's hop consumed wait failed";
        return false;
    }
    if (h.transport == SplitHopTransport::kPeer) {
        basalt::kernels::copy_peer(h.dst_dev[s], src_streams, elems, (void*) src_stream);
        if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
            err = "the split prompt's copy_peer failed";
            return false;
        }
    } else {
        if (const cudaError_t e = cudaMemcpyAsync(h.pinned[s], src_streams, bytes, cudaMemcpyDeviceToHost, src_stream);
            e != cudaSuccess) {
            err = "the split prompt's async D2H failed";
            return false;
        }
    }
    if (const cudaError_t e = cudaEventRecord(h.ready[s], src_stream); e != cudaSuccess) {
        err = "the split prompt's hop ready event failed";
        return false;
    }
    return true;
}

bool SplitShared::recv_prompt_hop(int src_card, float* dst_streams, int rows, cudaStream_t dst_stream, std::string& err) {
    const int n = (int) cards.size();
    if (src_card < 0 || src_card >= n) {
        err = "mistral5: invalid split prompt hop source card";
        return false;
    }
    const int dst_card = (src_card + 1) % n;
    const int64_t elems = (int64_t) rows * (int64_t) kStreams * (int64_t) n_embd_;
    const size_t bytes = (size_t) elems * sizeof(float);
    SplitHop& h = prompt_hops[(size_t) src_card];
    if (h.transport == SplitHopTransport::kLegacyMapped || (uint64_t) bytes > h.bytes) {
        if (const cudaError_t e = cudaStreamWaitEvent(dst_stream, cards[(size_t) src_card].done, 0); e != cudaSuccess) {
            err = "the split prompt's card hand-off wait failed";
            return false;
        }
        const int src_dev = cards[(size_t) src_card].dev;
        const int dst_dev = cards[(size_t) dst_card].dev;
        const float* src_streams = prompt_legacy_src_[(size_t) src_card];
        if (!src_streams) {
            err = "the split prompt's legacy source is missing";
            return false;
        }
        if (!split_prompt_peer_copy(src_dev, dst_dev, same_)) {
            if (cudaMemcpyAsync(dst_streams, src_streams, bytes, cudaMemcpyDeviceToDevice, dst_stream) != cudaSuccess) {
                cudaGetLastError();
                err = "the split prompt's stream hand-off failed";
                return false;
            }
            return true;
        }
        Hand& hand = dst_card == 0 ? ret : into[(size_t) dst_card];
        if (!hand.streams) {
            err = "the split prompt's mapped hand-off buffer is missing";
            return false;
        }
        const int64_t per_row = (int64_t) kStreams * (int64_t) n_embd_;
        const int slice = std::max(1, window_rows_);
        int prev = 0;
        if (cudaGetDevice(&prev) != cudaSuccess) {
            cudaGetLastError();
            err = "the split prompt's device query failed";
            return false;
        }
        bool ok = true;
        cudaSetDevice(src_dev);
        if (cudaStreamSynchronize(cards[(size_t) src_card].stream) != cudaSuccess) {
            cudaGetLastError();
            ok = false;
        }
        for (int r = 0; ok && r < rows; r += slice) {
            const int take = std::min(slice, rows - r);
            const size_t sb = (size_t) take * (size_t) per_row * sizeof(float);
            cudaSetDevice(src_dev);
            if (cudaMemcpy(hand.streams, src_streams + (size_t) r * (size_t) per_row, sb, cudaMemcpyDeviceToHost) != cudaSuccess) {
                cudaGetLastError();
                ok = false;
                break;
            }
            cudaSetDevice(dst_dev);
            if (cudaMemcpyAsync(dst_streams + (size_t) r * (size_t) per_row, hand.streams, sb, cudaMemcpyHostToDevice, dst_stream) != cudaSuccess ||
                cudaStreamSynchronize(dst_stream) != cudaSuccess) {
                cudaGetLastError();
                ok = false;
                break;
            }
        }
        cudaSetDevice(prev);
        if (!ok) {
            err = "the split prompt's stream hand-off failed";
            return false;
        }
        return true;
    }
    const int s = h.slot & 1;
    if (const cudaError_t e = cudaStreamWaitEvent(dst_stream, h.ready[s], 0); e != cudaSuccess) {
        err = "the split prompt's hop ready wait failed";
        return false;
    }
    if (h.transport == SplitHopTransport::kPeer) {
        if (const cudaError_t e = cudaMemcpyAsync(dst_streams, h.dst_dev[s], bytes, cudaMemcpyDeviceToDevice, dst_stream);
            e != cudaSuccess) {
            err = "the split prompt's dst D2D failed";
            return false;
        }
    } else {
        if (const cudaError_t e = cudaMemcpyAsync(dst_streams, h.pinned[s], bytes, cudaMemcpyHostToDevice, dst_stream);
            e != cudaSuccess) {
            err = "the split prompt's async H2D failed";
            return false;
        }
    }
    if (const cudaError_t e = cudaEventRecord(h.consumed[s], dst_stream); e != cudaSuccess) {
        err = "the split prompt's hop consumed event failed";
        return false;
    }
    h.slot = (h.slot + 1) & 1;
    return true;
}
bool SplitShared::prompt_hop_uses_async_staging(int src_card, int rows) const {
    if (src_card < 0 || src_card >= (int) prompt_hops.size() || rows <= 0 || n_embd_ <= 0) return false;
    const SplitHop& h = prompt_hops[(size_t) src_card];
    if (h.transport != SplitHopTransport::kAsyncMapped) return false;
    // copy_host_async moves one slice at a time, so one slice's bytes suffice
    // regardless of the chunk's total rows.
    const uint64_t slice_bytes = split_handoff_streams_bytes(std::min(rows, kSplitAsyncSliceRows), n_embd_);
    return h.bytes >= slice_bytes && h.bytes > 0;
}

bool SplitShared::copy_host_async(SplitHop& hop, float* dst, int dst_dev, const float* src, int src_dev,
                                 cudaStream_t src_stream, int rows, int slice, cudaStream_t dst_stream,
                                 std::string& err) {
    // Only tests arm the global observer; production calls record into a
    // stack dummy so test-only state is not mutated on every hop.
    AsyncHostBounceObserver& global_observer = async_host_bounce_observer_for_test();
    AsyncHostBounceObserver local_observer;
    AsyncHostBounceObserver& observer = global_observer.active ? global_observer : local_observer;
    observer.slices_run = 0;
    ++observer.calls;
    // Every cudaStreamSynchronize in this function goes through this wrapper, so the
    // observer sees actual sync calls (slice-loop vs drain).
    const auto observed_sync = [&](cudaStream_t stream, int dev, bool drain) -> cudaError_t {
        if (dev >= 0) {
            const core::OnDevice on(dev);
            observer.record_stream_sync(drain);
            return cudaStreamSynchronize(stream);
        }
        observer.record_stream_sync(drain);
        return cudaStreamSynchronize(stream);
    };
    const auto drain = [&]() {
        // Drain both streams unconditionally, even when err is already set (the normal
        // state after fail()): a skipped drain would leave enqueued work in flight.
        // Use the returned cudaError_t, not a later cudaGetLastError(), and preserve
        // the first error if a drain sync also fails.
        cudaError_t first = cudaSuccess;
        if (src_stream) {
            const cudaError_t e = observed_sync(src_stream, src_dev, true);
            if (e != cudaSuccess && first == cudaSuccess) first = e;
        }
        if (dst_stream) {
            const cudaError_t e = observed_sync(dst_stream, dst_dev, true);
            if (e != cudaSuccess && first == cudaSuccess) first = e;
        }
        if (first != cudaSuccess && err.empty())
            err = "the split prompt's async host staging drain failed: " + std::string(cudaGetErrorString(first));
    };
    const auto fail = [&](const std::string& msg) {
        if (err.empty()) err = msg;
        drain();
        return false;
    };
    if (!src || !dst || !src_stream || !dst_stream || src_dev < 0 || dst_dev < 0 || rows <= 0 || slice <= 0 ||
        n_embd_ <= 0 || hop.transport != SplitHopTransport::kAsyncMapped || hop.bytes == 0) {
        return fail("the split prompt's async host staging has invalid arguments");
    }
    for (int i = 0; i < 2; ++i) {
        if (!hop.pinned[i] || !hop.ready[i] || !hop.consumed[i]) {
            return fail("the split prompt's async host staging hop is not allocated");
        }
    }
    const int64_t per_row = (int64_t) kStreams * (int64_t) n_embd_;
    const int max_take = std::min(slice, rows);
    if ((uint64_t) max_take * (uint64_t) per_row * sizeof(float) > hop.bytes) {
        return fail("the split prompt's async host staging slice exceeds the hop allocation");
    }
    const int slices = split_async_slice_count(rows, slice);
    int slot = hop.slot & 1;
    for (int index = 0; index < slices; ++index) {
        const int offset = index * slice;
        const int take = split_async_slice_take(rows, offset, slice);
        const size_t bytes = (size_t) take * (size_t) per_row * sizeof(float);
        const float* src_slice = src + (size_t) offset * (size_t) per_row;
        float* dst_slice = dst + (size_t) offset * (size_t) per_row;
        {
            const core::OnDevice on(src_dev);
            if (const cudaError_t e = cudaStreamWaitEvent(src_stream, hop.consumed[slot], 0); e != cudaSuccess)
                return fail("the split prompt's async host staging consumed wait failed: " +
                            std::string(cudaGetErrorString(e)));
            if (const cudaError_t e = cudaMemcpyAsync(hop.pinned[slot], src_slice, bytes, cudaMemcpyDeviceToHost,
                                                      src_stream);
                e != cudaSuccess)
                return fail("the split prompt's async host staging D2H failed: " +
                            std::string(cudaGetErrorString(e)));
            if (async_host_bounce_fail_slice_for_test() == index)
                return fail("the split prompt's async host staging failed (injected event/copy failure on slice " +
                            std::to_string(index) + ")");
            if (const cudaError_t e = cudaEventRecord(hop.ready[slot], src_stream); e != cudaSuccess)
                return fail("the split prompt's async host staging ready event failed: " +
                            std::string(cudaGetErrorString(e)));
        }
        {
            const core::OnDevice on(dst_dev);
            if (const cudaError_t e = cudaStreamWaitEvent(dst_stream, hop.ready[slot], 0); e != cudaSuccess)
                return fail("the split prompt's async host staging ready wait failed: " +
                            std::string(cudaGetErrorString(e)));
            if (const cudaError_t e = cudaMemcpyAsync(dst_slice, hop.pinned[slot], bytes,
                                                      cudaMemcpyHostToDevice, dst_stream);
                e != cudaSuccess)
                return fail("the split prompt's async host staging H2D failed: " +
                            std::string(cudaGetErrorString(e)));
            if (const cudaError_t e = cudaEventRecord(hop.consumed[slot], dst_stream); e != cudaSuccess)
                return fail("the split prompt's async host staging consumed event failed: " +
                            std::string(cudaGetErrorString(e)));
        }
        slot = (slot + 1) & 1;
        hop.slot = slot;
        observer.slices_run = index + 1;
        ++observer.total_slices;
    }
    return true;
}

}  // namespace basalt::models::mistral5
