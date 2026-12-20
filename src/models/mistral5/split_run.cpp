// src/models/mistral5/split_run.cpp - see split_run.hpp: the per-card split state, the mapped-pinned hand-off and its
// window generations.
#include "models/mistral5/split_run.hpp"

#include "models/mistral5/model.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/core/window_sync.hpp"

#include <algorithm>
#include <cstring>

namespace basalt::models::mistral5 {

uint64_t split_handoff_streams_bytes(int rows, int n_embd) {
    if (rows <= 0 || n_embd <= 0) return 0;
    return (uint64_t) rows * (uint64_t) kStreams * (uint64_t) n_embd * sizeof(float);
}

uint64_t split_handoff_flag_bytes(int cards) {
    return cards > 0 ? kSplitFlagStride * (uint64_t) cards : 0;
}

uint64_t split_flag_offset_bytes(int index) {
    return index >= 0 ? kSplitFlagStride * (uint64_t) index : 0;
}

uint64_t split_handoff_bytes(int cards, int rows, int n_embd, bool same) {
    if (same || cards < 2) return 0;
    const uint64_t stream = split_handoff_streams_bytes(rows, n_embd);
    if (stream == 0) return 0;
    // n - 1 inter-card buffers and one return buffer.
    return split_handoff_flag_bytes(cards) + (uint64_t) cards * stream;
}

std::vector<int> split_launch_order(int cards, bool same) {
    std::vector<int> order;
    if (cards <= 0) return order;
    order.reserve((size_t) cards);
    if (same) {
        for (int c = 0; c < cards; ++c) order.push_back(c);
    } else {
        for (int c = cards - 1; c >= 0; --c) order.push_back(c);
    }
    return order;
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

uint32_t SplitShared::next_generation() {
    ++gen;
    if (gen == 0) ++gen;
    return gen;
}

SplitShared::~SplitShared() {
    if (!cards.empty()) sync();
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

bool SplitShared::sync() const {
    bool ok = true;
    for (const Card& cd : cards) {
        if (!cd.stream) continue;
        const core::OnDevice on(cd.dev);
        if (cudaStreamSynchronize(cd.stream) != cudaSuccess) ok = false;
    }
    return ok;
}

bool SplitShared::init(const Mistral5Model& m, cudaStream_t main_stream, std::string& err) {
    const int n = m.cards();
    const int rows = m.window_rows();
    same_ = m.split_same();
    cards.assign((size_t) std::max(n, 0), Card{});
    into.assign((size_t) std::max(n, 0), Hand{});
    ret = Hand{};
    for (int c = 0; c < n; ++c) {
        Card& cd = cards[(size_t) c];
        cd.dev = m.card_device(c);
        const core::OnDevice on(cd.dev);
        const auto where = " on CUDA" + std::to_string(cd.dev);
        if (c == 0) {
            cd.stream = main_stream;
        } else {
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
        if (cudaHostAlloc(&io, (size_t) kStage * 2 * (size_t) rows * 4, cudaHostAllocDefault) != cudaSuccess) {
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
            const uint64_t flags = split_handoff_flag_bytes(n);
            ret.flag = reinterpret_cast<uint32_t*>(hb + split_flag_offset_bytes(0));
            ret.flag_dev = reinterpret_cast<uint32_t*>(db + split_flag_offset_bytes(0));
            for (int c = 1; c < n; ++c) {
                Hand& h = into[(size_t) c];
                h.flag = reinterpret_cast<uint32_t*>(hb + split_flag_offset_bytes(c));
                h.flag_dev = reinterpret_cast<uint32_t*>(db + split_flag_offset_bytes(c));
            }
            const uint64_t stream_bytes = split_handoff_streams_bytes(rows, E);
            uint8_t* hs = hb + flags;
            uint8_t* ds = db + flags;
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

bool SplitShared::stage(int card, const int32_t* tokens, int rows, int64_t pos0, std::string& err) {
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
    int32_t* io = cd.io_h + (size_t) slot * 2 * (size_t) w.R;
    for (int i = 0; i < rows; ++i) {
        io[i] = tokens ? tokens[i] : 0;
        io[w.R + i] = (int32_t) (pos0 + i);
    }
    if (cudaMemcpyAsync(w.io, io, (size_t) 2 * (size_t) w.R * 4, cudaMemcpyHostToDevice, cd.stream) != cudaSuccess ||
        cudaEventRecord(cd.stage_ev[slot], cd.stream) != cudaSuccess) {
        cudaGetLastError();
        err = "the split staging copy failed";
        return false;
    }
    return true;
}

}  // namespace basalt::models::mistral5
