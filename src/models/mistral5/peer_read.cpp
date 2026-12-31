// src/models/mistral5/peer_read.cpp - slot-ordered peer prefill (whos-json through 9c05aceb29).
#include "models/mistral5/prompt.hpp"

#include "basalt/core/device_take.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>

namespace basalt::models::mistral5 {

namespace bk = basalt::kernels;
namespace mx = basalt::prefill::mxfp8;

void copy_peer_read_rows(const float* src, const int32_t* ids_peer, int pairs, int width, float* dst, void* stream);

namespace {

// One bounce already pinned by the session per session. A layer's inputs, two ID masks,
// two pointer tables, then exactly one FP32 row for every (token, original slot).
struct Mailbox {
    size_t act, ids, tables, out, bytes;
    Mailbox(const Geometry& g, int rows, size_t metadata = 0) {
        act = mx::act_bytes(rows, g.n_latent);
        ids = (size_t) rows * g.n_used * sizeof(int32_t);
        tables = 2ull * g.n_expert * sizeof(unsigned long long);
        out = (act + (metadata ? ids + metadata : 2 * ids) + tables + 255) & ~size_t(255);
        bytes = out + (size_t) rows * g.n_used * g.n_latent * sizeof(float);
    }
};

bool sm120(int device) {
    int major = 0, minor = 0;
    return cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess &&
           cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) == cudaSuccess &&
           major == 12 && minor == 0;
}

}  // namespace

// Two upload banks per card. The first products use resident or previously staged
// weights, the next products need bank zero, and only the last need bank one.
struct PromptPath::PeerRead::Pipeline {
    static constexpr int kExperts = 512;
    static constexpr int kGroups = 6;   // (resident, bank 0, bank 1) x (main, peer)
    static constexpr int kPairs = 16384;   // upper bound on the peer's intermediate activation
    static constexpr int kPlan = 2 * (kExperts + 1);
    struct Slice {
        int begin, count, plan, blocks;
    };
    std::vector<Slice> slices[kGroups];
    cudaStream_t upload = nullptr;
    cudaEvent_t ready[2][2] = {};   // [card][bank], on the card's copy stream
    int layer = -1, chunk_rows = 0, chunks = 0, total_pairs = 0, reused = 0, batches = 0;
    int used[2] = {};
    bool held = false;
    bool loaded[kExperts] = {};
    const uint8_t* home[kExperts] = {};   // peer resident or assigned in a peer bank
    static size_t metadata(int pairs) {
        const int slices = kGroups + (pairs + kPairs - 1) / kPairs;
        return (3ull * pairs + slices * kPlan) * sizeof(int32_t);
    }
};

namespace {

// Configured decimal GB/s and ns per routed pair, excluding the FP32 return.
// The wait for a bank overlaps products, then the main card still has to read
// the peer rows. Prefer cold experts for the narrower card at equal copy cost.
struct ReadCost {
    const int gb0 = 21, gb1 = 21, ns0 = 100, ns1 = 200;
    double time(double bytes0, double bytes1, int pairs, int remote, int width) const {
        const double result = (double) remote * width * sizeof(float);
        const double main = std::max(bytes0 / gb0, (double) (pairs - remote) * ns0);
        const double peer = std::max(bytes1 / gb1, (double) remote * ns1 + result / gb1);
        return std::max(main, peer) + result / gb0;
    }
};

const ReadCost& read_cost() {
    static const ReadCost cost;
    return cost;
}

}  // namespace

static void require_stage(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(std::string("mistral5 peer read: ") + cudaGetErrorString(rc));
}

PromptPath::PeerRead::~PeerRead() {
    if (device >= 0) {
        const core::OnDevice there(device);
        if (there.ok()) {
            if (stream) cudaStreamSynchronize(stream);
            if (pipe) {
                if (pipe->upload) {
                    cudaStreamSynchronize(pipe->upload);
                    cudaStreamDestroy(pipe->upload);
                }
                for (auto e : pipe->ready[1]) if (e) cudaEventDestroy(e);
            }
            for (void* p : owned) cudaFree(p);
        }
    }
    if (pipe) for (auto e : pipe->ready[0]) if (e) cudaEventDestroy(e);
    if (local) cudaFree(local);
}

bool PromptPath::begin_peer_read(int rows, bool pipeline) {
    const auto& g = m_.geo();
    auto* tier = m_.tier();
    if (pipeline ? (rows <= kRows || rows > kMaxChunk || banks_ != 2) : (rows < 300 || rows > 2500)) return false;
    if (rows > rows_ || m_.slots() != 2 || m_.tp2() || m_.adapters() ||
        m_.flags().reproducible || m_.flags().gpus.mode != program::GpuMode::Peer ||
        g.n_expert != 512 || g.n_used != 10 || g.n_latent != 768 || g.n_ff_exp != 4096 || g.n_moe != 28 ||
        !tier || tier->peers().size() != 1 || tier->tier_failed() || tier->spill().experts ||
        routed_ || !staging_ || file_on_ || !bounce_.host || direct_.size() != 1 || direct_[0] ||
        tier_epoch_ != tier->backing_epoch()) return false;
    using Pipe = PeerRead::Pipeline;
    const int pairs = rows * g.n_used;
    const size_t metadata = pipeline ? Pipe::metadata(pairs) : 0;
    const Mailbox box(g, rows, metadata);
    const int device = tier->peers()[0]->device();
    if (box.bytes > 2ull * bounce_.n * m_.stage_slot() || !sm120(m_.device()) || !sm120(device)) return false;
    int most = 0;
    for (const auto& layer : ram_) {
        int n = 0;
        for (const auto& x : layer) {
            if (x.file || x.bytes > m_.stage_slot() || (!x.host && (!x.peer || x.card != 0))) return false;
            if (x.batch) ++n;
        }
        most = std::max(most, n);
    }

    auto r = std::make_unique<PeerRead>();
    r->device = device;
    r->stream = bounce_.st[0];
    r->rows = rows;
    if (pipeline) r->pipe = std::make_unique<Pipe>();
    const size_t sort = bk::moe_sort_scratch(pairs, g.n_expert), bounds = (g.n_expert + 1) * sizeof(int32_t);
    const size_t hidden = mx::act_bytes(pairs, g.n_ff_exp), output = box.bytes - box.out;
    const size_t compact = pipeline ? mx::act_bytes(std::min(pairs, Pipe::kPairs), g.n_ff_exp) : 0;
    const size_t workspace = box.tables + box.act + (pipeline ? metadata + compact : 3 * box.ids + sort + 2 * bounds + hidden + output);
    // Keep the session's host mapping and its main staging intact. Fail before suppressing issue_initial().
    const auto prepare = [&]() {
        void* mapped = nullptr;
        if (cudaHostGetDevicePointer(&mapped, bounce_.host, 0) != cudaSuccess ||
            cudaMalloc((void**) &r->local, pipeline ? metadata : 2 * box.ids) != cudaSuccess) return false;
        if (pipeline) {
            for (auto& ev : r->pipe->ready[0])
                if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) return false;
        }
        r->main_view = reinterpret_cast<float*>(static_cast<uint8_t*>(mapped) + box.out);
        const core::OnDevice there(device);
        size_t free = 0, total = 0;
        constexpr size_t margin = 144ull << 20;   // peer headroom plus allocation granules
        if (!there.ok() || cudaHostGetDevicePointer(&mapped, bounce_.host, 0) != cudaSuccess ||
            core::gpu_mem_info(&free, &total) != cudaSuccess || free < workspace + margin) return false;
        r->peer_view = reinterpret_cast<float*>(static_cast<uint8_t*>(mapped) + box.out);
        bool ok = true;
        const auto take = [&](size_t n) { return core::device_take(r->owned, n, ok); };
        r->table = (unsigned long long*) take(box.tables);
        r->act = take(box.act);
        if (pipeline) {
            auto& p = *r->pipe;
            if (cudaStreamCreateWithFlags(&p.upload, cudaStreamNonBlocking) != cudaSuccess) return false;
            for (auto& ev : p.ready[1])
                if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) return false;
            r->remote = (int32_t*) take(metadata);
            r->eb.xq_h = take(compact);
            if (!ok) return false;
            // Spend only currently free memory after the split projections and
            // this pass's workspace. Never borrow or evict an exclusive home.
            if (core::gpu_mem_info(&free, &total) != cudaSuccess || free <= margin + 2 * core::ExpertCache::kReadPast)
                return false;
            const size_t guard = core::ExpertCache::kReadPast;
            const size_t fit = (free - margin - 2 * guard) / (2 * m_.stage_slot());
            int per = (int) std::min<size_t>(fit, (most + 1) / 2);
            for (; per > 0; per /= 2) {
                const size_t bank = (size_t) per * m_.stage_slot() + guard;
                bool room = true;
                r->stage = (uint8_t*) core::device_take(r->owned, 2 * bank, room);
                if (!room) {
                    (void) cudaGetLastError();
                    continue;
                }
                for (int b = 1; b <= 2; ++b)
                    require_stage(cudaMemsetAsync(r->stage + b * bank - guard, 0, guard, p.upload));
                r->slots = 2 * per;
                return true;
            }
            return false;
        }
        r->remote = (int32_t*) take(box.ids);
        r->eb.sort_scr = take(sort);
        r->eb.bounds = (int32_t*) take(bounds);
        r->eb.tok = (int32_t*) take(box.ids);
        r->eb.dst = (int32_t*) take(box.ids);
        r->eb.blk = (int32_t*) take(bounds);
        r->eb.xq_h = take(hidden);
        r->out = (float*) take(output);
        if (!ok) return false;
        // On Wide the pinned tier already spans both cards. One layer at a time
        // uses the spare peer space. Without it only resident experts move work.
        const size_t guard = core::ExpertCache::kReadPast;
        const size_t spare = free - workspace - margin;
        const size_t fit = spare > guard ? (spare - guard) / m_.stage_slot() : 0;
        if (const int n = (int) std::min<size_t>(most / 2, fit)) {
            const size_t bytes = n * m_.stage_slot() + guard;
            r->stage = (uint8_t*) take(bytes);
            if (ok) {
                require_stage(cudaMemsetAsync(r->stage + bytes - guard, 0, guard, r->stream));
                r->slots = n;
            } else {
                (void) cudaGetLastError();
            }
        }
        return true;
    };
    if (!prepare()) {
        (void) cudaGetLastError();
        basalt::log::info("basalt mistral5", "peer read fallback rows=%d peer=%d workspace=%zu", rows, device, workspace);
        return false;
    }
    // A previous full sweep can have left a last bounced upload queued on copy_.
    require_stage(cudaStreamSynchronize(copy_));
    read_ = std::move(r);
    return true;
}

void PromptPath::launch_peer_read(int l, const int32_t* ids, int rows, cudaStream_t st) {
    if (read_->pipe) return route_peer_batches(l, ids, rows, st);
    auto& r = *read_;
    const auto& g = m_.geo();
    const int ne = g.n_expert, pairs = rows * g.n_used, bank = l % banks_;
    if (r.pending >= 0 || rows != r.rows || hold_ || tier_epoch_ != m_.tier()->backing_epoch())
        throw std::runtime_error("mistral5 peer read: unexpected staging or tier change");
    const Mailbox box(g, rows);
    auto* host = bounce_.host;
    auto* local = reinterpret_cast<int32_t*>(host + box.act);
    auto* remote = local + pairs;
    auto* table = reinterpret_cast<unsigned long long*>(remote + pairs);
    // This wait also retires the preceding layer's join on the model stream.
    // The host never touches these slots while either card still reads them.
    require_stage(cudaMemcpyAsync(local, ids, box.ids, cudaMemcpyDeviceToHost, st));
    require_stage(cudaMemcpyAsync(host, route_act_, box.act, cudaMemcpyDeviceToHost, st));
    require_stage(cudaStreamSynchronize(st));

    uint8_t chosen[512] = {};
    for (int i = 0; i < pairs; ++i) {
        if (local[i] < 0 || local[i] >= ne) throw std::runtime_error("mistral5 peer read: invalid routed expert");
        chosen[local[i]] = 1;
    }
    const auto& layer = ram_[(size_t) l];
    const uint8_t* owner[512] = {};
    int pinned = 0;
    for (const Staged& x : layer) {
        if (!chosen[x.expert]) {
            ++r.saved;
            continue;
        }
        // Some peer homes also have a RAM backing. the session's table prefers RAM for
        // a full sweep. For this pass, use the live peer home in either case.
        owner[x.expert] = x.peer ? x.peer : m_.tier()->locate(l, x.expert).peer;
        if (!owner[x.expert] && x.batch) ++pinned;
    }

    require_stage(cudaStreamWaitEvent(copy_, done_[bank], 0));
    const int limit = std::min(pinned / 2, r.slots);
    int streamed = 0;
    std::vector<const Staged*> second;
    second.reserve((size_t) limit);
    for (const Staged& x : layer) {
        if (!chosen[x.expert] || owner[x.expert]) continue;
        if (x.batch && streamed < limit) {
            owner[x.expert] = r.stage + (size_t) streamed++ * m_.stage_slot();
            second.push_back(&x);
            continue;
        }
        uint8_t* dst = stage_ptr(bank, x.k);
        if (x.batch) {
            batch_dst_.push_back(dst);
            batch_src_.push_back(x.host);
            batch_len_.push_back(x.bytes);
        } else if (const auto rc = cudaMemcpyAsync(dst, x.host, x.bytes, cudaMemcpyHostToDevice, copy_); rc != cudaSuccess) {
            require_stage(rc);
        }
        ++r.main_copies;
    }
    flush_copies(cudaMemcpyHostToDevice, copy_);
    require_stage(cudaEventRecord(copied_[bank], copy_));

    // The same pair index on both devices. A negative ID excludes just that
    // pair from the session's stable moe_sort. No recomputation of router weights.
    int n = 0;
    for (int i = 0; i < pairs; ++i) {
        const int e = local[i];
        remote[i] = -1;
        if (owner[e]) {
            remote[i] = e;
            local[i] = -1;
            ++n;
        }
    }
    require_stage(cudaMemcpyAsync(r.local, local, 2 * box.ids, cudaMemcpyHostToDevice, st));
    ++r.layers;
    if (!n) return;
    r.peer_pairs += n;
    r.peer_copies += streamed;
    bk::NativeExpertLayout layout = bk::native_expert_layout(kTypeMxfp4, kTypeMxfp4, g.n_latent, g.n_ff_exp);
    bk::native_expert_gateless(layout, g.clamp);
    for (int e = 0; e < ne; ++e) {
        table[e] = reinterpret_cast<uintptr_t>(owner[e]);
        table[ne + e] = owner[e] ? table[e] + layout.down_off : 0;
    }

    const core::OnDevice there(r.device);
    if (!there.ok()) throw std::runtime_error("mistral5 peer read: cannot select peer");
    for (const Staged* x : second) {
        batch_dst_.push_back(const_cast<uint8_t*>(owner[x->expert]));
        batch_src_.push_back(x->host);
        batch_len_.push_back(x->bytes);
    }
    flush_copies(cudaMemcpyHostToDevice, r.stream);
    require_stage(cudaMemcpyAsync(r.act, host, box.act, cudaMemcpyHostToDevice, r.stream));
    require_stage(cudaMemcpyAsync(r.remote, remote, box.ids, cudaMemcpyHostToDevice, r.stream));
    require_stage(cudaMemcpyAsync(r.table, table, box.tables, cudaMemcpyHostToDevice, r.stream));
    const auto& fmt = m_.tier()->fmt(l);
    expert_products(g, r.eb, r.table, r.table + ne, r.act, rows, r.remote, rows, pairs, r.out, r.stream,
                    fmt.sparse_down, fmt.down_sectors);
    copy_peer_read_rows(r.out, r.remote, pairs, g.n_latent, r.peer_view, r.stream);
    require_stage(cudaEventRecord(bounce_.out[0], r.stream));
    r.pending = l;
}

// The only host wait in a chunk's layer also retires the previous join.
// A second chunk reuses both banks and adds only newly selected experts.
void PromptPath::route_peer_batches(int l, const int32_t* ids, int rows, cudaStream_t st) {
    using Pipe = PeerRead::Pipeline;
    auto& r = *read_;
    auto& p = *r.pipe;
    const auto& g = m_.geo();
    const int ne = g.n_expert, pairs = rows * g.n_used, bank = l % banks_;
    if (r.pending >= 0 || rows > r.rows || rows <= kRows || p.held != (p.layer == l) ||
        tier_epoch_ != m_.tier()->backing_epoch())
        throw std::runtime_error("mistral5 peer read: unexpected chunk or backing change");
    const Mailbox box(g, rows);
    uint8_t* const host = bounce_.host;
    auto* const tables = reinterpret_cast<unsigned long long*>(host + box.act);
    auto* const raw = reinterpret_cast<int32_t*>(host + box.act + box.tables);
    auto* const mask = raw + pairs;
    auto* const tok = mask + pairs;
    auto* const dst = tok + pairs;
    auto* const plans = dst + pairs;
    require_stage(cudaMemcpyAsync(raw, ids, box.ids, cudaMemcpyDeviceToHost, st));
    require_stage(cudaMemcpyAsync(host, route_act_, box.act, cudaMemcpyDeviceToHost, st));
    require_stage(cudaStreamSynchronize(st));

    int count[Pipe::kExperts] = {};
    for (int i = 0; i < pairs; ++i) {
        if (raw[i] < 0 || raw[i] >= ne) throw std::runtime_error("mistral5 peer read: invalid routed expert");
        ++count[raw[i]];
    }
    const auto& layer = ram_[(size_t) l];
    if (p.layer != l) {
        p.layer = l;
        p.used[0] = p.used[1] = 0;
        std::fill_n(p.loaded, ne, false);
        std::fill_n(p.home, ne, nullptr);
        for (const Staged& x : layer)
            p.home[x.expert] = x.peer ? x.peer : m_.tier()->locate(l, x.expert).peer;
        ++r.layers;
    }
    p.held = hold_;
    p.chunk_rows = rows;
    if (l == 0) ++p.chunks;
    p.total_pairs += pairs;

    int remote = 0;
    uint64_t bytes = 0;
    std::vector<const Staged*> candidates;
    for (const auto& x : layer) {
        const int e = x.expert;
        if (!count[e]) {
            if (!hold_ && !p.loaded[e]) ++r.saved;
            continue;
        }
        if (p.loaded[e]) ++p.reused;
        if (p.home[e]) remote += count[e];
        else if (!p.loaded[e]) {
            bytes += x.bytes;
            if (x.batch) candidates.push_back(&x);
        }
    }
    std::sort(candidates.begin(), candidates.end(), [&](const Staged* a, const Staged* b) {
        const int ca = count[a->expert], cb = count[b->expert];
        return ca != cb ? ca < cb : a->expert < b->expert;
    });
    const auto& cost = read_cost();
    const int per = r.slots / 2;
    const int limit = std::min((int) candidates.size(), r.slots - p.used[0] - p.used[1]);
    int take = 0, moved = 0;
    uint64_t sent = 0;
    double best = cost.time(bytes, 0, pairs, remote, g.n_latent);
    for (int i = 0; i < limit; ++i) {
        sent += candidates[i]->bytes;
        moved += count[candidates[i]->expert];
        const double t = cost.time(bytes - sent, sent, pairs, remote + moved, g.n_latent);
        if (t < best) take = i + 1, best = t;
    }

    // Group numbers are 2 * (ready, first upload, second upload) + card.
    // An expert belongs to exactly one group. Home-only weights never move.
    int group[Pipe::kExperts] = {};
    std::vector<const Staged*> upload[2][2];
    const size_t slot = m_.stage_slot(), stride = (size_t) per * slot + core::ExpertCache::kReadPast;
    for (int i = 0; i < take; ++i) {
        const auto* x = candidates[i];
        const int b = p.used[0] <= p.used[1] ? 0 : 1;
        p.home[x->expert] = r.stage + b * stride + (size_t) p.used[b]++ * slot;
        upload[1][b].push_back(x);
        group[x->expert] = 3 + 2 * b;
        remote += count[x->expert];
    }
    int main = 0;
    for (const auto& x : layer) {
        const int e = x.expert;
        if (!count[e]) continue;
        if (!group[e] && p.home[e]) group[e] = 1;
        if (!p.home[e] && !p.loaded[e]) {
            const int b = main++ % 2;
            group[e] = 2 + 2 * b;
            upload[0][b].push_back(&x);
        }
        p.loaded[e] = true;
    }
    r.main_copies += main;
    r.peer_copies += take;
    r.peer_pairs += remote;
    bk::NativeExpertLayout layout = bk::native_expert_layout(kTypeMxfp4, kTypeMxfp4, g.n_latent, g.n_ff_exp);
    bk::native_expert_gateless(layout, g.clamp);
    for (int e = 0; e < ne; ++e) {
        tables[e] = reinterpret_cast<uintptr_t>(p.home[e]);
        tables[ne + e] = p.home[e] ? tables[e] + layout.down_off : 0;
    }

    // Stable counting sort, as in moe_sort. Keep original pair destinations.
    // A compact plan is a prefix sum of rows and a prefix sum of W4 blocks.
    int next[Pipe::kExperts], base = 0, ns = 0;
    for (int j = 0; j < Pipe::kGroups; ++j) {
        p.slices[j].clear();
        int end = base;
        for (int e = 0; e < ne; ++e) if (group[e] == j) {
            next[e] = end;
            end += count[e];
        }
        while (base < end) {
            const int n = (j & 1) ? std::min(end - base, Pipe::kPairs) : end - base;
            int32_t* bounds = plans + ns * Pipe::kPlan;
            int32_t* blocks = bounds + ne + 1;
            bounds[0] = blocks[0] = 0;
            for (int e = 0; e < ne; ++e) {
                const int num = group[e] == j ? std::max(0, std::min(base + n, next[e] + count[e]) - std::max(base, next[e])) : 0;
                bounds[e + 1] = bounds[e] + num;
                blocks[e + 1] = blocks[e] + (num + mx::kBlockTokensW4 - 1) / mx::kBlockTokensW4;
            }
            if (bounds[ne] != n) throw std::runtime_error("mistral5 peer read: incomplete sub-batch");
            p.slices[j].push_back({base, n, ns++, blocks[ne]});
            base += n;
        }
    }
    const size_t metadata = (3ull * pairs + ns * Pipe::kPlan) * sizeof(int32_t);
    if (base != pairs || metadata > Pipe::metadata(pairs))
        throw std::runtime_error("mistral5 peer read: inconsistent routing plan");
    for (int i = 0; i < pairs; ++i) {
        const int e = raw[i], pos = next[e]++;
        tok[pos] = i / g.n_used;
        dst[pos] = i;
        mask[i] = p.home[e] ? e : -1;
    }
    require_stage(cudaMemcpyAsync(r.local, mask, metadata, cudaMemcpyHostToDevice, st));
    require_stage(cudaStreamWaitEvent(copy_, done_[bank], 0));
    {
        const core::OnDevice there(r.device);
        if (!there.ok()) throw std::runtime_error("mistral5 peer read: cannot select peer");
        require_stage(cudaMemcpyAsync(r.act, host, box.act, cudaMemcpyHostToDevice, r.stream));
        require_stage(cudaMemcpyAsync(r.table, tables, box.tables, cudaMemcpyHostToDevice, r.stream));
        require_stage(cudaMemcpyAsync(r.remote, mask, metadata, cudaMemcpyHostToDevice, r.stream));
    }
    // Submit both links' first bank before either second bank. Neither
    // compute stream waits for the second batch to use the first one.
    for (int b = 0; b < 2; ++b) {
        for (int card = 0; card < 2; ++card) {
            const core::OnDevice device(card ? r.device : m_.device());
            if (!device.ok()) throw std::runtime_error("mistral5 peer read: cannot select upload device");
            const auto stream = card ? p.upload : copy_;
            for (const Staged* x : upload[card][b]) {
                uint8_t* to = card ? const_cast<uint8_t*>(p.home[x->expert]) : stage_ptr(bank, x->k);
                if (x->batch) {
                    batch_dst_.push_back(to);
                    batch_src_.push_back(x->host);
                    batch_len_.push_back(x->bytes);
                } else if (const auto rc = cudaMemcpyAsync(to, x->host, x->bytes, cudaMemcpyHostToDevice, stream); rc != cudaSuccess) {
                    require_stage(rc);
                }
            }
            flush_copies(cudaMemcpyHostToDevice, stream);
            require_stage(cudaEventRecord(p.ready[card][b], stream));
        }
    }
    require_stage(cudaEventRecord(copied_[bank], copy_));
    const core::OnDevice there(r.device);
    if (!there.ok()) throw std::runtime_error("mistral5 peer read: cannot select peer");
    run_peer_batches(l, rows, r.peer_view, r.stream, true);
    require_stage(cudaEventRecord(bounce_.out[0], r.stream));
    r.pending = l;
}

void PromptPath::run_peer_batches(int l, int rows, float* out, cudaStream_t st, bool peer) {
    auto& r = *read_;
    auto& p = *r.pipe;
    const auto& g = m_.geo();
    const auto& fmt = m_.tier()->fmt(l);
    const int ne = g.n_expert, pairs = rows * g.n_used;
    int32_t* packet = peer ? r.remote : r.local;
    const auto* up = peer ? r.table : reinterpret_cast<const unsigned long long*>(up_ptrs_ + (size_t) l * ne);
    const auto* dn = peer ? r.table + ne : reinterpret_cast<const unsigned long long*>(dn_ptrs_ + (size_t) l * ne);
    for (int step = 0; step < 3; ++step) {
        if (step) require_stage(cudaStreamWaitEvent(st, p.ready[peer][step - 1], 0));
        for (const auto& s : p.slices[2 * step + peer]) {
            ExpertBufs b = peer ? r.eb : eb_;
            b.tok = packet + pairs + s.begin;
            b.dst = b.tok + pairs;
            b.bounds = packet + 3 * pairs + s.plan * PeerRead::Pipeline::kPlan;
            b.blk = b.bounds + ne + 1;
            // The down kernel scatters directly to the original FP32 slots.
            // On the peer these are its mapped view of the pinned bounce.
            expert_products(g, b, up, dn, peer ? r.act : route_act_, rows, nullptr, rows, s.count, out, st,
                            fmt.sparse_down, fmt.down_sectors, nullptr, s.blocks);
            ++p.batches;
        }
    }
}

void PromptPath::join_peer_read(int l, int rows, float* out, cudaStream_t st) {
    auto& r = *read_;
    const auto& g = m_.geo();
    if (rows != (r.pipe ? r.pipe->chunk_rows : r.rows) || (r.pending >= 0 && r.pending != l))
        throw std::runtime_error("mistral5 peer read: wrong layer at join");
    if (r.pending >= 0) {
        const int pairs = rows * g.n_used;
        require_stage(cudaStreamWaitEvent(st, bounce_.out[0], 0));
        copy_peer_read_rows(r.main_view, r.pipe ? r.local : r.local + pairs, pairs, g.n_latent, out, st);
        r.pending = -1;
    }
    // Both combine_early and ordinary joins now run the session's unchanged latent_combine.
    if (r.pipe) {
        if (l + 1 == g.n_moe && !hold_) {
            const auto& p = *r.pipe;
            const auto& c = read_cost();
            basalt::log::info("basalt mistral5", "peer read mode=2 rows=%d chunks=%d layers=%d banks=2 slots_per_bank=%d "
                              "main_uploads=%d peer_uploads=%d unchosen=%d reused=%d peer_pairs=%d pairs=%d batches=%d "
                              "GB0=%d GB1=%d NS0=%d NS1=%d", p.total_pairs / (g.n_used * r.layers), p.chunks, r.layers,
                              r.slots / 2, r.main_copies, r.peer_copies, r.saved, p.reused, r.peer_pairs,
                              p.total_pairs, p.batches, c.gb0, c.gb1, c.ns0, c.ns1);
        }
        return;
    }
    if (l + 1 == g.n_moe)
        basalt::log::info("basalt mistral5", "peer read rows=%d layers=%d peer_slots=%d main_uploads=%d peer_uploads=%d "
                          "unchosen=%d peer_pairs=%d pairs=%d", rows, r.layers, r.slots, r.main_copies, r.peer_copies,
                          r.saved, r.peer_pairs, r.layers * rows * g.n_used);
}

}  // namespace basalt::models::mistral5
