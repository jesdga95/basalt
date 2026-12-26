// Single-card planning, allocation and products for prompt experts staged in tiles from RAM.
#include "models/mistral5/prompt.hpp"

#include "basalt/core/expert_tier.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/log.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/prompt_tiles.hpp"
#include "models/mistral5/session_internal.hpp"

#include <algorithm>
#include <stdexcept>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

namespace {
// Size the row quantizer's storage even for chunks that exceed the column quantizer's limit.
size_t latent_q8_bytes(int rows, int width) { return (size_t) rows * bk::native_q8_1_bytes(width); }
constexpr int kProjectionRows = 256;   // below the column quantizer limit
}  // namespace

bool PromptPath::can_tile(int most, uint64_t available) const {
    const auto* tier = m_.tier();
    if (!tiled_prefill_enabled() || !most ||
        !tiles::eligible(banks_, !tier->peers().empty(), tier->main_card_homes(), m_.adapters() != nullptr)) return false;
    const uint64_t slot = m_.stage_slot();
    const uint64_t full = work_bytes(kMinChunk) + 2ull * most * slot;
    const auto& ram = tier->ram_table();
    return full > available + tier->slots() * slot && !ram.empty() &&
           std::all_of(ram.begin(), ram.end(), [](int32_t idx) { return idx >= 0; });
}

bool PromptPath::plan_tiles(int rows, int most, uint64_t available, int& pass, std::string& err) {
    const Geometry& g = m_.geo();
    auto* tier = m_.tier();
    const auto work = [&](int width) { return work_bytes(width) + kMargin; };
    const auto borrow = [&](uint64_t bytes) {
        return !tier->tier_failed() && tier->partial_lend() && tier->lend(bytes, true);
    };
    const auto added = [&](int n, int width) {
        return tiles::extra_bytes(n, width, (uint64_t) kStreams * g.n_embd, g.n_used, g.n_latent,
                                  g.n_expert, latent_q8_bytes(width, g.n_latent), kPassChunks);
    };
    const auto plan = tiles::plan(rows, rows_, kMinChunk, kRows, most, m_.stage_slot(), available, work, added, borrow);
    if (tier->tier_failed()) {
        err = "could not move the expert copies for the tiled prompt";
        return false;
    }
    if (!plan.experts) return true;
    tier->settle();
    pass = plan.chunks;
    tile_ = plan.experts;
    rows_ = plan.width;
    extra_pass_bytes_ = plan.extra;
    basalt::log::info("basalt mistral5", "prompt path: %d chunks of %d rows, two banks of %d experts, %llu MiB staging",
                      plan.chunks, rows_, tile_, (unsigned long long) (plan.staging >> 20));
    return true;
}

void PromptPath::take_tile_group(bool& ok) {
    const Geometry& g = m_.geo();
    const int NE = g.n_expert;
    auto take = [&](size_t bytes) -> void* { return ok ? bufs_.take(bytes, ok) : nullptr; };
    const size_t pairs = (size_t) rows_ * g.n_used;
    Group group{(float*) take(pairs * 4), (float*) take(pairs * g.n_latent * 4),
                take(latent_q8_bytes(rows_, g.n_latent)), eb_};
    group.products.bounds = (int32_t*) take((NE + 1) * 4);
    group.products.tok = (int32_t*) take(pairs * 4);
    group.products.dst = (int32_t*) take(pairs * 4);
    if (ok) groups_.push_back(group);
}

// Each additional tiled chunk needs a complete routing group. A stream alone
// suffices only for a layer staged in full.
bool PromptPath::alloc_pass(int pass, int tail_rows, std::string& err) {
    const Geometry& g = m_.geo();
    if (tile_) groups_.push_back({w_->rw, w_->ex_rows, w_->exq, eb_});
    pass_streams_.assign(1, w_->streams);
    pass_io_.assign(1, w_->io);
    for (int s = 1; s < pass; ++s) {
        bool ok = true;
        float* sb = (float*) bufs_.take((size_t) rows_ * kStreams * g.n_embd * 4, ok);
        int32_t* io = ok ? (int32_t*) bufs_.take((size_t) 2 * rows_ * 4, ok) : nullptr;
        if (ok && tile_) take_tile_group(ok);
        if (!ok) {   // fewer chunks a pass: those that fit
            if (cudaGetLastError() == cudaErrorMemoryAllocation) break;
            free_all();
            err = "cannot allocate the prompt pass";
            return false;
        }
        pass_streams_.push_back(sb);
        pass_io_.push_back(io);
    }
    if (!tile_ && tail_rows > 0) {
        bool ok = true;
        float* sb = (float*) bufs_.take((size_t) tail_rows * kStreams * g.n_embd * 4, ok);
        int32_t* io = ok ? (int32_t*) bufs_.take((size_t) 2 * rows_ * 4, ok) : nullptr;
        if (ok) {
            tail_streams_ = sb, tail_io_ = io, tail_rows_ = tail_rows;
        } else if (cudaGetLastError() != cudaErrorMemoryAllocation) {
            free_all();
            err = "cannot allocate the prompt pass";
            return false;
        }
    }
    if (pass_slots() > 1) {
        const std::string tail = tail_streams_ ? ", and a short last one of up to " + std::to_string(tail_rows_) + " rows" : "";
        basalt::log::info("basalt mistral5", "prompt path: passes of %d chunks of %d rows%s (the experts off the card copied in once a "
                          "pass)", pass_cap(), rows_, tail.c_str());
    }
    return true;
}

int PromptPath::pass_limit() const { return kPassChunks; }

int PromptPath::pass_rows() const { return m_.experts()->all_on_card() ? kMaxChunk : room_rows_; }

void PromptPath::use(int s) {
    const bool tail = s >= pass_cap();   // the short last chunk's
    w_->streams = tail ? tail_streams_ : pass_streams_[(size_t) s];
    w_->io = tail ? tail_io_ : pass_io_[(size_t) s];
    if (tile_) {
        current_ = s;
        const auto& group = groups_[s];
        w_->rw = group.rw;
        w_->ex_rows = group.out;
        eb_ = group.products;
    }
}

void PromptPath::tiled_mx8(const Mx8& m, const float* x, int rows, float* y, cudaStream_t st) {
    const int batch = (int) std::min<size_t>(kProjectionRows, input_capacity() / latent_q8_bytes(1, m.K));
    if (!batch) throw std::logic_error("no prompt projection scratch");
    for (int r = 0; r < rows; r += batch) {
        const int n = std::min(batch, rows - r);
        bk::native_quantize_q8_1(x + r * m.K, act_, (int) m.K, n, st);
        bk::native_mxfp8_mmvq(m.w, act_, y + r * m.rows, (int) m.K, (int) m.rows, n, st);
    }
}

void PromptPath::tiled_projection(const Mx8& m, const void* q, int rows, float* y, cudaStream_t st) {
    const size_t stride = latent_q8_bytes(1, m.K);
    for (int r = 0; r < rows; r += kProjectionRows) {
        const int n = std::min(kProjectionRows, rows - r);
        bk::native_mxfp8_mmvq(m.w, (const uint8_t*) q + stride * r, y + r * m.rows, (int) m.K, (int) m.rows, n, st);
    }
}

void PromptPath::tiled_mlp(const Mx8& up, const Mx8& down, const float* x, int rows, float* y, cudaStream_t st) {
    // Reuse only the hidden planes at the front of proj. Its tail may hold other live rows.
    const auto& g = m_.geo();
    const size_t stride = latent_q8_bytes(1, std::max(up.K, down.K));
    // The paired down product accepts at most one solo window per call.
    const int limit = down.paired ? kSoloRows : kProjectionRows;
    const int batch = (int) std::min<size_t>({(size_t) limit, input_capacity() / stride,
        ExpertBufs::hidden_bytes(g, rows_) / (sizeof(float) * up.rows)});
    if (!batch) throw std::logic_error("no prompt MLP scratch");
    auto* hidden = (float*) eb_.xq_h;
    for (int r = 0; r < rows; r += batch) {
        const int n = std::min(batch, rows - r);
        bk::native_quantize_q8_1(x + r * up.K, act_, (int) up.K, n, st);
        bk::native_mxfp8_mmvq(up.w, act_, hidden, (int) up.K, (int) up.rows, n, st);
        relu2_q8_1(hidden, hidden, act_, n * up.rows, g.clamp, st);
        if (down.paired)
            bk::native_mxfp8_paired_mmvq(down.w, act_, y + r * down.rows, (int) down.K, n, st);
        else
            bk::native_mxfp8_mmvq(down.w, act_, y + r * down.rows, (int) down.K, (int) down.rows, n, st);
    }
}

void PromptPath::tiled_products(int l, const int32_t* ids, int rows, float* out, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int ne = g.n_expert;
    if (out != groups_[current_].out) throw std::logic_error("unexpected tiled output");
    bk::moe_sort(ids, rows, g.n_used, ne, eb_.sort_scr, eb_.bounds, eb_.tok, eb_.dst, nullptr, st);
    auto check = [](cudaError_t rc) {
        if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
    };
    auto bounds = [&](int s) { return io_h_ + 2 * kMaxChunk + (size_t) s * (ne + 1); };
    check(cudaMemcpyAsync(bounds(current_), eb_.bounds, ((size_t) ne + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    if (hold_) return;
    const int count = current_ + 1;
    check(cudaStreamSynchronize(st));
    const auto& blobs = ram_[(size_t) l];
    const auto needed = [&](int a, int b) {
        for (int s = 0; s < count; ++s) if (bounds(s)[a] != bounds(s)[b]) return true;
        return false;
    };
    bk::NativeExpertLayout layout = bk::native_expert_layout(kTypeMxfp4, kTypeMxfp4, g.n_latent, g.n_ff_exp);
    bk::native_expert_gateless(layout, g.clamp);
    // The banks copy the tier's bytes as-is, including the down projection's layout.
    layout.colmajor_down = m_.tier()->sparse_down();
    layout.down_sectors = m_.tier()->fmt(l).down_sectors;
    // The regular hidden planes are idle here. Size each slice against the
    // actual scratch requirement and keep the projection tail for outputs.
    const size_t room = ExpertBufs::hidden_bytes(g, rows_);
    const int capacity = (int) (room / bk::native_expert_scratch_bytes(layout, 16)) * 16;
    if (!capacity || bk::native_expert_scratch_bytes(layout, capacity) > room)
        throw std::runtime_error("expert scratch too small");
    int32_t* desc = bounds(count);
    const auto end = io_h_ + 2 * kMaxChunk + tile_map_stride(ne) * tiles::kMaxChunks;
    size_t cursor = 0;
    for (int first = 0; first < ne; first += tile_) {
        const int last = std::min(ne, first + tile_);
        // Skip empty tiles before touching a bank. All row offsets remain absolute.
        if (!needed(first, last)) {
            while (cursor < blobs.size() && blobs[cursor].k < last) ++cursor;
            continue;
        }
        const int bank = tiles::bank(first, tile_);
        check(cudaStreamWaitEvent(copy_, done_[bank], 0));
        while (cursor < blobs.size() && blobs[cursor].k < last) {
            const Staged& x = blobs[cursor++];
            if (!needed(x.k, x.k + 1)) continue;
            auto* to = staging_ + ((size_t) bank * stage_n_ + x.k - first) * m_.stage_slot();
            batch_dst_.push_back(to);
            batch_src_.push_back(x.host);
            batch_len_.push_back(x.bytes);
        }
        flush_copies(cudaMemcpyHostToDevice, copy_);
        check(cudaEventRecord(copied_[bank], copy_));
        check(cudaStreamWaitEvent(st, copied_[bank], 0));
        const size_t off = (size_t) l * ne + first;
        for (int s = 0; s < count; ++s) {
            const Group& group = groups_[s];
            const int* span = bounds(s);
            const int n = last - first;
            for (int begin = span[first]; begin < span[last]; ) {
                const int stop = std::min(begin + capacity, span[last]);
                // Offset the sorted indexes once. The grouped decoder uses
                // slice-local scratch but scatters into the original output.
                if (end - desc < n + 2 || n > ne || (size_t) n > (size_t) rows_ * g.n_used)
                    throw std::runtime_error("expert tile descriptor overflow");
                for (int k = 0; k <= n; ++k) desc[k] = std::clamp(span[first + k], begin, stop) - begin;
                desc[n + 1] = n;
                check(cudaMemcpyAsync(w_->ex_start, desc, (size_t) (n + 2) * sizeof(int32_t), cudaMemcpyHostToDevice, st));
                bk::native_expert_grouped(layout, reinterpret_cast<const unsigned long long*>(up_ptrs_ + off),
                                          w_->ex_start, w_->ex_start + n + 1, group.products.dst + begin,
                                          group.products.tok + begin, n, stop - begin, group.latent, eb_.xq_h, group.out, st);
                desc += n + 2;
                begin = stop;
            }
        }
        check(cudaEventRecord(done_[bank], st));
    }
}

}  // namespace basalt::models::mistral5
