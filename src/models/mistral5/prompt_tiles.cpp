// Routed expert products for the bounded RAM staging path.
#include "models/mistral5/prompt.hpp"

#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "models/mistral5/prompt_tiles.hpp"
#include "models/mistral5/session_internal.hpp"

#include <algorithm>
#include <stdexcept>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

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
