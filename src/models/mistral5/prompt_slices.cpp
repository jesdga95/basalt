// src/models/mistral5/prompt_slices.cpp - prompt reads whose experts are staged in slices (--prompt-tight-staging).
#include "models/mistral5/prompt.hpp"

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "models/mistral5/pass_plan.hpp"
#include "models/mistral5/session_internal.hpp"

#include <algorithm>
#include <stdexcept>
#include <tuple>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;
namespace mx = basalt::prefill::mxfp8;

namespace {
// What a sliced pass of n > 1 chunks of `rows` rows takes beside chunk 0's own buffers (open_pass).
uint64_t sliced_pass_bytes(const Geometry& g, int64_t rows, int n) {
    if (n < 2) return 0;
    const int64_t R = n * rows, P = R * g.n_used;
    return (uint64_t) (n - 1) * rows * pass_row_bytes(g) + (uint64_t) R * g.n_latent * 4 + mx::act_bytes(R, g.n_latent) +
           (uint64_t) P * (4 * 4 + (uint64_t) g.n_latent * 4) + bk::moe_sort_scratch((int) P, g.n_expert) +
           (n > g.n_used ? mx::act_bytes(R, g.n_ff_exp) : 0);
}
}  // namespace

bool PromptPath::can_slice() const {
    return prompt_tight_staging() && boundary_ < 0 && m_.tier()->peers().empty() &&
           all_mxfp4(m_.pack().experts, m_.geo().n_moe);
}

// A pass of several chunks copies each slice once for all of them, and the copies are most of a chunk's time. The plan with
// the fewest passes over the read, then the widest slice (small ones cost copy calls and overlap), then the widest chunk (less
// of the dense work's overhead). One chunk of the width and slices begin() found always fits.
bool PromptPath::plan_slices(int64_t read, int& pass, std::string& err) {
    const Geometry& g = m_.geo();
    core::ExpertTier* tier = m_.tier();
    const uint64_t slot = m_.stage_slot();
    struct Plan {
        int slice, w, n, passes;
        uint64_t need, staging, run;   // its bytes, and the two large blocks among them
    };
    std::vector<Plan> plans;
    for (int w = rows_; w >= kMinChunk; w -= kMinChunk) {
        const uint64_t base = work_bytes(w) + kMargin - layout_savings(w);
        for (int slice = slice_; slice >= kMinSlice; slice /= 2) {
            const uint64_t staging = (uint64_t) banks_ * slice * slot;
            for (int n = (int) std::min<int64_t>(limit_, (read + w - 1) / w); n >= 1; --n) {
                const uint64_t run = n > 1 ? (uint64_t) n * w * g.n_used * g.n_latent * 4 : 0;
                plans.push_back({slice, w, n, (int) ((read + (int64_t) n * w - 1) / ((int64_t) n * w)),
                                 base + staging + sliced_pass_bytes(g, w, n), staging + kStageRoom, run});
            }
        }
    }
    std::sort(plans.begin(), plans.end(), [](const Plan& a, const Plan& b) {
        return std::tie(a.passes, b.slice, b.w, a.n) < std::tie(b.passes, a.slice, a.w, b.n);
    });
    uint64_t avail = 0;
    const auto look = [&] {
        size_t free_b = 0, total_b = 0;
        if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) return false;
        free_b += tier->lent_bytes();
        avail = free_b > tier->free_floor() ? free_b - tier->free_floor() : 0;
        return true;
    };
    bool known = look();
    uint64_t refused = UINT64_MAX;   // a lend that failed: nothing as large is asked for again
    for (const Plan& p : plans) {
        if (!known) break;
        const auto need = [&] { return blocks_need(p.need, avail, tier->lent_bytes(), tier->free_floor(), p.staging, p.run); };
        if (const uint64_t ask = need(); ask > avail) {
            if (ask >= refused || tier->frozen()) continue;
            const bool lent = tier->partial_lend() && tier->lend(ask, true, kMargin, 0);
            if (tier->tier_failed()) {
                err = "could not move the expert copies for the prompt";
                return false;
            }
            if (!lent) {
                refused = ask;
                continue;
            }
            tier->settle(/*drain_restore=*/false);
            known = look();
            if (!known || need() > avail) continue;
        }
        slice_ = p.slice, rows_ = fit_ = p.w, pass = p.n;
        return true;
    }
    if (known) return true;
    err = "cannot query free memory for prompt passes";
    return false;
}

// Every chunk's latents, choices, weights and experts' rows in one run of memory each, chunk after chunk, so that a product
// reads an expert's weights once for the whole pass's rows: a narrow chunk alone gives an expert too few rows to fill the
// product's tiles.
bool PromptPath::open_pass(int n) {
    const Geometry& g = m_.geo();
    const size_t R = (size_t) rows_, P = R * g.n_used, LT = (size_t) g.n_latent, G = (size_t) n;
    bool ok = true;
    const auto take = [&](size_t b) {
        slices_bytes_ += b;
        return bufs_.take(b, ok);
    };
    float* lat = (float*) take(G * R * LT * 4);
    float* rw = (float*) take(G * P * 4);
    int32_t* ids = (int32_t*) take(G * P * 4);
    pass_xq_ = take(mx::act_bytes((int64_t) (G * R), g.n_latent));
    pass_eb_.sort_scr = take(bk::moe_sort_scratch((int) (G * P), g.n_expert));
    pass_eb_.bounds = (int32_t*) take((size_t) (g.n_expert + 1) * 4);
    pass_eb_.blk = (int32_t*) take((size_t) (g.n_expert + 1) * 4);
    pass_eb_.tok = (int32_t*) take(G * P * 4), pass_eb_.dst = (int32_t*) take(G * P * 4);
    // An expert takes at most one pair a row, so a range of one expert needs the pass's rows of hidden rows. A chunk's own
    // (rows x n_used pairs) hold that for up to n_used chunks; a longer pass has its own.
    hidden_ = (int64_t) std::max(n, g.n_used) * rows_;
    pass_eb_.xq_h = n > g.n_used ? take(mx::act_bytes(hidden_, g.n_ff_exp)) : eb_.xq_h;
    for (size_t s = 0; ok && s < G; ++s) {
        if (s > 0) {
            Chunk c;
            c.streams = (float*) take(R * kStreams * g.n_embd * 4);
            c.io = (int32_t*) take(2 * R * 4);
            chunks_.push_back(c);
        }
        Chunk& c = chunks_.back();
        c.lat = lat + s * R * LT, c.rw = rw + s * P, c.ids = ids + s * P, c.ex_rows = pass_out_ + s * P * LT;
    }
    return ok;
}

// The pairs of a pass may not fit the hidden rows: they are sorted first and the bounds read back, and each unit's experts run
// in ranges whose pairs fit, the hidden rows counted from the range's first pair.
void PromptPath::experts_pass(int l, int rows, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int NE = g.n_expert;
    const auto* up = reinterpret_cast<const unsigned long long*>(up_ptrs_ + (size_t) l * NE);
    const auto* dn = reinterpret_cast<const unsigned long long*>(dn_ptrs_ + (size_t) l * NE);
    const bool colmajor_dn = m_.tier()->fmt(l).sparse_down, dn_sectors = m_.tier()->fmt(l).down_sectors;
    const Chunk& c = chunks_[0];
    mx::quantize_tokens(c.lat, rows, g.n_latent, g.n_latent, pass_xq_, st);
    bk::moe_sort(c.ids, rows, g.n_used, NE, pass_eb_.sort_scr, pass_eb_.bounds, pass_eb_.tok, pass_eb_.dst, nullptr, st);
    bounds_h_.resize((size_t) NE + 1);
    if (cudaMemcpyAsync(bounds_h_.data(), pass_eb_.bounds, bounds_h_.size() * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess)
        throw std::runtime_error("cannot read the prompt's expert ranges back");
    if (l == 0) pass_rows_ += rows;
    for (int u = first_unit_[(size_t) l]; u < first_unit_[(size_t) l + 1]; ++u) {
        const Unit& unit = stage_units_[(size_t) u];
        if (staging_) cudaStreamWaitEvent(st, copied_[u % banks_], 0);
        // an expert takes at most one pair a row and hidden_ holds the pass's rows: every range takes an expert or more
        for (int a = unit.e0, b = unit.e0; a < unit.e1; a = b) {
            while (b < unit.e1 && bounds_h_[(size_t) b + 1] - bounds_h_[(size_t) a] <= hidden_) ++b;
            if (b == a) throw std::runtime_error("an expert's prompt pairs do not fit the hidden rows");
            if (bounds_h_[(size_t) b] == bounds_h_[(size_t) a]) continue;
            expert_products(g, pass_eb_, up, dn, pass_xq_, rows, c.ids, rows, hidden_, c.ex_rows, st, colmajor_dn, dn_sectors,
                            nullptr, a, b, true);
        }
        if (staging_) release_unit(u, rows, st);
    }
}

// The bank of stage_units_[u] is free: the next unit's copies may go in.
void PromptPath::release_unit(int u, int rows, cudaStream_t st) {
    const bool last = u + 1 == (int) stage_units_.size();
    if (last && pass_timed_ && cudaEventRecord(pass_ev_[1], st) == cudaSuccess) timed_rows_ = pass_rows_;
    cudaEventRecord(done_[u % banks_], st);
    // Let the first sort and products launch before another transfer can block their first use.
    std::string err;
    if (!last && !selective_ && !issue(u + 1, rows, st, err)) throw std::runtime_error(err);
}

}  // namespace basalt::models::mistral5
