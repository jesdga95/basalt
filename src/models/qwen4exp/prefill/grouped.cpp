#include "grouped_plan.hpp"
#include "run.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/kernels/kv_disk.hpp"
#include "basalt/models/qwen4exp/kernels/kv_stream.hpp"
#include "basalt/platform/system.hpp"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <new>
#include <string>
#include <vector>

namespace basalt::prefill {
using namespace detail;

namespace {

// Allocate pageable host memory without throwing on low-memory hosts.
struct HostBuf {
    uint8_t* data = nullptr;
    size_t bytes = 0;
    HostBuf() = default;
    ~HostBuf() { reset(); }
    HostBuf(const HostBuf&) = delete;
    HostBuf& operator=(const HostBuf&) = delete;
    bool alloc(size_t n) {
        reset();
        if (n == 0) return true;
        data = new (std::nothrow) uint8_t[n];
        if (!data) return false;
        bytes = n;
        return true;
    }
    void reset() {
        delete[] data;
        data = nullptr;
        bytes = 0;
    }
};

}  // namespace

bool Prefill::Run::execute_grouped(bool& handled) {
    handled = false;
    if (!first_stage || owner.next_ != nullptr || owner.on_stage_chunk || owner.keep_last_ || m.tp_sync != nullptr)
        return true;
    if (g.n_qsa_layers() <= 0 || ss.qsa_states == nullptr) return true;
    const core::QsaState& q0 = ss.qsa_states[ss.qsa_primary()];
    if (q0.kv_mode != 1) return true;
    if (n <= chunk_len(0)) return true;

    const std::vector<LayerGroup> groups = build_layer_groups(LB, LE, g.qsa_interval);
    int64_t n_qsa_groups = 0;
    for (const LayerGroup& grp : groups)
        if (grp.qsa_ord >= 0) ++n_qsa_groups;
    if (groups.size() < 2 || n_qsa_groups <= 0) return true;

    std::vector<int64_t> chunk_c0;
    std::vector<int64_t> chunk_lens;
    for (int64_t c0 = 0; c0 < n; c0 += chunk_len(c0)) {
        chunk_c0.push_back(c0);
        chunk_lens.push_back(chunk_len(c0));
    }
    if (chunk_lens.size() < 2) return true;

    // Identify any drafter tap slots populated in groups before the final group so they can be saved per chunk.
    std::vector<int64_t> tap_group;
    int64_t earlier_taps = 0;
    const int64_t last_gi = (int64_t) groups.size() - 1;
    if (owner.df_taps_ != nullptr && !owner.df_layers_.empty()) {
        tap_group.assign(owner.df_layers_.size(), -1);
        for (size_t k = 0; k < owner.df_layers_.size(); ++k) {
            const int64_t wl = tap_write_layer(owner.df_layers_[k], g.n_layers, owner.df_hc_mean_);
            for (int64_t gi = 0; gi < (int64_t) groups.size(); ++gi) {
                if (wl >= groups[(size_t) gi].lb && wl < groups[(size_t) gi].le) {
                    tap_group[k] = gi;
                    if (gi < last_gi) ++earlier_taps;
                    break;
                }
            }
        }
    }
    const int64_t max_tap_rows = owner.dflash2_tap_rows(m.T);
    const uint64_t tap_slot_bytes = (uint64_t) max_tap_rows * (uint64_t) N * sizeof(float);
    const uint64_t tap_bytes_per_chunk = (uint64_t) earlier_taps * tap_slot_bytes;
    const uint64_t rb_row_bytes = (uint64_t) D * sizeof(uint16_t);

    const uint64_t avail_mib = basalt::platform::process_memory().avail_mib;
    uint64_t budget = grouped_host_budget_bytes(avail_mib);
    const int fmt = core::qsa_kv_format(q0);
    const bool disk_kv = q0.kv_disk != nullptr;

    GroupedPlanInput pin;
    pin.chunk_lens = chunk_lens;
    pin.pos0 = pos0;
    pin.n_groups = (int64_t) groups.size();
    pin.n_qsa_groups = n_qsa_groups;
    pin.rb_row_bytes = rb_row_bytes;
    pin.tap_bytes_per_chunk = tap_bytes_per_chunk;
    pin.kv_block_bytes = basalt::kernels::kv_block_bytes(s, fmt);
    pin.page_size = s.page_size;
    pin.disk_kv = disk_kv;
    pin.link_gbps = m.link_gbps;
    pin.host_budget_bytes = budget;

    GroupedPlan plan = plan_layer_grouped(pin);
    // Optional diagnostic override (--exp kv_layer_grouped=1 force on, =-1 force off).
    static const int force_mode = (int) basalt::core::exp_flag("kv_layer_grouped", 0);
    if (force_mode < 0) return true;
    if (force_mode > 0 && !plan.use_grouped && !plan.windows.empty()) plan.use_grouped = true;
    if (!plan.use_grouped) return true;

    // Allocate the reusable host residual buffer (and tap buffer when needed), shrinking the budget gracefully on OOM.
    HostBuf host_rb;
    HostBuf host_taps;
    while (true) {
        const size_t rb_bytes = (size_t) plan.max_win_tokens * (size_t) rb_row_bytes;
        const size_t tap_bytes = (size_t) plan.max_win_chunks * (size_t) tap_bytes_per_chunk;
        if (host_rb.alloc(rb_bytes) && host_taps.alloc(tap_bytes)) break;
        host_rb.reset();
        host_taps.reset();
        budget /= 2;
        if (budget < 2 * (size_t) m.T * rb_row_bytes + 2 * tap_bytes_per_chunk) {
            basalt::log::warn("basalt prefill", "layer-grouped prefill: host RAM allocation refused; using chunk-major");
            return true;
        }
        pin.host_budget_bytes = budget;
        plan = plan_layer_grouped(pin);
        if (force_mode > 0 && !plan.use_grouped && !plan.windows.empty()) plan.use_grouped = true;
        if (!plan.use_grouped || plan.windows.empty()) return true;
    }

    // Compact slot index [0, earlier_taps) for each drafter tap slot written before the final group.
    std::vector<int64_t> tap_slot_idx(tap_group.size(), -1);
    {
        int64_t idx = 0;
        for (size_t k = 0; k < tap_group.size(); ++k)
            if (tap_group[k] >= 0 && tap_group[k] < last_gi) tap_slot_idx[k] = idx++;
    }

    handled = true;
    basalt::log::info("basalt prefill", "layer-grouped prefill: %lld tokens in %zu chunks, %zu super-window(s), %zu groups (%.1f MiB host Rb)",
                      (long long) n, chunk_lens.size(), plan.windows.size(), groups.size(),
                      (double) (host_rb.bytes + host_taps.bytes) / 1048576.0);

    for (const SuperWindow& win : plan.windows) {
        const size_t w_chunks = win.chunk_end - win.chunk_begin;
        const int64_t win_pos0 = pos0 + win.tok_begin;

        // A single-chunk trailing super-window runs all layers directly without inter-group host transfers.
        if (w_chunks == 1) {
            if (!core::cuda_drain_error("an error was first seen between the prompt read's chunks")) {
                err = "prefill: a CUDA error was pending between chunks";
                return false;
            }
            if (owner.should_stop && owner.should_stop()) { err = "cancelled"; return false; }
            Chunk chunk(*this, chunk_c0[win.chunk_begin]);
            if (!chunk.execute()) return false;
            const int flow = chunk.finish();
            if (flow < 0) return false;
            if (flow > 0) break;
            continue;
        }

        std::vector<int64_t> win_tok_off(w_chunks, 0);
        {
            int64_t off = 0;
            for (size_t k = 0; k < w_chunks; ++k) {
                win_tok_off[k] = off;
                off += chunk_lens[win.chunk_begin + k];
            }
        }

        for (size_t gi = 0; gi < groups.size(); ++gi) {
            const LayerGroup& grp = groups[gi];
            const bool is_first = (gi == 0);
            const bool is_last = (gi + 1 == groups.size());
            if (owner.should_stop && owner.should_stop()) { err = "cancelled"; return false; }

            // Load [0, win_pos0) of this group's QSA layer into m.stage ONCE before the window's chunks run.
            const bool grp_has_staged_qsa = grp.qsa_ord >= 0 && ss.qsa_states[grp.qsa_ord].kv_mode == 1;
            if (grp_has_staged_qsa) {
                core::QsaState& st = ss.qsa_states[grp.qsa_ord];
                if (st.kv_disk != nullptr) {
                    if (!st.kv_disk->wait_async_flush(err)) return false;
                    const int64_t b_win0 = win_pos0 / s.page_size;
                    if (b_win0 < st.kv_disk->flushed_blocks(st.kv_disk_layer))
                        st.kv_disk->rewind_blocks(st.kv_disk_layer, b_win0);
                    else if (b_win0 > st.kv_disk->flushed_blocks(st.kv_disk_layer)) {
                        if (!st.kv_disk->flush_committed(st.kv_disk_layer, b_win0, err)) return false;
                    }
                    if (win_pos0 > 0) {
                        const int64_t hist_blocks = (win_pos0 + s.page_size - 1) / s.page_size;
                        if (!st.kv_disk->stage_to_device(st.kv_disk_layer, pools_of(m.stage, m.ident_table),
                                                         hist_blocks, m.cs, err, 0))
                            return false;
                    }
                } else {
                    if (m.history_busy && !m.sync_history_copy(err)) return false;
                    if (win_pos0 > 0) {
                        const int64_t hist_blocks = (win_pos0 + s.page_size - 1) / s.page_size;
                        if (!basalt::kernels::kv_stage_from_host(pools_of(m.stage, m.ident_table), st.host,
                                                                 core::qsa_kv_format(st), hist_blocks, s, m.cs)) {
                            err = "prefill: staging KV history";
                            return false;
                        }
                    }
                }
            }

            for (size_t k = 0; k < w_chunks; ++k) {
                if (!core::cuda_drain_error("an error was first seen between the prompt read's chunks")) {
                    err = "prefill: a CUDA error was pending between chunks";
                    return false;
                }
                if (owner.should_stop && owner.should_stop()) { err = "cancelled"; return false; }

                const size_t ci = win.chunk_begin + k;
                uint16_t* const rb_slot = reinterpret_cast<uint16_t*>(host_rb.data) + win_tok_off[k] * D;
                Chunk chunk(*this, chunk_c0[ci], grp.lb, grp.le);
                chunk.grouped = true;
                chunk.grouped_first = is_first;
                chunk.grouped_last = is_last;
                chunk.grouped_stage_live = grp_has_staged_qsa;
                chunk.grouped_rb_host = rb_slot;
                chunk.ple_pending = ple_on && is_first;

                if (!chunk.execute()) return false;

                // Preserve drafter taps populated in groups before the final group.
                if (owner.df_taps_ != nullptr && !is_last && earlier_taps > 0) {
                    const int64_t nt = owner.dflash2_tap_rows(chunk.T);
                    if (nt > 0) {
                        const size_t row_bytes = (size_t) N * sizeof(float);
                        const size_t src_pitch = (size_t) owner.df_ld_ * sizeof(float);
                        for (size_t t = 0; t < tap_group.size(); ++t) {
                            if (tap_group[t] != (int64_t) gi || tap_slot_idx[t] < 0) continue;
                            uint8_t* dst = host_taps.data + (k * (size_t) earlier_taps + (size_t) tap_slot_idx[t]) *
                                                                (size_t) tap_slot_bytes;
                            if (cudaMemcpy2DAsync(dst, row_bytes, owner.df_taps_ + t * N, src_pitch, row_bytes,
                                                  (size_t) nt, cudaMemcpyDefault, m.cs) != cudaSuccess) {
                                err = std::string("prefill: saving drafter taps: ") + cudaGetErrorString(cudaGetLastError());
                                return false;
                            }
                        }
                    }
                }

                // Restore earlier-group drafter taps before on_chunk consumes owner.df_taps_ in the final group.
                if (owner.df_taps_ != nullptr && is_last && earlier_taps > 0) {
                    const int64_t nt = owner.dflash2_tap_rows(chunk.T);
                    if (nt > 0) {
                        const size_t row_bytes = (size_t) N * sizeof(float);
                        const size_t dst_pitch = (size_t) owner.df_ld_ * sizeof(float);
                        for (size_t t = 0; t < tap_group.size(); ++t) {
                            if (tap_slot_idx[t] < 0) continue;
                            const uint8_t* src = host_taps.data +
                                                 (k * (size_t) earlier_taps + (size_t) tap_slot_idx[t]) *
                                                     (size_t) tap_slot_bytes;
                            if (cudaMemcpy2DAsync(owner.df_taps_ + t * N, dst_pitch, src, row_bytes, row_bytes,
                                                  (size_t) nt, cudaMemcpyDefault, m.cs) != cudaSuccess) {
                                err = std::string("prefill: restoring drafter taps: ") +
                                      cudaGetErrorString(cudaGetLastError());
                                return false;
                            }
                        }
                    }
                }

                if (!is_last) {
                    // Save this chunk's BF16 residual rows for the next group and retire this chunk's issuer/PLE work.
                    if (!chunk.finish_grouped_step(rb_slot)) return false;
                } else {
                    const int flow = chunk.finish();
                    if (flow < 0) return false;
                    if (flow > 0) break;
                }
            }

            // Finish all async KV saves/flushes for this group's QSA layer before the next group reuses m.stage.
            if (grp_has_staged_qsa) {
                core::QsaState& st = ss.qsa_states[grp.qsa_ord];
                if (st.kv_disk != nullptr) {
                    if (!st.kv_disk->wait_async_flush(err)) return false;
                    const int64_t win_end = win_pos0 + win.tok_count;
                    if (win_end % s.page_size != 0) {
                        if (!st.kv_disk->copy_tail_block_to_ring(st.kv_disk_layer, pools_of(m.stage, m.ident_table),
                                                                 win_end / s.page_size, m.cs, err))
                            return false;
                    }
                } else if (m.history_busy) {
                    if (!m.sync_history_copy(err)) return false;
                }
            }
        }
    }

    return finish();
}

}  // namespace basalt::prefill
