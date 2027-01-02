// src/models/qwen4exp/serve/vision.cpp - pictures on Flash-Next's slots: the encoder on free VRAM or lent cache slots, the
// pictures' rows through the prompt path, and every slot's own rows of the image position table.
//
// The rope kernels read a cell's (t, h, w) from one table (basalt/kernels/mrope.hpp).  It holds an identity range, which
// every slot without a picture reads, and ranges for the slots whose prompt reads take picture rows (kMropeSlots of them):
// a slot's windows stage their rotary positions as `offset + cell`, and its prompt reads select the rows from `offset` on
// as the table.  With a range the offset is `range * cells`.  A text cell past a slot's pictures rotates by the cell
// shifted by what its pictures take away, which the identity rows hold too: once its prompt is read, a slot gives its
// range back and its offset is that shift, so ranges are held only while pictures are read.  Both follow from the slot's
// pictures alone (their rows, their grids), which is what its running state names, so a conversation parked, restored
// or continued finds its positions again.
#include "basalt/core/device_copy.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "basalt/models/qwen4exp/vision_geometry.hpp"
#include "basalt/platform/clock.hpp"
#include "image_refusal.hpp"
#include "session.hpp"

#include <cmath>
#include <cstring>
#include <future>
#include <utility>

namespace basalt::models::qwen4exp::serve {

using basalt::model::Result;
using basalt::model::Status;

constexpr size_t kTensorVisionSpare = (size_t) 128 << 20;
constexpr size_t kPairVisionSpare = (size_t) 192 << 20;

// ---- the table's rows

bool Engine::vis_set(int b, std::vector<VisImg> imgs, bool rows, std::string& e) {
    SlotVision& sv = vis_slot[(size_t) b];
    const int64_t cells = mrope_cells();
    const int ranges = (int) ((int64_t) mrope_host.size() / 3 / cells);
    if (!rows || imgs.empty()) {   // the identity rows, shifted past the pictures; the range it leaves is the next read's
        int64_t shift = 0;
        for (const VisImg& im : imgs)
            if (im.grid()) shift += std::max(im.nx, im.ny) - im.n;
        sv.imgs = std::move(imgs);
        sv.range = 0;
        sv.off = (int32_t) shift;
        sv.dirty_from = 0;
        sv.uploaded_to = 0;
        sv.needs_sync = false;
        ver.set_slot_rope_offset(b, sv.off);
        if (pipe_batch_on) ver_b.set_slot_rope_offset(b, sv.off);
        if (tp.active) tp.ver.set_slot_rope_offset(b, sv.off);
        if (mtp_on) mtp.set_rope_offset(b, sv.off);
        return true;
    }
    int range = sv.range;
    if (range == 0) {
        std::vector<uint8_t> used((size_t) ranges, 0);
        for (const SlotVision& o2 : vis_slot) used[(size_t) o2.range] = 1;
        int r = 1;
        while (r < ranges && used[(size_t) r]) ++r;
        if (r >= ranges) {
            e = "no free rows of the image position table: " + std::to_string(ranges - 1) + " slots read pictures";
            return false;
        }
        range = r;
        sv.dirty_from = 0;
        sv.uploaded_to = 0;
        sv.needs_sync = true;   // newly acquired range: sync once before overwriting any prior owner's device rows
    } else {
        size_t same = 0;
        while (same < sv.imgs.size() && same < imgs.size() &&
               sv.imgs[same].start == imgs[same].start && sv.imgs[same].n == imgs[same].n &&
               sv.imgs[same].nx == imgs[same].nx && sv.imgs[same].ny == imgs[same].ny)
            ++same;
        int64_t diff_pos = cells;
        if (same < sv.imgs.size()) diff_pos = std::min<int64_t>(diff_pos, sv.imgs[same].start);
        if (same < imgs.size()) diff_pos = std::min<int64_t>(diff_pos, imgs[same].start);
        if (diff_pos < sv.uploaded_to) {
            sv.needs_sync = true;   // overwriting cells previously uploaded to device
            sv.uploaded_to = diff_pos;
        }
        sv.dirty_from = std::min(sv.dirty_from, diff_pos);
    }
    sv.imgs = std::move(imgs);
    sv.range = range;
    sv.off = (int32_t) (range * cells);
    ver.set_slot_rope_offset(b, sv.off);
    if (pipe_batch_on) ver_b.set_slot_rope_offset(b, sv.off);
    if (tp.active) tp.ver.set_slot_rope_offset(b, sv.off);
    if (mtp_on) mtp.set_rope_offset(b, sv.off);
    return true;
}

bool Engine::vis_ensure(int b, int64_t need_end, bool sync_upload, std::string& e) {
    if (mrope_host.empty()) return true;
    SlotVision& sv = vis_slot[(size_t) b];
    if (sv.range == 0) return true;
    const int64_t cells = mrope_cells();
    const int64_t target = std::clamp<int64_t>(need_end, 0, cells);
    const int64_t from = std::clamp<int64_t>(std::min(sv.dirty_from, sv.uploaded_to), 0, cells);
    if (from >= target) return true;

    // the rows: the identity shifted by the pictures before a cell, and a picture's own (t, h, w) = (p, p + y, p + x)
    int32_t* t = mrope_host.data() + (size_t) sv.range * (size_t) cells * 3;
    int64_t delta = 0;
    size_t idx = 0;
    while (idx < sv.imgs.size() && (int64_t) sv.imgs[idx].start + sv.imgs[idx].n <= from) {
        const VisImg& im = sv.imgs[idx++];
        if (im.grid()) delta += std::max(im.nx, im.ny) - im.n;
    }
    int64_t c = from;
    const auto text_to = [&](int64_t end) {
        const int64_t stop = std::min(end, target);
        for (; c < stop; ++c) t[c * 3] = t[c * 3 + 1] = t[c * 3 + 2] = (int32_t) (c + delta);
    };
    for (; idx < sv.imgs.size() && c < target; ++idx) {
        const VisImg& im = sv.imgs[idx];
        text_to(im.start);
        if (c >= target) break;
        const int64_t p = im.start + delta;
        const bool grid = im.grid();
        const int64_t j0 = std::max<int64_t>(0, c - im.start);
        const int64_t j_end = std::min<int64_t>(im.n, target - im.start);
        for (int64_t j = j0; j < j_end; ++j, ++c) {
            t[c * 3] = (int32_t) (grid ? p : p + j);
            t[c * 3 + 1] = (int32_t) (grid ? p + j / im.nx : p + j);
            t[c * 3 + 2] = (int32_t) (grid ? p + j % im.nx : p + j);
        }
        if (c >= (int64_t) im.start + im.n && grid) delta += std::max(im.nx, im.ny) - im.n;
    }
    text_to(target);

    if (sv.needs_sync) {
        {
            const basalt::core::OnDevice on0(0);
            if (cudaDeviceSynchronize() != cudaSuccess) {
                e = std::string("image positions: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }
        for (auto& st : stages) {
            const basalt::core::OnDevice on(st->dev);
            if (cudaDeviceSynchronize() != cudaSuccess) {
                e = std::string("image positions: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }
        if (tp.active && tp.mrope != nullptr) {
            const basalt::core::OnDevice on1(tp.dev);
            if (cudaDeviceSynchronize() != cudaSuccess) {
                e = std::string("image positions: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }
        sv.needs_sync = false;
    }

    const size_t off = ((size_t) sv.range * (size_t) cells + (size_t) from) * 3;
    const size_t bytes = (size_t) (target - from) * 3 * sizeof(int32_t);
    bool ok = true;
    {
        const basalt::core::OnDevice on0(0);
        ok = (sync_upload
                  ? basalt::core::device_copy(d_mrope + off, mrope_host.data() + off, bytes, cudaMemcpyHostToDevice)
                  : cudaMemcpyAsync(d_mrope + off, mrope_host.data() + off, bytes, cudaMemcpyHostToDevice, main_stream)) ==
             cudaSuccess;
    }
    for (auto& st : stages) {
        const basalt::core::OnDevice on(st->dev);
        ok = ok &&
             (sync_upload
                  ? basalt::core::device_copy(st->mrope + off, mrope_host.data() + off, bytes, cudaMemcpyHostToDevice)
                  : cudaMemcpyAsync(st->mrope + off, mrope_host.data() + off, bytes, cudaMemcpyHostToDevice, st->stream)) ==
                 cudaSuccess;
    }
    if (tp.active && tp.mrope != nullptr) {
        const basalt::core::OnDevice on1(tp.dev);
        ok = ok &&
             (sync_upload
                  ? basalt::core::device_copy(tp.mrope + off, mrope_host.data() + off, bytes, cudaMemcpyHostToDevice)
                  : cudaMemcpyAsync(tp.mrope + off, mrope_host.data() + off, bytes, cudaMemcpyHostToDevice, tp.stream)) ==
                 cudaSuccess;
    }
    if (!ok) { e = "the image position upload failed"; return false; }
    sv.dirty_from = target;
    sv.uploaded_to = target;
    return true;
}

// the prompt path's rope kernels read the slot's rows as their table, until vis_unselect.  A shift (a negative offset)
// starts the table before the identity rows, but a read takes text cells past the slot's pictures only, and those
// pictures hold at least as many cells as the shift takes away, so no cell reads before the table's start.
void Engine::vis_table_shift(int32_t off) {
    const int64_t shift = (int64_t) off * 3;
    {
        const basalt::core::OnDevice on0(0);
        basalt::kernels::mrope_table_set(d_mrope + shift);
    }
    for (auto& st : stages) {
        const basalt::core::OnDevice on(st->dev);
        basalt::kernels::mrope_table_set(st->mrope + shift);
    }
    if (tp.active && tp.mrope != nullptr) {
        const basalt::core::OnDevice on1(tp.dev);
        basalt::kernels::mrope_table_set(tp.mrope + shift);
    }
}

void Engine::vis_select(int b) {
    const int32_t off = vis_rope_offset(b);
    vis_table_shift(off);
    vis_sel_off_ = off;
}

void Engine::vis_unselect() {
    vis_table_shift(0);
    vis_sel_off_ = 0;
}

// the pictures a running state at `pos` names: those that start before it
std::vector<Engine::VisImg> Engine::vis_head_imgs(int b, int64_t pos) const {
    std::vector<VisImg> out;
    if (mrope_host.empty()) return out;
    for (const VisImg& im : vis_slot[(size_t) b].imgs)
        if (im.start < pos && out.size() < (size_t) kVisMaxImages) out.push_back(im);
    return out;
}

// ---- the picture rows through the prompt path

Result Engine::slot_embeddings(int b, const float* rows, int n_rows, int64_t pos, basalt::model::ImageGrid grid) {
    if (mrope_host.empty()) return {Status::NotImplemented, "qwen4exp: started without --vision"};
    if (n_rows <= 0) return {};
    if (pos < 0 || pos + n_rows > o.max_context) return {Status::Error, "qwen4exp: the picture passes the context"};
    std::string e;
    if (pos == 0) { if (const Result zr = zero_slot(b, n_rows); !zr.ok()) return zr; }
    if (pos > 0) { if (const Result pr = privatize_slot(b, pos); !pr.ok()) return pr; }
    if (const Result br = ensure_slot_backed(b, pos + n_rows); !br.ok()) return br;
    std::vector<VisImg> imgs = vis_slot[(size_t) b].imgs;
    imgs.erase(std::remove_if(imgs.begin(), imgs.end(), [&](const VisImg& im) { return im.start >= pos; }), imgs.end());
    const std::vector<VisImg> previous_imgs = imgs;
    const bool previous_rows = vis_slot[(size_t) b].range != 0;
    if ((int) imgs.size() >= kVisMaxImages)
        return {Status::Refused, "the conversation holds " + std::to_string(kVisMaxImages) + " pictures already"};
    imgs.push_back({(int32_t) pos, n_rows, grid.nx, grid.ny});
    if (!vis_set(b, std::move(imgs), true, e)) return {Status::Refused, e};
    // the rows by position, for the prompt path; the tokens are pads (the path takes the rows in their place)
    row_ptr.assign((size_t) (pos + n_rows), nullptr);
    for (int j = 0; j < n_rows; ++j) row_ptr[(size_t) (pos + j)] = rows + (size_t) j * (size_t) g.n_embd;
    std::vector<int32_t> pads((size_t) (pos + n_rows + 1), (int32_t) o.image_pad_id);
    basalt::model::PrefillRequest r;
    r.tokens = pads.data() + pos;
    r.n_tokens = n_rows;
    r.pos = pos;
    r.total_tokens = n_rows;
    r.more = true;
    sp.embd_rows = row_ptr.data();
    embedding_read_ = true;
    const int64_t bad = slot_read(b, r, e);
    embedding_read_ = false;
    sp.embd_rows = nullptr;
    if (bad != 0) {
        std::string restore_error;
        if (!vis_set(b, previous_imgs, previous_rows, restore_error))
            e += "; restoring image state failed: " + restore_error;
        return {Status::Error, e};
    }
    return {};
}

// ---- the encoder

// Take the limit once so an image keeps its rows across turns, even as the cache lends slots to KV.
void Engine::size_vision() {
    if (!o.vision_in_engine) return;
    const auto geo = vision_geometry();
    const auto bytes = [&](int tokens) { return vis_enc.arena_bytes(tokens); };
    if (!tp.active) {
        if (pf_parts.empty()) return;
        // Only the main card lends to the encoder. vis_attach still checks the live loan and can reclaim spare KV.
        const size_t room = (size_t) pf_parts.front().cache->full_bytes();
        const int fit = image_tokens_for_bytes(room, geo.min_tokens, geo.max_tokens, bytes);
        if (fit == geo.max_tokens) return;
        if (!fit) {
            basalt::log::warn("basalt serve", "dynamic vision: CUDA0 expert cache holds %zu MiB, a %d-token "
                              "image needs %zu MiB", room >> 20, geo.min_tokens, bytes(geo.min_tokens) >> 20);
            return;
        }
        vis_cache_limit = fit;
        basalt::log::warn("basalt serve", "dynamic vision: CUDA0 expert cache holds %zu MiB, %zu MiB needed for "
                          "%d image tokens. Larger images fit within %d tokens",
                          room >> 20, bytes(geo.max_tokens) >> 20, geo.max_tokens, fit);
        return;
    }
    // Tensor mode keeps both halves of every expert resident and uses the second card's free VRAM.
    const basalt::core::OnDevice on_vis(tp.dev);
    size_t free_b = 0, total_b = 0;
    if (const cudaError_t status = basalt::core::gpu_mem_info(&free_b, &total_b); status != cudaSuccess) {
        (void) cudaGetLastError();
        basalt::log::warn("basalt serve", "TP=2 dynamic vision: CUDA%d free VRAM query failed (%s)", tp.dev,
                          cudaGetErrorString(status));
        return;
    }
    const size_t room = free_b > kTensorVisionSpare ? free_b - kTensorVisionSpare : 0;
    const int fit = image_tokens_for_bytes(room, geo.min_tokens, geo.max_tokens, bytes);
    if (fit == geo.max_tokens) return;
    if (!fit) {
        basalt::log::warn("basalt serve", "TP=2 dynamic vision: CUDA%d has %zu MiB for images, even a %d-token "
                          "image needs %zu MiB. Lower --max-running or --max-context",
                          tp.dev, room >> 20, geo.min_tokens, bytes(geo.min_tokens) >> 20);
        return;
    }
    vis_max_tokens = fit;
    const int side = (int) std::sqrt((double) fit) * geo.patch * geo.merge;
    basalt::log::warn("basalt serve", "TP=2 dynamic vision: CUDA%d has %zu MiB for images, %zu MiB needed for "
                      "%d image tokens. Larger images are scaled to %d tokens (%dx%d square). Lower --max-running or "
                      "--max-context for more",
                      tp.dev, room >> 20, bytes(geo.max_tokens) >> 20, geo.max_tokens, fit, side, side);
}

// Outside tensor mode the encoder works in the last slots of the expert cache: the experts there are marked
// missing meanwhile, and vis_detach gives each its expert back from RAM or the mapped experts file.
bool Engine::vis_attach(int64_t tokens, std::string& e, bool prefer_resident, bool* capacity_refused) {
    if (capacity_refused != nullptr) *capacity_refused = false;
    if (!o.vision_in_engine) { e = "this engine was started without --vision"; return false; }
    if (tp.active) {
        if (vis_attached_tokens >= tokens) return true;
        if (vis_attached_tokens > 0) vis_detach();
        ba_join();
        if (!commit_settle(e) || !ver.wait_commit(e)) return false;
        const basalt::core::OnDevice on_vis(tp.dev);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            e = std::string("device: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        const size_t minimum = vis_enc.arena_bytes((int) tokens);
        const size_t resident = vis_enc.resident_arena_bytes((int) tokens);
        size_t bytes = minimum;
        size_t free_b = 0, total_b = 0;
        const cudaError_t memory = basalt::core::gpu_mem_info(&free_b, &total_b);
        if (memory == cudaSuccess && free_b > kTensorVisionSpare && resident <= free_b - kTensorVisionSpare)
            bytes = resident;
        else if (memory != cudaSuccess)
            (void) cudaGetLastError();
        void* buf = nullptr;
        cudaError_t allocated = cudaMalloc(&buf, bytes);
        if (allocated == cudaErrorMemoryAllocation && bytes != minimum) {
            (void) cudaGetLastError();
            bytes = minimum;
            allocated = cudaMalloc(&buf, bytes);
        }
        if (allocated != cudaSuccess) {
            const std::string why = cudaGetErrorString(allocated);
            (void) cudaGetLastError();
            if (allocated == cudaErrorMemoryAllocation && capacity_refused != nullptr) *capacity_refused = true;
            e = "TP=2 dynamic vision: could not allocate " + std::to_string(bytes >> 20) + " MiB on CUDA" +
                std::to_string(tp.dev) + " (" + why + "). Lower --max-running or --max-context";
            if (tokens > vision_geometry().min_tokens) e += " or use a smaller image";
            return false;
        }
        std::string eerr;
        if (!vis_enc.attach(buf, bytes, (int) tokens, eerr)) {
            cudaFree(buf);
            e = eerr.empty() ? "the encoder could not be placed" : eerr;
            return false;
        }
        vis_tp_buf = buf;
        vis_attached_tokens = tokens;
        return true;
    }
    if (pf_parts.empty()) { e = "the in-engine image encoder needs an expert cache"; return false; }
    if (vis_attached_tokens >= tokens) return true;
    if (vis_attached_tokens > 0) vis_detach();
    ba_join();
    // the encoder runs on the main card: make it current for the whole borrow, refill and table upload (the caller's
    // thread may have been left on a stage's device).  The stage cards are touched only by the res_upload below.
    const basalt::core::OnDevice on_main(0);
    if (!ver.wait_commit(e) || !finish_loan_return(true, e)) return false;
    apply_pending(true);
    if (!xq_drain()) { e = "an adaptive swap failed"; return false; }
    if (cudaDeviceSynchronize() != cudaSuccess) { e = std::string("device: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    if (!prompt_loan_return(e) || !vis_loan_return(e)) return false;
    PfPart& p = pf_parts[0];
    for (const PfPart& q : pf_parts)
        if (!q.lent.empty()) { e = "a prompt's loan is still out (transient; its read returns it)"; return false; }
    const uint64_t need = vis_enc.arena_bytes(tokens);
    // The room: prefer the main card's cache tail down to the first slot whose expert has no RAM copy (or the prompt
    // path's loan), and fall back to the mapped experts file when the live cache holds the encode. A layer split keeps
    // only its own layers in this cache (the others' host_res values are another cache's slot numbers), so the floor
    // is read over this card's rows alone.
    std::vector<uint8_t> in_ram;
    if (srcp == &src && src.complement_ready()) {
        in_ram.resize(host_res.size());
        for (size_t i = 0; i < host_res.size(); ++i) {
            const int64_t l = (int64_t) i / g.n_expert;
            in_ram[i] = src.resident_blob(l, (int64_t) i % g.n_expert) != nullptr;
        }
    }
    const size_t row0 = (size_t) std::max<int64_t>(0, p.lb) * (size_t) g.n_expert;
    const size_t row1 = (size_t) std::max<int64_t>(0, p.le) * (size_t) g.n_expert;
    // The prompt path may hold no loan at all (a split's main card often keeps its own buffers), so `first` is -1 and
    // the whole tail down to the floor is lendable.
    const bool file_refill = srcp == &src;
    auto lendable = [&](bool allow_file) {
        const int64_t floor = basalt::program::image_lend_floor_rows(host_res, in_ram, p.cache->slots(), row0, row1);
        return basalt::program::image_lend_room(p.cache->slots(), floor, p.first, allow_file);
    };
    auto need_kv_giveback = [&](int64_t need_slots, int64_t ram_room) {
        return basalt::program::image_kv_giveback_needed(need_slots, p.cache->slots(), ram_room, host_res, in_ram,
                                                         row0, row1, file_refill);
    };
    int64_t k = serve_loans::cache_slots_for(*p.cache, need), room = lendable(false);
    if (need_kv_giveback(k, room) && kv_floor > 0 && p.cache->segmented() && need <= (uint64_t) p.cache->full_bytes()) {
        // The encoder is on CUDA0. Return only the backing beyond its sessions' live cells, then regrow
        // the cache after each trim so there is no need to touch a different card's KV or evict a conversation.
        std::vector<basalt::program::KvHold> holds;
        holds.reserve(vis_kv_holds.size());
        for (size_t b = 0; b < vis_kv_holds.size(); ++b) {
            auto& s = slot_state((int) b);
            const auto& hold = vis_kv_holds[b];
            holds.push_back({basalt::core::session_kv_cells(s),
                             std::min<int64_t>(s.max_cells, hold.positions + (hold.active ? kKvWindowCells : 0)),
                             hold.active});
        }
        int64_t given = 0;
        for (const auto& [b, keep] : basalt::program::kv_giveback_order(holds, o.batch > 0 ? 0 : kv_floor)) {
            auto& s = slot_state(b);
            if (!kv_release(s, keep, e)) return false;
            given += holds[(size_t) b].backed - basalt::core::session_kv_cells(s);
            // Per-expert slot sizes can vary, so both room and the required slot count depend on the live tail.
            k = serve_loans::cache_slots_for(*p.cache, need);
            room = lendable(false);
            if (!need_kv_giveback(k, room)) break;
        }
        if (given > 0)
            basalt::log::info("basalt serve", "image encoder: %lld spare KV cells given back for the encode", (long long) given);
    }
    const int64_t usable = file_refill ? lendable(true) : room;
    if (k <= 0 || k > usable) {
        e = image_lend_refusal(k, usable, need, p.cache->slots(), p.cache->bytes());
        if (capacity_refused != nullptr) *capacity_refused = true;
        return false;
    }
    const uint64_t resident = prefer_resident ? vis_enc.resident_arena_bytes((int) tokens) : 0;
    const int64_t k_res = resident > need ? serve_loans::cache_slots_for(*p.cache, resident) : 0;
    k = image_attach_slots(k, k_res, usable, prefer_resident);
    const int32_t first = (int32_t) (p.cache->slots() - k);
    p.lent_chunk = 0;   // the encoder's loan: a read that lent nothing may have left its chunk here
    for (int64_t l = p.lb; l < p.le; ++l)
        for (int64_t ex = 0; ex < g.n_expert; ++ex) {
            const size_t i = (size_t) (l * g.n_expert + ex);
            if (host_res[i] >= first) {
                p.lent.emplace_back((int32_t) i, host_res[i]);
                host_res[i] = basalt::core::kNotResident;
            }
        }
    res_upload();
    std::string eerr;
    if (!vis_enc.attach(p.cache->device_slot(first), part_bytes(p, first), (int) tokens, eerr)) {
        e = eerr.empty() ? "the encoder could not be placed" : eerr;
        vis_detach();
        return false;
    }
    vis_attached_tokens = tokens;
    return true;
}

// the encoder leaves the lent slots and their experts go back. A refill that fails leaves the slots lent and their experts
// off the card: what next needs every loan home (an image, a KV move, VRAM) tries it again, and a prompt read may take
// the slots over.
void Engine::vis_detach() {
    if (tp.active) {
        const basalt::core::OnDevice on_vis(tp.dev);
        if (vis_attached_tokens > 0) vis_enc.detach();
        if (vis_tp_buf != nullptr) {
            cudaFree(vis_tp_buf);
            vis_tp_buf = nullptr;
        }
        vis_attached_tokens = 0;
        return;
    }
    if (pf_parts.empty()) return;
    const basalt::core::OnDevice on_main(0);
    PfPart& p = pf_parts[0];
    if (vis_attached_tokens > 0) vis_enc.detach();
    vis_attached_tokens = 0;
    // a prompt read's loan refused the encoder: its slots, chunk and layout stay the read's
    if (basalt::program::prompt_loan_out(p.lent.size(), p.lent_chunk)) return;
    p.first_now = -1;   // the encoder wrote over the prompt path's buffers: its next loan lays them out again
    std::string e;
    if (!vis_loan_return(e)) basalt::log::error("basalt serve", "%s", e.c_str());
}

// the slots an encode left lent get their experts back from RAM or the mapped file, in the same slots, then the table
// goes up again. True when nothing is owed; a prompt read's loan is left alone.
bool Engine::vis_loan_return(std::string& e) {
    if (tp.active || pf_parts.empty()) return true;
    PfPart& p = pf_parts[0];
    if (!basalt::program::image_loan_owed(vis_attached_tokens > 0, p.lent.size(), p.lent_chunk)) return true;
    // the refill targets the main card's cache: its own device must be current while the copies are queued
    const basalt::core::OnDevice on_main(0);
    std::string why;
    if (!basalt::program::return_loan(p.lent, host_res, [&] {
            return p.cache->refill_queued(*srcp, p.lent, why) &&
                   p.cache->sync_queued(why, /*drain_on_failure=*/true);
        })) {
        e = "image encoder: refilling the expert cache failed: " + why;
        return false;
    }
    res_upload();
    return true;
}

bool Engine::aux_vis_attach(int64_t tokens, std::string& e) {
    if (aux_vis_enc == nullptr || tokens <= 0) { e = "the independent image encoder is unavailable"; return false; }
    if (aux_vis_attached_tokens >= tokens) return true;
    aux_vis_detach();
    if (aux_vis_failed || aux_vis_buf != nullptr) {
        e = "qwen4exp: independent image encoder cleanup failed";
        return false;
    }
    const basalt::core::OnDevice on_aux(0);
    if (!on_aux.ok()) {
        (void) cudaGetLastError();
        e = "qwen4exp: cannot select CUDA0 for paired image setup";
        return false;
    }
    if (!aux_vis_enc->create(e)) {
        if (e.empty()) e = "qwen4exp: independent image encoder handle setup failed";
        return false;
    }
    int selected = -1;
    if (cudaGetDevice(&selected) != cudaSuccess || selected != 0) {
        (void) cudaGetLastError();
        e = "qwen4exp: CUDA0 was lost after paired image handle setup";
        return false;
    }
    const size_t bytes = aux_vis_enc->arena_bytes((int) tokens);
    size_t free_b = 0, total_b = 0;
    if (basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess ||
        !pair_arena_fits(free_b, 0, bytes, kPairVisionSpare)) {
        (void) cudaGetLastError();
        e = "qwen4exp: insufficient CUDA0 room after paired image handle setup";
        return false;
    }
    (void) total_b;
    void* buffer = nullptr;
    if (cudaMalloc(&buffer, bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        e = "qwen4exp: independent image encoder allocation failed";
        return false;
    }
    // The command owns the buffer before attach, so even an exception unwinds through images_done().
    aux_vis_buf = buffer;
    aux_vis_bytes = bytes;
    if (!aux_vis_enc->attach(buffer, bytes, (int) tokens, e)) {
        aux_vis_detach();
        if (e.empty()) e = "qwen4exp: independent image encoder attach failed";
        return false;
    }
    aux_vis_attached_tokens = tokens;
    return true;
}

void Engine::aux_vis_detach() {
    if (aux_vis_buf == nullptr || aux_vis_failed) return;
    const basalt::core::OnDevice on_aux(0);
    if (!on_aux.ok()) {
        (void) cudaGetLastError();
        aux_vis_command = false;
        basalt::log::error("basalt serve", "paired image encoder cleanup could not select CUDA0");
        return;
    }
    aux_vis_enc->detach();
    const cudaError_t prior = cudaGetLastError();
    const cudaError_t released = cudaFree(aux_vis_buf);
    if (prior != cudaSuccess || released != cudaSuccess) {
        // A free can surface an earlier asynchronous error. Never retry or credit uncertain room.
        aux_vis_command = false;
        aux_vis_failed = true;
        basalt::log::error("basalt serve", "paired image encoder cleanup failed (stream: %s, release: %s)",
                           cudaGetErrorString(prior), cudaGetErrorString(released));
        (void) cudaGetLastError();
    }
    aux_vis_buf = nullptr;
    aux_vis_bytes = 0;
    aux_vis_attached_tokens = 0;
}

bool Engine::vis_encode(const std::vector<float>& patches, basalt::vision::Size sz, std::vector<float>& rows, std::string& e) {
    if (!vis_attach(std::max<int64_t>((int64_t) (sz.w / 16) * (sz.h / 16) / 4, 1), e, vis_prefer_resident)) return false;
    const basalt::core::OnDevice on_vis(tp.active ? tp.dev : 0);
    if (!vis_enc.encode(patches, sz, rows)) {
        e = "the vision encoder failed: " + vis_enc.last_error();
        return false;
    }
    return true;
}

// ---- the session's side

bool Session::reads_patches() const { return e_.o.vision_in_engine; }

namespace {

struct PreparedImage {
    std::vector<float> patches;
    basalt::vision::Size size{};
    basalt::model::ImageGrid grid{};
};

Result prepare_image(const uint8_t* data, size_t bytes, const basalt::vision::Geometry& geo, PreparedImage& out,
                     int cache_limit = 0) {
    basalt::vision::Image img;
    std::vector<uint8_t> alpha;
    std::string err;
    if (!basalt::vision::decode_image(data, bytes, img, err, basalt::vision::kMaxImagePixels, &alpha))
        return {Status::Error, err};
    basalt::vision::over_white(img, alpha);
    out.size = cache_image_size(img.w, img.h, geo, cache_limit);
    std::vector<float> planar;
    basalt::vision::normalize_planar(basalt::vision::to_canvas(img, out.size), planar);
    basalt::vision::patchify(planar, out.size, geo, out.patches);
    out.grid = {out.size.w / (geo.patch * geo.merge), out.size.h / (geo.patch * geo.merge), out.size.w, out.size.h};
    return {};
}

}  // namespace

int Session::image_tokens(int w, int h) const {
    const auto geo = image_geometry(vision_geometry(), e_.vis_max_tokens);
    const basalt::vision::Size size = basalt::vision::fit_size(w, h, geo);
    return size.w / (geo.patch * geo.merge) * (size.h / (geo.patch * geo.merge));
}

Result Session::encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, basalt::model::ImageGrid& grid) {
    if (!e_.o.vision_in_engine) return {Status::NotImplemented, "qwen4exp: started without --vision"};
    PreparedImage image;
    const auto geo = image_geometry(vision_geometry(), e_.vis_max_tokens);
    if (Result r = prepare_image(data, bytes, geo, image, e_.vis_cache_limit); !r.ok()) return r;
    if (Result r = encode_patches(image.patches, image.size.w, image.size.h, rows); !r.ok()) return r;
    n_rows = (int) (rows.size() / (size_t) e_.g.n_embd);
    grid = image.grid;
    return {};
}

Result Session::encode_images(const std::vector<std::vector<uint8_t>>& files,
                              const std::function<bool(size_t, basalt::model::ImageEncoding&&)>& done) {
    if (!e_.o.vision_in_engine) return {Status::NotImplemented, "qwen4exp: started without --vision"};
    // Pre-size the shared device arena to the largest valid picture in the batch so ascending sizes do not detach,
    // refill evicted expert slots, and re-borrow mid-request. Ignore a pre-attach refusal so earlier pictures still
    // run in order before an oversized one reports its own refusal.
    const auto geo = image_geometry(vision_geometry(), e_.vis_max_tokens);
    const int stride = geo.patch * geo.merge;
    int64_t peak_tokens = 0;
    for (const auto& file : files) {
        basalt::vision::Size dims{};
        std::string herr;
        if (!basalt::vision::image_dimensions(file.data(), file.size(), dims, herr)) break;
        const basalt::vision::Size sz = cache_image_size(dims.w, dims.h, geo, e_.vis_cache_limit);
        const int64_t tok = std::max<int64_t>((int64_t) (sz.w / stride) * (sz.h / stride), 1);
        peak_tokens = std::max(peak_tokens, tok);
    }
    Result out;
    const bool prefer_resident = files.size() > 1 || e_.vis_prefer_resident;
    run_image_batch(
        files.size(), peak_tokens, e_.vis_attached_tokens,
        [&](int64_t tokens) {
            std::string attach_err;
            bool capacity_refused = false;
            if (e_.vis_attach(tokens, attach_err, prefer_resident, &capacity_refused)) return ImageAttachStatus::Ok;
            if (capacity_refused) return ImageAttachStatus::CapacityRefused;
            out = {Status::Error, attach_err};
            return ImageAttachStatus::Error;
        },
        [&](size_t i) {
            basalt::model::ImageEncoding enc;
            const Result r = encode_image(files[i].data(), files[i].size(), enc.rows, enc.n_rows, enc.grid);
            if (!r.ok()) {
                out = r;
                return false;
            }
            return done(i, std::move(enc));
        });
    return out;
}

Result Session::encode_image_pair(const uint8_t* first_data, size_t first_bytes, const uint8_t* second_data,
                                  size_t second_bytes, basalt::model::ImageEncoding& first_out,
                                  basalt::model::ImageEncoding& second_out) {
    if (!e_.o.vision_in_engine || !e_.tp.active || e_.aux_vis_enc == nullptr || !e_.aux_vis_command)
        return {Status::NotImplemented, "qwen4exp: no independent image encoder"};

    // Reject an obviously impossible pair before either full image decode. The exact fitted arena is checked again below.
    try {
        const basalt::core::OnDevice on_aux(0);
        if (!on_aux.ok()) {
            (void) cudaGetLastError();
            return {Status::NotImplemented, "qwen4exp: cannot select CUDA0 for paired image admission"};
        }
        size_t free_b = 0, total_b = 0;
        const size_t minimum = e_.aux_vis_enc->arena_bytes(1);
        if (e_.aux_vis_attached_tokens < 1 &&
            (basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess ||
             !pair_arena_fits(free_b, e_.aux_vis_bytes, minimum, kPairVisionSpare))) {
            (void) cudaGetLastError();
            return {Status::NotImplemented, "qwen4exp: insufficient CUDA0 room for the minimum paired image arena"};
        }
        (void) total_b;
    } catch (...) {
        return {Status::NotImplemented, "qwen4exp: independent image admission failed"};
    }

    const basalt::vision::Geometry geo = image_geometry(vision_geometry(), e_.vis_max_tokens);
    basalt::vision::Size first_dims, second_dims;
    std::string header_err;
    if (!basalt::vision::image_dimensions(first_data, first_bytes, first_dims, header_err) ||
        !basalt::vision::image_dimensions(second_data, second_bytes, second_dims, header_err))
        return {Status::NotImplemented, "qwen4exp: paired image header unavailable: " + header_err};
    auto area = [](basalt::vision::Size s) -> int64_t { return (int64_t) s.w * s.h; };
    if (!pair_decode_fits(first_dims, second_dims))
        return {Status::NotImplemented, "qwen4exp: paired decode too large"};
    auto main_size = basalt::vision::fit_size(first_dims.w, first_dims.h, geo);
    auto aux_size = basalt::vision::fit_size(second_dims.w, second_dims.h, geo);
    const int side = geo.patch * geo.merge;
    int main_tokens = (int) (area(main_size) / (side * side));
    int aux_tokens = (int) (area(aux_size) / (side * side));
    if (!pair_worth_staging(main_tokens, aux_tokens, e_.vis_attached_tokens, e_.aux_vis_attached_tokens))
        return {Status::NotImplemented, "qwen4exp: prefer serial image reuse"};

    // Put the larger view on the primary, whose budget determined the fit. Bind outputs in input order, including
    // per-image timings. CUDA0 only needs room for the smaller independent arena.
    const bool reverse = aux_tokens > main_tokens;
    auto& first = reverse ? second_out : first_out;
    auto& second = reverse ? first_out : second_out;
    if (reverse) {
        std::swap(first_data, second_data);
        std::swap(first_bytes, second_bytes);
        std::swap(main_size, aux_size);
        std::swap(main_tokens, aux_tokens);
    }
    const size_t arena_bytes = e_.aux_vis_enc->arena_bytes(aux_tokens);
    try {
        const basalt::core::OnDevice on_aux(0);
        if (!on_aux.ok()) {
            (void) cudaGetLastError();
            return {Status::NotImplemented, "qwen4exp: cannot select CUDA0 for fitted pair admission"};
        }
        size_t free_b = 0, total_b = 0;
        if (e_.aux_vis_attached_tokens < aux_tokens &&
            (basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess ||
             !pair_arena_fits(free_b, e_.aux_vis_bytes, arena_bytes, kPairVisionSpare))) {
            (void) cudaGetLastError();
            return {Status::NotImplemented, "qwen4exp: insufficient CUDA0 room for the fitted paired image arena"};
        }
        (void) total_b;
    } catch (...) {
        return {Status::NotImplemented, "qwen4exp: fitted paired image admission failed"};
    }

    using Timer = std::chrono::steady_clock;
    const auto ms = [](Timer::duration time) { return (int) std::chrono::duration_cast<std::chrono::milliseconds>(time).count(); };
    Timer::duration first_prep{}, second_prep{};
    Timer::time_point auxiliary_setup{};
    Timer::duration second_upload{};
    PreparedImage a, b;
    // Join both host preparations before either GPU is dispatched. A decline still allows the ordered serial path.
    try {
        auto decoding = std::async(std::launch::async, [&]() {
            const auto start = Timer::now();
            Result r = prepare_image(first_data, first_bytes, geo, a);
            first_prep = Timer::now() - start;
            return r;
        });
        const auto start = Timer::now();
        const Result secondary = prepare_image(second_data, second_bytes, geo, b);
        second_prep = Timer::now() - start;
        const Result primary = decoding.get();
        if (!primary.ok() || !secondary.ok())
            return {Status::NotImplemented, "qwen4exp: paired preprocessing unavailable"};
        if (!(a.size == main_size) || !(b.size == aux_size))
            return {Status::NotImplemented, "qwen4exp: paired image dimensions changed during decode"};
        auxiliary_setup = Timer::now();
    } catch (...) {
        return {Status::NotImplemented, "qwen4exp: paired preprocessing failed"};
    }

    std::string upload_error;
    std::future<bool> upload;
    const bool reused_auxiliary = e_.aux_vis_attached_tokens >= aux_tokens;
    if (!reused_auxiliary) {
        try {
            // Stage the same immutable weights on both devices concurrently. Neither encoder runs until both uploads join.
            upload = std::async(std::launch::async, [&]() {
                const bool attached = e_.aux_vis_attach(aux_tokens, upload_error);
                second_upload = Timer::now() - auxiliary_setup;
                return attached;
            });
        } catch (...) {
            return {Status::NotImplemented, "qwen4exp: independent image encoder setup failed"};
        }
    }

    // Attaching the primary may settle a deferred commit. Preserve its failure, including if the other upload throws.
    // The upload future joins before the command can release its arena on every early return.
    std::string primary_error;
    const auto attach_start = Timer::now();
    if (!e_.vis_attach(main_tokens, primary_error)) return {Status::Error, primary_error};
    const auto first_upload = Timer::now() - attach_start;
    if (upload.valid()) {
        bool attached = false;
        try { attached = upload.get(); }
        catch (...) { return {Status::Error, "qwen4exp: independent image encoder setup failed"}; }
        if (!attached)
            return {Status::NotImplemented,
                    upload_error.empty() ? "qwen4exp: independent image encoder attach failed" : upload_error};
    }

    std::future<Result> auxiliary;
    try {
        auxiliary = std::async(std::launch::async, [&]() -> Result {
            const auto encode_start = Timer::now();
            const basalt::core::OnDevice on_aux(0);
            if (!on_aux.ok()) {
                (void) cudaGetLastError();
                return {Status::Error, "the independent vision worker cannot select CUDA0"};
            }
            const bool ok = e_.aux_vis_enc->encode(b.patches, b.size, second.rows);
            const std::string err = ok ? std::string{} : e_.aux_vis_enc->last_error();
            if (!ok) return {Status::Error, "the independent vision encoder failed: " + err};
            second.n_rows = (int) (second.rows.size() / (size_t) e_.g.n_embd);
            second.grid = b.grid;
            second.encoder_ms = ms(second_prep + second_upload + (Timer::now() - encode_start));
            return {};
        });
    } catch (...) {
        return {Status::NotImplemented, "qwen4exp: independent image worker unavailable"};
    }
    try {
        const auto first_start = Timer::now();
        const Result primary = encode_patches(a.patches, a.size.w, a.size.h, first.rows);
        first.encoder_ms = ms(first_prep + first_upload + (Timer::now() - first_start));
        const Result secondary = auxiliary.get();
        if (!primary.ok()) return primary;
        if (!secondary.ok()) return secondary;
        first.n_rows = (int) (first.rows.size() / (size_t) e_.g.n_embd);
        first.grid = a.grid;
        if (reused_auxiliary && basalt::core::diagnostics().decode_timing)
            basalt::log::info("basalt serve", "paired image encoder: reused a %lld-token auxiliary arena for %d tokens",
                              (long long) e_.aux_vis_attached_tokens, aux_tokens);
        return {};
    } catch (...) {
        // Future destruction waits before the command-scoped auxiliary arena can be detached.
        return {Status::Error, "qwen4exp: paired image worker failed"};
    }
}

Result Session::encode_patches(const std::vector<float>& patches, int w, int h, std::vector<float>& rows) {
    std::string err;
    if (!e_.vis_encode(patches, basalt::vision::Size{w, h}, rows, err)) return {Status::Error, err};
    return {};
}

void Session::images_begin(const std::vector<ImageKvHold>& holds) {
    e_.aux_vis_detach();
    e_.aux_vis_command = !e_.aux_vis_failed && e_.aux_vis_buf == nullptr;
    e_.vis_prefer_resident = false;
    e_.vis_kv_holds = holds;
}

void Session::images_expect(int count) {
    if (count > 1) e_.vis_prefer_resident = true;
}

void Session::images_done() {
    e_.aux_vis_command = false;
    e_.aux_vis_detach();
    e_.vis_detach();
    e_.vis_prefer_resident = false;
    e_.vis_kv_holds.clear();
}

Result Session::prefill_embeddings(const float* rows, int n_rows, int64_t pos, basalt::model::ImageGrid grid,
                                   const basalt::model::PrefillCallbacks&) {
    clear_drawn();
    reading_ = true;
    return e_.slot_embeddings(b_, rows, n_rows, pos, grid);
}

}  // namespace basalt::models::qwen4exp::serve
