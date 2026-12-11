// src/models/qwen4exp/serve/qfn_vision.cpp - pictures on Flash-Next's slots: the encoder on the expert cache's lent tail, the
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
#include "qfn_session.hpp"

#include <cstring>

namespace basalt::models::qwen4exp::serve {

using basalt::model::Result;
using basalt::model::Status;

// ---- the table's rows

bool QfnEngine::vis_set(int b, std::vector<VisImg> imgs, bool rows, std::string& e) {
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
        ver.set_slot_rope_offset(b, sv.off);
        if (tp.active) tp.ver.set_slot_rope_offset(b, sv.off);
        if (pipe_on) ver_b.set_slot_rope_offset(b, sv.off);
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
    }
    // the rows: the identity shifted by the pictures before a cell, and a picture's own (t, h, w) = (p, p + y, p + x)
    int32_t* t = mrope_host.data() + (size_t) range * (size_t) cells * 3;
    int64_t delta = 0, c = 0;
    const auto text_to = [&](int64_t end) {
        for (; c < end && c < cells; ++c) t[c * 3] = t[c * 3 + 1] = t[c * 3 + 2] = (int32_t) (c + delta);
    };
    for (const VisImg& im : imgs) {
        text_to(im.start);
        const int64_t p = im.start + delta;
        const bool grid = im.grid();
        for (int64_t j = 0; j < im.n && c < cells; ++j, ++c) {
            t[c * 3] = (int32_t) (grid ? p : p + j);
            t[c * 3 + 1] = (int32_t) (grid ? p + j / im.nx : p + j);
            t[c * 3 + 2] = (int32_t) (grid ? p + j % im.nx : p + j);
        }
        if (grid) delta += std::max(im.nx, im.ny) - im.n;
    }
    text_to(cells);
    const size_t off = (size_t) range * (size_t) cells * 3, bytes = (size_t) cells * 3 * sizeof(int32_t);
    if (cudaDeviceSynchronize() != cudaSuccess) { e = std::string("image positions: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    bool ok = true;
    {
        const basalt::core::OnDevice on0(0);
        ok = basalt::core::device_copy(d_mrope + off, mrope_host.data() + off, bytes, cudaMemcpyHostToDevice) == cudaSuccess;
    }
    for (auto& st : stages) {
        const basalt::core::OnDevice on(st->dev);
        ok = ok && basalt::core::device_copy(st->mrope + off, mrope_host.data() + off, bytes, cudaMemcpyHostToDevice) == cudaSuccess;
    }
    if (tp.active && tp.mrope != nullptr) {
        const basalt::core::OnDevice on1(tp.dev);
        ok = ok && basalt::core::device_copy(tp.mrope + off, mrope_host.data() + off, bytes, cudaMemcpyHostToDevice) == cudaSuccess;
    }
    if (!ok) { e = "the image position upload failed"; return false; }
    sv.imgs = std::move(imgs);
    sv.range = range;
    sv.off = (int32_t) (range * cells);
    ver.set_slot_rope_offset(b, sv.off);
    if (tp.active) tp.ver.set_slot_rope_offset(b, sv.off);
    if (pipe_on) ver_b.set_slot_rope_offset(b, sv.off);
    if (mtp_on) mtp.set_rope_offset(b, sv.off);
    return true;
}

// the prompt path's rope kernels read the slot's rows as their table, until vis_unselect.  A shift (a negative offset)
// starts the table before the identity rows, but a read takes text cells past the slot's pictures only, and those
// pictures hold at least as many cells as the shift takes away, so no cell reads before the table's start.
void QfnEngine::vis_select(int b) {
    const int64_t off = (int64_t) vis_rope_offset(b) * 3;
    {
        const basalt::core::OnDevice on0(0);
        basalt::kernels::mrope_table_set(d_mrope + off);
    }
    for (auto& st : stages) {
        const basalt::core::OnDevice on(st->dev);
        basalt::kernels::mrope_table_set(st->mrope + off);
    }
    if (tp.active && tp.mrope != nullptr) {
        const basalt::core::OnDevice on1(tp.dev);
        basalt::kernels::mrope_table_set(tp.mrope + off);
    }
}

void QfnEngine::vis_unselect() {
    {
        const basalt::core::OnDevice on0(0);
        basalt::kernels::mrope_table_set(d_mrope);
    }
    for (auto& st : stages) {
        const basalt::core::OnDevice on(st->dev);
        basalt::kernels::mrope_table_set(st->mrope);
    }
    if (tp.active && tp.mrope != nullptr) {
        const basalt::core::OnDevice on1(tp.dev);
        basalt::kernels::mrope_table_set(tp.mrope);
    }
}

// the pictures a running state at `pos` names: those that start before it
std::vector<QfnEngine::VisImg> QfnEngine::vis_head_imgs(int b, int64_t pos) const {
    std::vector<VisImg> out;
    if (mrope_host.empty()) return out;
    for (const VisImg& im : vis_slot[(size_t) b].imgs)
        if (im.start < pos && out.size() < (size_t) kVisMaxImages) out.push_back(im);
    return out;
}

// ---- the picture rows through the prompt path

Result QfnEngine::slot_embeddings(int b, const float* rows, int n_rows, int64_t pos, basalt::model::ImageGrid grid) {
    if (mrope_host.empty()) return {Status::NotImplemented, "qwen4exp: started without --vision"};
    if (n_rows <= 0) return {};
    if (pos < 0 || pos + n_rows > o.max_context) return {Status::Error, "qwen4exp: the picture passes the context"};
    std::string e;
    if (pos == 0 && !zero_slot(b, e)) return {Status::Error, e};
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

// The encoder works in the last slots of the expert cache, as a prompt read's buffers do: the experts there are marked
// missing meanwhile, and vis_detach gives each its expert back from RAM.
bool QfnEngine::vis_attach(int64_t tokens, std::string& e) {
    if (!o.vision_in_engine) { e = "this engine was started without --vision"; return false; }
    if (tp.active) {
        if (vis_attached_tokens >= tokens) return true;
        if (vis_attached_tokens > 0) vis_detach();
        ba_join();
        if (!wait_all_commits(e)) return false;
        const basalt::core::OnDevice on_vis(tp.dev);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            e = std::string("device: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        const size_t bytes = vis_enc.arena_bytes((int) tokens);
        void* buf = nullptr;
        if (cudaMalloc(&buf, bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            e = "TP=2 dynamic vision: could not allocate " + std::to_string((long long) (bytes >> 20)) +
                " MiB on CUDA" + std::to_string(tp.dev);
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
    if (pf_parts.size() != 1 || pf_parts[0].first < 0 || !stages.empty()) {
        e = "the in-engine image encoder needs one GPU's expert cache with a prompt lend region";
        return false;
    }
    if (vis_attached_tokens >= tokens) return true;
    if (vis_attached_tokens > 0) vis_detach();
    ba_join();
    if (!wait_all_commits(e)) return false;
    apply_pending(true);
    if (!xq_drain()) { e = "an adaptive swap failed"; return false; }
    if (cudaDeviceSynchronize() != cudaSuccess) { e = std::string("device: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    PfPart& p = pf_parts[0];
    if (!p.lent.empty()) { e = "a prompt's loan is still out"; return false; }
    const int64_t k = serve_loans::cache_slots_for(*p.cache, vis_enc.arena_bytes(tokens));
    // the room: the cache's tail down to the first slot whose expert has no RAM copy to refill it from (never less than
    // the prompt path's loan region, which always has one)
    std::vector<uint8_t> in_ram;
    if (srcp == &src && src.complement_ready()) {
        in_ram.resize(host_res.size());
        for (size_t i = 0; i < host_res.size(); ++i)
            in_ram[i] = src.resident_blob((int64_t) i / g.n_expert, (int64_t) i % g.n_expert) != nullptr;
    }
    const int64_t floor = basalt::program::image_lend_floor(host_res, in_ram, p.cache->slots());
    const int64_t room = p.cache->slots() - std::min<int64_t>(floor, p.first);
    if (k <= 0 || k > room) {
        e = "the image needs " + std::to_string((long long) k) + " expert-cache slots and " + std::to_string((long long) room) +
            " can be lent";
        return false;
    }
    const int32_t first = (int32_t) (p.cache->slots() - k);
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

// the lent slots get their experts back from RAM, in the same slots, then the table goes up again
void QfnEngine::vis_detach() {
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
    PfPart& p = pf_parts[0];
    if (vis_attached_tokens > 0) vis_enc.detach();
    vis_attached_tokens = 0;
    std::string e;
    for (const auto& [i, slot] : p.lent) {
        const uint8_t* b = srcp->blob(i / g.n_expert, i % g.n_expert);
        const int64_t nb = (int64_t) basalt::kernels::cpu::expert_layout().blob_bytes(i / g.n_expert);
        if (b == nullptr || !p.cache->fill_slot_queued(slot, b, e, nb)) {
            basalt::log::error("basalt serve", "image encoder: refilling the expert cache failed: %s", e.c_str());
            return;
        }
        host_res[(size_t) i] = slot;
    }
    if (!p.lent.empty() && !p.cache->sync_queued(e)) {
        basalt::log::error("basalt serve", "image encoder: refilling the expert cache failed: %s", e.c_str());
        return;
    }
    p.lent.clear();
    p.lent_chunk = 0;
    p.first_now = -1;   // the prompt path lays its buffers out again at its next loan
    res_upload();
}

bool QfnEngine::vis_encode(const std::vector<float>& patches, basalt::vision::Size sz, std::vector<float>& rows, std::string& e) {
    if (!vis_attach(std::max<int64_t>((int64_t) (sz.w / 16) * (sz.h / 16) / 4, 1), e)) return false;
    const basalt::core::OnDevice on_vis(tp.active ? tp.dev : 0);
    if (!vis_enc.encode(patches, sz, rows)) {
        e = "the vision encoder failed: " + vis_enc.last_error();
        return false;
    }
    return true;
}

// ---- the session's side

bool QfnSession::reads_patches() const { return e_.o.vision_in_engine; }

Result QfnSession::encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, basalt::model::ImageGrid& grid) {
    if (!e_.o.vision_in_engine) return {Status::NotImplemented, "qwen4exp: started without --vision"};
    basalt::vision::Image img;
    std::string err;
    if (!basalt::vision::decode_image(data, bytes, img, err)) return {Status::Error, err};
    const basalt::vision::Geometry geo = vision_geometry();
    const basalt::vision::Size sz = basalt::vision::fit_size(img.w, img.h, geo);
    std::vector<float> planar, patches;
    basalt::vision::normalize_planar(basalt::vision::to_canvas(img, sz), planar);
    basalt::vision::patchify(planar, sz, geo, patches);
    if (Result r = encode_patches(patches, sz.w, sz.h, rows); !r.ok()) return r;
    n_rows = (int) (rows.size() / (size_t) e_.g.n_embd);
    grid = {sz.w / (geo.patch * geo.merge), sz.h / (geo.patch * geo.merge)};
    return {};
}

Result QfnSession::encode_patches(const std::vector<float>& patches, int w, int h, std::vector<float>& rows) {
    std::string err;
    if (!e_.vis_encode(patches, basalt::vision::Size{w, h}, rows, err)) return {Status::Error, err};
    return {};
}

void QfnSession::images_done() { e_.vis_detach(); }

Result QfnSession::prefill_embeddings(const float* rows, int n_rows, int64_t pos, basalt::model::ImageGrid grid) {
    reading_ = true;
    return e_.slot_embeddings(b_, rows, n_rows, pos, grid);
}

}  // namespace basalt::models::qwen4exp::serve
