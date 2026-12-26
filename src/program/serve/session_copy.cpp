// A slot's immutable checkpoint shared directly or through the budgeted RAM tier.
#include "session_runtime.hpp"

namespace basalt::program::serve {

bool SessionRuntime::slot_copy_possible(int b, int64_t positions) {
    if (b < 0 || (size_t) b >= sessions_.size() || b == active_slot() ||
        (size_t) b >= bs.size() || bs[(size_t) b].swapped || positions <= 0) return false;
    const auto& source = *sessions_[(size_t) b];
    return session().can_copy_cells_from(source, positions) ||
           (conversations && conversations->enabled() && source.cells_bytes(positions) > 0);
}

bool SessionRuntime::copy_from_slot(int b, const ConvCheckpoint* at, std::string& e) {
    using basalt::model::Result;
    using basalt::model::Status;
    if (at == nullptr) {
        if (b < 0 || (size_t) b >= bs.size() || (size_t) b >= sessions_.size() || b == active_slot()) {
            e = "the idle prefix is no longer available";
            return false;
        }
        const BSlot& src = bs[(size_t) b];
        const int64_t pos = (int64_t) src.ids.size();
        if (!src.cached || src.active || src.partial || src.swapped || !src.imgs.empty() || pos == 0 ||
            !session().can_copy_cells_from(*sessions_[(size_t) b], pos)) {
            e = "the idle prefix is no longer available";
            return false;
        }
        ckd_finish();
        const Result r = session().copy_idle_end(*sessions_[(size_t) b], pos);
        if (!r.ok()) { e = r.message; return false; }
        return true;
    }
    if (!slot_copy_possible(b, (int64_t) at->ids.size())) {
        e = "the slot has no transferable checkpoint";
        return false;
    }
    // Selection follows the checkpoint drain; finishing a save here could erase its source pointer.
    if (ckd_inflight(at->state_a.data())) {
        e = "the slot checkpoint is still being saved";
        return false;
    }
    const int64_t pos = (int64_t) at->ids.size();
    auto& source = *sessions_[(size_t) b];
    Result result{Status::NotImplemented, "the sessions cannot copy these cells directly"};
    if (session().can_copy_cells_from(source, pos)) result = session().copy_cells_from(source, pos);
    if (result.ok()) {
        result = restore_running_from(at->state_a, pos);
        if (result.ok()) result = session().set_history(at->ids.data(), pos);
        if (result.ok()) return true;
    }
    if (!conversations || !conversations->enabled()) { e = result.message; return false; }

    // Reuse an existing host image before capturing the same source again.
    const uint64_t adapter = b == 0 && solo_out != nullptr ? solo_out->adapter : bs[(size_t) b].adapter;
    std::vector<int32_t> prompt = at->ids;
    prompt.push_back(0);   // matching leaves one token for the continuation
    const auto match = conversations->best(prompt, at->imgs, adapter);
    std::optional<basalt::core::SavedConversation> image;
    if (match.tokens == pos) {
        conversations->note_hit(match.index);
        image.emplace(conversations->take(match.index));
        // Restoring a longer tail can require pages this shorter request was never admitted to use.
        if ((int64_t) image->live.ids.size() != pos) {
            (void) conversations->put_back(std::move(*image), park_slots());
            image.reset();
        }
    }
    if (!image) {
        const size_t cells = source.cells_capture_bytes(pos, nullptr);
        const size_t state = at->bytes();
        if (state > (SIZE_MAX - sizeof(ConvCheckpoint)) / 2 ||
            cells > SIZE_MAX - 2 * state - sizeof(ConvCheckpoint)) {
            e = "the shared checkpoint image is too large";
            return false;
        }
        const size_t estimate = cells + 2 * state + sizeof(ConvCheckpoint);
        if (!capture_admit(estimate, untiered_park_floor()) || !conversations->make_room(estimate)) {
            e = "the RAM tier has no room for a shared checkpoint";
            return false;
        }
        image.emplace();
        image->live = *at;
        image->checkpoints.push_back(*at);
        image->adapter = adapter;
        result = source.save_cells(image->kv, pos);
        if (!result.ok()) { e = result.message; return false; }
    }

    const int64_t captured = (int64_t) image->live.ids.size();
    result = session().restore_cells(image->kv, captured);
    if (result.ok()) result = restore_running_from(at->state_a, pos);
    if (result.ok()) result = session().set_history(at->ids.data(), pos);
    // The source image stays immutable, including when the destination refuses it.
    (void) conversations->put_back(std::move(*image), park_slots());
    conversations->limit_reuse(0);
    if (!result.ok()) { e = result.message; return false; }
    return true;
}

/// The cells of slot `b` up to `pos`, with NO running state: the caller mounts one of its own afterwards - the block
/// index's, which is not a chain checkpoint (--kv-block-index-mib).
bool SessionRuntime::copy_cells_to(int b, int64_t pos, std::string& e) {
    ckd_finish();
    if (b < 0 || b >= (int) bs.size()) { e = "no slot holds those cells"; return false; }
    const BSlot& src = bs[(size_t) b];
    // The slot this request is already running in holds its cells in session() itself, and a slot copies no cells into
    // itself (can_copy_cells_from), so slot_copy_possible is false for it. Nothing to copy: the caller proved the prefix
    // (request_restore.cpp's indexed_ok, which accepts this slot on that proof alone) and the index's state mounts over
    // what is already in place. `ids` is not a bound here either - while a read fills the slot it is still the
    // conversation this slot served before, which is the case this branch exists for.
    if (b == active_) {
        if (pos < 1) { e = "the indexed prefix is empty"; return false; }
        return true;
    }
    // `ids` bounds the copy only where nothing proved the cells. request_restore.cpp's indexed_ok accepts a source on
    // the cells' proof alone - a read still filling this slot leaves `ids` the conversation it served before - so a
    // source whose cells are proved to this extent but whose `ids` are shorter must copy here too, or indexed_ok says
    // yes and this says no and the request falls back to reading its prompt from the start.
    const bool proved = src.cells_verified >= pos;
    if (pos == 0 || (!proved && pos > (int64_t) src.ids.size()) || !slot_copy_possible(b, pos)) {
        e = "the indexed prefix is no longer available";
        return false;
    }
    if (const basalt::model::Result r = session().copy_cells_from(*sessions_[(size_t) b], pos); !r.ok()) {
        e = r.message;
        return false;
    }
    return true;
}

}  // namespace basalt::program::serve
