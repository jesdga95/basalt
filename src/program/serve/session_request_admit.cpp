// src/program/serve/session_request_admit.cpp - SessionRequest admission room, held tokens, and image preparation.
#include "err_line.hpp"
#include "session_runtime.hpp"

#include <array>
#include <exception>
#include <limits>
#include <optional>
#include <utility>

namespace basalt::program::serve {

// A request's prompt and first window backed from the KV pool before anything moves for it. A batch admission the pool
// cannot back (pool_admit) answers BWAIT while a slot runs: the server keeps the request queued until one ends.
Flow SessionRequest::admit_room() {
    const int b = runtime_.solo_slot >= 0 ? runtime_.solo_slot : runtime_.admit_slot >= 0 ? runtime_.admit_slot : 0;
    const int cap = ppl != nullptr ? max_verify_window() : max_window();
    const int64_t want = std::min<int64_t>(n + cap, runtime_.o.max_context);
    const bool batch = runtime_.admit_slot >= 0;
    int64_t prompt_tokens = 0;
    if (!rt_.pool_idle(b, b != 0).empty()) {
        int64_t reused = admit_reused_;
        if (reused < 0) {
            if (ids32.size() != ids.size()) ids32.assign(ids.begin(), ids.end());
            const int active = rt_.active_slot();
            rt_.set_active(b);
            reused = held_tokens(&runtime_.park_keep);
            rt_.set_active(active);
        }
        prompt_tokens = std::max<int64_t>(0, n - reused);
    }
    mark_first_phase(FirstTokenTiming::Other);
    const basalt::model::Result r =
        batch ? rt_.pool_admit(b, want, prompt_tokens) : rt_.pool_back(b, want, b != 0, false, prompt_tokens);
    mark_first_phase(FirstTokenTiming::Kv);
    if (r.ok()) {
        runtime_.admit_backed = want;
        return Flow::proceed;
    }
    if (r.status != basalt::model::Status::Refused) {
        emit_engine_exit(r.message);
        return Flow::error;
    }
    // nothing runs that could give room back, the idle conversations and the reads that gave way are out: the pool can
    // never hold this prompt
    if (batch && rt_.batch_running()) {
        basalt::log::info("basalt serve", "KV pool: a request of %lld tokens waits for slot %d (%s)", (long long) n, b, r.message.c_str());
        std::printf("BWAIT %d\n", b);
        runtime_.admit_slot = -1;
    } else {
        // the request's own size against this start's memory: a coded ERR, which the server answers as a prompt over
        // the context (a 400), with the pool's reason
        basalt::protocol::emit_text(basalt::protocol::context_kv_room_line((long long) n, r.message));
    }
    return Flow::next;
}

// The most of this prompt that a conversation held here covers, as restore() will look for it: the session's own (or its
// slot's) and its checkpoints, the other slots' where they can be copied, the parked ones and the stored ones. `source`
// gets the slot it would be copied from (-1: none).
int64_t SessionRequest::held_tokens(int* source) {
    if (source != nullptr) *source = -1;
    if (runtime_.o.prompt_cache <= 0 || req_mk.active()) return 0;
    const uint64_t adapter = adapter_wanted();
    const std::string& salt = req_cache_salt;
    const int own = runtime_.solo_slot >= 0 ? runtime_.solo_slot : runtime_.admit_slot;
    const bool in_own = runtime_.slot0_solo() && own > 0;
    const bool copies = runtime_.slots_copy_checkpoints();
    int64_t most = 0;
    int from = -1;
    HeldMeet spelled;   // the one respell_prompt() will take: the longest held, the first of equals in its order
    int spelled_from = -1;
    // `respells`: respell_prompt() looks at it, so it may also spell the prompt's start in other pieces
    const auto offer = [&](std::span<const int32_t> held, const std::vector<ImgKey>& imgs, int copied_from, bool respells) {
        const int64_t len = (int64_t) held.size();
        if (len <= (respells ? spelled.held : most) || (copied_from >= 0 && !runtime_.slot_copy_possible(copied_from, len))) return;
        if (!respells) {
            if (starts_with(held, imgs)) {
                most = len;
                from = copied_from;
            }
            return;
        }
        int64_t shared;
        const HeldMeet m = meets(held, imgs, shared);
        if (m.held > spelled.held) {
            spelled = m;
            spelled_from = copied_from;
        }
    };
    const auto chain = [&](const std::vector<ConvCheckpoint>& checks, int copied_from) {
        for (const ConvCheckpoint& c : checks) offer(c.ids, c.imgs, copied_from, copied_from < 0);
    };
    const auto offer_parked = [&](std::span<const int32_t> held, const std::vector<ImgKey>& imgs) { offer(held, imgs, -1, true); };
    if (runtime_.adapter_cached == adapter && runtime_.cache_salt == salt && !runtime_.swa_sparse) {
        if (!in_own && runtime_.live_ok) offer(runtime_.live, runtime_.live_imgs, -1, true);
        if (!in_own || copies) chain(runtime_.checks, in_own ? 0 : -1);
    }
    for (int b = 0; b < (int) runtime_.bs.size(); ++b) {
        const BSlot& sl = runtime_.bs[(size_t) b];
        const bool mine = in_own ? b == own : runtime_.slot0_solo() && b == 0;
        if (sl.adapter != adapter || sl.cache_salt != salt || sl.swa_sparse ||
            !(mine ? sl.cached && !sl.active : copies && (sl.cached || sl.active))) continue;
        if (mine || (!in_own && !sl.active && runtime_.slots_share_cells())) offer(sl.ids, sl.imgs, mine ? -1 : b, true);
        chain(sl.checks, mine ? -1 : b);
    }
    int64_t tiers = 0;
    if (runtime_.conversations) {
        tiers = runtime_.conversations->best(ids32, runtime_.req_imgs, adapter, salt).tokens;
        runtime_.conversations->each_live(adapter, offer_parked, salt);
    }
    if (runtime_.disk.enabled() && salt.empty()) {
        tiers = std::max(tiers, runtime_.disk.best(ids32.data(), ids32.size(), runtime_.req_imgs, adapter).tokens);
        runtime_.disk.each_live(adapter, offer_parked);
    }
    if (runtime_.conversations) runtime_.conversations->each_checkpoint(adapter, offer_parked, salt);
    if (runtime_.disk.enabled() && salt.empty()) runtime_.disk.each_checkpoint(adapter, offer_parked);
    // The held ids replace the prompt's: what matched it by ids past them no longer does.
    if (spelled.respelled()) {
        if (source != nullptr) *source = spelled_from;
        return spelled.resume;
    }
    int64_t live_best = most;
    int live_from = from;
    if (spelled.resume > live_best) {
        live_best = spelled.resume;
        live_from = spelled_from;
    }
    if (source != nullptr && tiers <= live_best) *source = live_from;   // restore() takes a slot's start before an equal parked one
    return std::max(live_best, tiers);
}

// The refusal of a request that names pictures a read from `from` on needs the rows of: their places, for the server to
// send them with their rows ("": it has them all). A read can start inside a picture.
std::string SessionRequest::rows_needed(int64_t from) const {
    std::string items;
    int last = -1;
    for (const Block& b : blocks_)
        if (b.at + b.n_rows > from && !b.rows && b.item != last) {
            items += (items.empty() ? "" : ",") + std::to_string(b.item);
            last = b.item;
        }
    return items.empty() ? items : "media rows needed " + items;
}

// Each picture's (or video group's) rows from the request's embeddings file take `hdr[1]` pad tokens in the prompt;
// models without an image-start marker may place adjacent pictures in one contiguous pad run.
Flow SessionRequest::prepare_image() {
    if (const Flow flow = begin_quality_gate(runtime_.o.ppl_base, runtime_.o.ppl_out, max_verify_window()); flow != Flow::proceed) return flow;
    if (!geni) return Flow::proceed;
    std::string bad;
    if (n <= 0) bad = "empty prompt";
    std::FILE* ef = bad.empty() ? basalt::platform::open_file_utf8(emb_path, "rb") : nullptr;
    if (bad.empty() && ef == nullptr) bad = "cannot open " + emb_path;
    bool manifest = false;
    if (ef != nullptr) {
        char magic[5] = {};
        manifest = std::fread(magic, 1, 5, ef) == 5 && std::memcmp(magic, "SVM1\n", 5) == 0;
        if (!manifest) std::rewind(ef);
    }
    const int64_t vpad = runtime_.o.video_pad_id;
    const int64_t expected_embd = rt_.desc().n_embd;
    const auto is_pad = [&](int64_t id) { return id == runtime_.o.image_pad_id || (vpad >= 0 && id == vpad); };
    MediaHead head;   // of the picture or video the next record belongs to; a bare record has none
    int part = 0, item = -1;
    for (int64_t i = 0; bad.empty() && i < n;) {
        if (!is_pad(ids[(size_t) i])) { ++i; continue; }
        Block b;
        bool retained = false;
        int32_t hdr[5] = {};
        if (manifest) {
            std::string handle;
            int c = EOF;
            while ((c = std::fgetc(ef)) != EOF && c != '\n') {
                if (handle.size() >= 256) { bad = "bad media manifest"; break; }
                handle.push_back((char) c);
            }
            if (!bad.empty()) break;
            if (c == EOF && handle.empty()) { bad = "the prompt and its images do not match"; break; }
            if (!rt_.media_cache.get(handle, b)) { bad = "media cache miss"; break; }
            if (b.n_rows < 1) { bad = "bad media manifest"; break; }
            hdr[1] = b.n_rows;
        } else {
            if (part == head.parts) {
                const size_t got = std::fread(hdr, sizeof(int32_t), 1, ef);
                if (got == 0 && std::feof(ef)) { bad = "the prompt and its images do not match"; break; }
                head = {};
                part = 0;
                ++item;
                if (got == 1 && hdr[0] == kMediaHandle) {
                    uint32_t length = 0;
                    if (std::fread(&length, sizeof length, 1, ef) != 1 || length == 0 || length > 256) {
                        bad = "bad media handle"; break;
                    }
                    std::string handle(length, '\0');
                    if (std::fread(handle.data(), 1, length, ef) != length) { bad = "short media handle"; break; }
                    if (!rt_.media_cache.get(handle, b)) { bad = "media rows needed " + std::to_string(item); break; }
                    if (b.n_rows < 1) { bad = "bad media handle"; break; }
                    retained = true;
                    hdr[1] = b.n_rows;
                } else if (got == 1 && hdr[0] == kMediaMagic) {
                    if (std::fread((char*) &head + sizeof head.magic, sizeof head - sizeof head.magic, 1, ef) != 1 ||
                        head.parts < 1 || head.rows < 0) {
                        bad = "bad embeddings file"; break;
                    }
                    hdr[0] = 0;
                }
            }
            b.item = item;
            if (!retained && head.rows > 0) {
                hdr[1] = head.rows;
            } else if (!retained) {
                const int had = hdr[0] != 0 ? 1 : 0;   // a bare record's magic is read already
                if (std::fread(hdr + had, sizeof(int32_t), (size_t) (5 - had), ef) != (size_t) (5 - had) ||
                    hdr[0] != kEmbeddingsMagic || hdr[1] < 1 || hdr[4] < 1 ||
                    (expected_embd > 0 && (int64_t) hdr[4] != expected_embd)) { bad = "bad embeddings file"; break; }
            }
        }
        int64_t run = 0;
        while (i + run < n && run < hdr[1] && ids[(size_t) (i + run)] == ids[(size_t) i]) ++run;
        if (hdr[1] != run) { bad = "the prompt and its images do not match"; break; }
        b.at = i;
        if (head.parts > 0) b.hash = fnv1a(&part, sizeof part, head.id);
        if (!manifest) b.n_rows = hdr[1];
        if (!manifest && !retained && head.rows == 0) {
            if ((uint64_t) hdr[1] > (std::numeric_limits<size_t>::max)() / sizeof(float) / (uint64_t) hdr[4]) {
                bad = "bad embeddings file"; break;
            }
            if (hdr[2] > 0 && hdr[3] > 0 && (int64_t) hdr[2] * hdr[3] == hdr[1]) b.grid = {hdr[2], hdr[3]};
            auto rows = std::make_shared<std::vector<float>>((size_t) hdr[1] * (size_t) hdr[4]);
            if (std::fread(rows->data(), sizeof(float), rows->size(), ef) != rows->size()) { bad = "short embeddings file"; break; }
            if (head.parts == 0) {
                const int64_t grid[3] = {hdr[1], hdr[2], hdr[3]};
                b.hash = fnv1a(grid, sizeof grid);
                b.hash = fnv1a(rows->data(), rows->size() * sizeof(float), b.hash);
            }
            b.rows = std::move(rows);
        }
        if (head.parts > 0) ++part;
        runtime_.req_imgs.push_back({i, b.hash});
        blocks_.push_back(std::move(b));
        i += run;
    }
    if (bad.empty() && (part != head.parts || std::fgetc(ef) != EOF))
        bad = manifest ? "extra media manifest records" : "the prompt and its images do not match";
    if (ef != nullptr) std::fclose(ef);
    if (bad.empty() && is_pad(ids[(size_t) (n - 1)])) bad = "the prompt must end with text";
    if (bad.empty() && std::any_of(blocks_.begin(), blocks_.end(), [](const Block& b) { return !b.rows; })) {
        ids32.assign(ids.begin(), ids.end());
        bad = rows_needed(held_tokens());   // asked for now: a refusal after the restore would cost the conversation
    }
    if (!bad.empty()) {
        std::printf("ERR %s\n", bad.c_str());
        std::fflush(stdout);
        return Flow::next;
    }
    return Flow::proceed;
}

}  // namespace basalt::program::serve
