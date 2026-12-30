// src/program/serve/session_request_read.cpp - a session server request's prompt: its room at admission, its images, and
// the read of its windows.
#include "err_line.hpp"
#include "session_runtime.hpp"
#include "prompt_window.hpp"

#include <array>
#include <exception>
#include <iterator>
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
    if (runtime_.o.prompt_cache <= 0) return 0;
    const uint64_t adapter = adapter_wanted();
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
    if (runtime_.adapter_cached == adapter) {
        if (!in_own && runtime_.live_ok) offer(runtime_.live, runtime_.live_imgs, -1, true);
        if (!in_own || copies) chain(runtime_.checks, in_own ? 0 : -1);
    }
    for (int b = 0; b < (int) runtime_.bs.size(); ++b) {
        const BSlot& sl = runtime_.bs[(size_t) b];
        const bool mine = in_own ? b == own : runtime_.slot0_solo() && b == 0;
        if (sl.adapter != adapter || !(mine ? sl.cached && !sl.active : copies && (sl.cached || sl.active))) continue;
        if (mine || (!in_own && !sl.active && runtime_.slots_share_cells())) offer(sl.ids, sl.imgs, mine ? -1 : b, true);
        chain(sl.checks, mine ? -1 : b);
    }
    int64_t tiers = 0;
    if (runtime_.conversations) {
        tiers = runtime_.conversations->best(ids32, runtime_.req_imgs, adapter).tokens;
        runtime_.conversations->each_live(adapter, offer_parked);
    }
    if (runtime_.disk.enabled()) {
        tiers = std::max(tiers, runtime_.disk.best(ids32.data(), ids32.size(), runtime_.req_imgs, adapter).tokens);
        runtime_.disk.each_live(adapter, offer_parked);
    }
    if (runtime_.conversations) runtime_.conversations->each_checkpoint(adapter, offer_parked);
    if (runtime_.disk.enabled()) runtime_.disk.each_checkpoint(adapter, offer_parked);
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
        emit_err("%s", bad.c_str());
        std::fflush(stdout);
        return Flow::next;
    }
    return Flow::proceed;
}

// next_block_ past the pictures read before `at`: with `rows`, those whose last row is; else those that start before it.
void SessionRequest::pass_blocks(bool rows) {
    while (next_block_ < blocks_.size() && blocks_[next_block_].at + (rows ? blocks_[next_block_].n_rows : 1) <= at) ++next_block_;
}

// Positions at..to: text through the model's prompt path, or a short part before the last token as decode windows,
// pictures as rows, then the checkpoint of a turn or root part.
Flow SessionRequest::read_to(int64_t to) {
    const bool as_text = rt_.session().prefill_pictures_as_text();
    if (at == read_from) rt_.prefault_during_prefill(n, rt_.active_slot());
    // The checkpoint this part ends with. A turn checkpoint the model may save behind its read end is read past to the
    // last prompt token: the cut would leave a short part of its own (with the model's own chunking, same rows, same bits).
    int64_t ck_to = part_checkpoint(to) ? to : -1;
    if (rt_.session().prompt_fold_window() <= 1 && !rt_.session().prefill_yieldable() &&
        lag_turn_checkpoint(to, turn_at, n - 1, rt_.session().checkpoint_lag_rows())) {
        ck_to = turn_at;
        to = n - 1;
    }
    rt_.session().prefill_from(at, !blocks_.empty());
    // A shorter admitted request can still owe its first windows. Give it a bounded turn before a parked read resumes,
    // or before a fresh multi-chunk between-rounds read would hold newly admitted slots behind chunk 1. A read also parks
    // at a chunk's end on a model that cannot yield inside one (yield_admission); it resumes on the terms of a fresh read.
    const bool yieldable = rt_.session().prefill_yieldable();
    const bool first_turn_resumed = prompt_first_windows_before_resume(
        at == read_from, resumed_partial, yieldable, rt_.batch_running(), n - 1 - at, rt_.session().prefill_window_rows(),
        rt_.session().prefill_between_min_rows(), rt_.session().prefill_beside_rows());
    const bool first_turn_fresh =
        at == read_from && !resumed_partial &&
        prompt_first_windows_before_read(rt_.batch_running(), n - 1 - at, rt_.session().prefill_window_rows(),
                                         rt_.session().prefill_between_min_rows(), rt_.session().prefill_beside_rows());
    if (first_turn_resumed || first_turn_fresh) {
        mark_first_phase(FirstTokenTiming::Other);
        if (!prompt_first_windows(rt_.bs, [&] { return runtime_.halted(); },
                                  [&] { return prompt_first_turn_takes_lines(first_turn_resumed, yieldable) ? rt_.prompt_window_ready()
                                                                                                   : rt_.read_window_ready(); },
                                  [&] { return rt_.next_batch_window(); })) return Flow::error;
        if (!rt_.drain_split_pipeline()) return Flow::error;
        mark_first_phase(FirstTokenTiming::Slots);
        if (runtime_.halted()) { cancelled = true; return Flow::quit; }
    }
    if (at == read_from) {
        next_block_ = 0;
        pass_blocks(as_text);
        if (const std::string need = rows_needed(at); !need.empty()) {   // what held those pictures could not be taken
            rt_.session().end_prompt();
            emit_err("%s", need.c_str());
            return Flow::next;
        }
    }
    int fw = rt_.session().prompt_fold_window();
    const bool batch = batch_first || (runtime_.slot0_solo() && runtime_.admit_slot == 0);
    if (fw > 1 && rt_.session().prompt_fold_with_company()) {   // alone, the prompt reads in one go: sharing windows pays beside other requests
        bool company = runtime_.admit_hold;   // BGEN more=1: the server has another request waiting for admission
        for (const BSlot& sl : rt_.bs) company = company || (sl.active && !sl.pend.empty());
        if (!company || !batch) fw = 1;   // only a request that reads in a batch slot folds
    }
    // the short tail after a turn checkpoint is read by the first decode window itself, not as a part of its own:
    // positions at..n-1 as one window with the rows before the last forced (decode_loop.hpp)
    if (fw <= 1 && !req_decode_only && tail_in_first_window(at, turn_at, to, n, rt_.session().first_window_rows()) &&
        next_block_ >= blocks_.size() && ppl == nullptr && !batch_first) {
        fold_p0 = at;
        at = to;
        return Flow::proceed;
    }
    const int64_t fold_max = std::min<int64_t>(kWindowReadMax, rt_.session().prompt_fold_read_limit());
    if (fw > 1 && to > at && n - 1 - at <= fold_max && next_block_ >= blocks_.size() && ppl == nullptr) {
        // The slot reads the remaining text in batch windows, stopping at its turn checkpoint before the reply header.
        if (batch && !req_decode_only &&
            (to == n - 1 || fold_turn_prefix(at, to, turn_at, rt_.session().prompt_fold_turn_limit(),
                                             runtime_.bs.size(), runtime_.admit_hold || rt_.batch_running()))) {
            batch_first = true;
            defer_read = at;
            fold_p0 = at;
            at = n - 1;
            return Flow::proceed;
        }
        if (to == n - 1)
            if (const Flow flow = read_windows(to, fw); flow != Flow::proceed) return flow;
    }
    // A fresh picture may have used the first turn to encode. Its short prompt can ask again after that.
    int yield_slot = runtime_.solo_slot;
    if (yield_slot < 0 && geni && resumed_partial) yield_slot = runtime_.admit_slot;
    const bool can_yield = yield_slot >= 0 && runtime_.o.prompt_cache > 0 && ppl == nullptr &&
                           !rt_.bs[(size_t) yield_slot].active && rt_.session().prefill_yieldable();
    const auto yield_requested = [&] {
        std::lock_guard<std::mutex> lock(runtime_.in_mu);
        return prompt_yield_queue(runtime_.in_lines, yield_slot);
    };
    const auto park_prompt = [&](int64_t chunk_rows) {
        rt_.ckd_finish();   // a turn checkpoint's state may still be on its way to the host; the copy below reads it
        BSlot& sl = rt_.bs[(size_t) yield_slot];
        sl.ids.assign(ids32.begin(), ids32.begin() + at);
        sl.cached = true;
        sl.partial = true;
        sl.partial_from0 = read_from == 0 || resumed_from0;
        sl.partial_chunk = chunk_rows;
        sl.partial_prompt = ids32;
        sl.partial_imgs = runtime_.req_imgs;
        sl.partial_owner = held_handle;
        sl.idle_busy = runtime_.busy_now();
        sl.idle_wall = Clock::now();
        sl.adapter = runtime_.adapter_cached;
        sl.imgs = runtime_.imgs_below(runtime_.req_imgs, at);
        sl.checks = share_chain(runtime_.checks);
        runtime_.live = sl.ids;
        runtime_.live_imgs = sl.imgs;
        runtime_.live_ok = true;
        runtime_.pp_reached = at;
        yielded_at = at;
        yielded_slot = yield_slot;
        cancelled = true;
        basalt::log::info("basalt batch", "the prompt read gives way at %lld of %lld tokens; slot %d holds it",
                          (long long) at, (long long) n, yielded_slot);
        return Flow::quit;
    };
    // the read's buffers in memory of its own: idle conversations leave VRAM for them first
    mark_first_phase(FirstTokenTiming::Other);
    if (at < to && !rt_.pool_yield_read(rt_.active_slot(), n - at)) return Flow::error;
    mark_first_phase(FirstTokenTiming::Park);
    bool after_image = false;
    const bool mixed_capable = !as_text && rt_.session().prefill_mixed_images();
    const int64_t mixed_target = rt_.session().prefill_mixed_chunk_rows() > 0
                                     ? (int64_t) rt_.session().prefill_mixed_chunk_rows()
                                     : 16384;
    const auto admission_yieldable = [&] {
        return admission_can_yield(runtime_.admit_slot, rt_.bs.size(), ppl != nullptr, runtime_.o.prompt_cache) &&
               (rt_.batch_running() ? rt_.session().prefill_window_rows() > 0 : rt_.session().prefill_alone_rows() > 0);
    };
    const bool cap_span = can_yield || admission_yieldable() || blocks_.size() > 64;
    if (!rt_.batch_running()) runtime_.burst_held = 0;
    const bool one_part = part_end - part_from < rt_.session().prefill_between_min_rows() ||
                          prompt_burst_whole(rt_.bs, n - 1 - at, runtime_.burst_held, rt_.session().prefill_burst_rows());
    bool on_grid = false, between = false, ran = false;   // the last text chunk's
    Clock::time_point chunk_start{};
    while (at < to) {
        const bool has_block_in_span = next_block_ < blocks_.size() && blocks_[next_block_].at < to &&
                                       blocks_[next_block_].at + blocks_[next_block_].n_rows <= to;
        const bool coalesce_mixed = mixed_capable && has_block_in_span &&
                                    (!cap_span || blocks_[next_block_].at - at < mixed_target);
        bool image = !as_text && !coalesce_mixed && next_block_ < blocks_.size() && blocks_[next_block_].at == at;
        after_image = image;
        basalt::model::Result r;
        // Every span reports from its own start, even when the model reuses a prompt workspace.
        basalt::model::PrefillRequest pr;
        const int64_t base = at;
        pr.progress = [this, base](int k) {
            runtime_.pp_reached = std::max(runtime_.pp_reached, base + k);
            progress_line("PP", base + k);
            basalt::core::progress_beat();
        };
        pr.live = [this, base](int k) {
            basalt::core::progress_beat();
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - r0).count();
            if (ms - live_ms_ < 500.0 && ms >= live_ms_) return;
            live_ms_ = ms;
            progress_line("PL", base + k);
        };
        pr.stop = [this] { return runtime_.halted(); };
        if (coalesce_mixed) {
            std::vector<basalt::model::PrefillImageSpan> spans;
            int64_t last_img_end = at;
            while (next_block_ < blocks_.size()) {
                const Block& b = blocks_[next_block_];
                if (b.at >= to || b.at + b.n_rows > to) break;
                const int64_t b_end = b.at + b.n_rows;
                if (cap_span && !spans.empty() && b_end - at > mixed_target) break;
                spans.push_back({b.at, b.rows ? b.rows->data() : nullptr, b.n_rows, b.grid});
                last_img_end = b_end;
                ++next_block_;
            }
            int64_t end = to;
            if (cap_span) {
                if (next_block_ < blocks_.size() && blocks_[next_block_].at < to) {
                    const int64_t next_at = blocks_[next_block_].at;
                    end = next_at - at <= mixed_target + 256
                              ? next_at
                              : std::min(next_at, std::max(last_img_end, at + mixed_target));
                } else {
                    end = std::min(to, std::max(last_img_end, at + mixed_target));
                }
            }
            image = true;
            after_image = true;
            pr.tokens = ids32.data() + at;
            pr.n_tokens = (int) (end - at);
            pr.pos = at;
            pr.total_tokens = (int) (n - 1 - at);
            pr.rows_after = to - end;
            pr.more = end < n - 1;
            pr.images = spans.data();
            pr.n_images = (int) spans.size();
            pr.others = rt_.batch_running();
            {
                const basalt::core::trace::Scope cs(basalt::core::trace::Site::prefill_chunk);
                mark_first_phase(FirstTokenTiming::Other);
                r = rt_.session().prefill_chunk(pr);
                mark_first_phase(FirstTokenTiming::Read);
            }
            if (!runtime_.halted()) at = end;
        } else if (image) {
            bool consumed = false;
            if (rt_.session().prefill_image_groups()) {
                std::array<basalt::model::PrefillImageSpan, 3> group;
                std::optional<basalt::model::PrefillTextSpan> text;
                int grouped = 0;
                size_t after = next_block_;
                int64_t group_end = at;
                while (after < blocks_.size() && grouped < (int) group.size()) {
                    const Block& b = blocks_[after];
                    if (b.at != group_end || b.n_rows < 1 || b.n_rows > to - group_end || !b.rows) break;
                    const basalt::model::PrefillImageSpan span{b.at, b.rows->data(), b.n_rows, b.grid};
                    if (grouped && !group[0].same_shape(span)) break;
                    group[(size_t) grouped++] = span;
                    group_end += b.n_rows;
                    ++after;
                }
                // A single complete text span may ride between two complete pictures, but never across this read's
                // checkpoint interval. The model performs the width/resource admission and otherwise leaves these as
                // the original image, text, image calls.
                if (grouped == 1 && after < blocks_.size()) {
                    const Block& b = blocks_[after];
                    const int gap = image_gap_tokens(group_end, b.at, b.n_rows, to);
                    const basalt::model::PrefillImageSpan following{b.at, b.rows ? b.rows->data() : nullptr, b.n_rows, b.grid};
                    const bool stop_before_next = b.at == to;
                    if (gap && b.rows && group[0].same_shape(following)) {
                        text = basalt::model::PrefillTextSpan{group_end, ids32.data() + group_end, gap, stop_before_next};
                        group[1] = following;
                        group_end = stop_before_next ? b.at : b.at + b.n_rows;
                        grouped = 2;
                        if (!stop_before_next) ++after;
                    }
                }
                if (grouped >= 2) {
                    mark_first_phase(FirstTokenTiming::Other);
                    r = text ? rt_.session().prefill_image_text_pair(group.data(), *text, pr)
                             : rt_.session().prefill_image_group(group.data(), grouped, pr);
                    mark_first_phase(FirstTokenTiming::Read);
                    consumed = r.status != basalt::model::Status::NotImplemented;
                    if (consumed && r.ok() && !runtime_.halted()) {
                        next_block_ = after;
                        at = group_end;
                    }
                }
            }
            if (!consumed) {
                const Block& b = blocks_[next_block_++];
                mark_first_phase(FirstTokenTiming::Other);
                r = rt_.session().prefill_embeddings(b.rows->data(), b.n_rows, at, b.grid, pr);
                mark_first_phase(FirstTokenTiming::Read);
                at += b.n_rows;
            }
        } else {
            const int64_t text_end = !as_text && next_block_ < blocks_.size() ? std::min(to, blocks_[next_block_].at) : to;
            // a batch admission of a model that reads beside the windows reads one chunk of the canonical grid at a time (it
            // ends at the next multiple of the chunk), also with no slot decoding: a shorter request that arrives meanwhile
            // may still have it give way (BYIELD)
            const int cur = rt_.active_slot();
            const bool slot_idle = cur >= 0 && (size_t) cur < rt_.bs.size() && !rt_.bs[(size_t) cur].active;
            const bool gridded = admission_gridded(rt_.batch_on(), runtime_.admit_slot, rt_.bs.size(), slot_idle,
                                                    runtime_.o.prompt_cache);
            const bool batch_running = rt_.batch_running();
            const int alone_rows = gridded && !batch_running ? rt_.session().prefill_alone_rows() : 0;
            const PromptGridSlice gs = plan_prompt_grid(
                at, text_end, gridded, batch_running, rt_.session().prefill_window_rows(), alone_rows,
                rt_.session().prefill_beside_rows(), one_part, rt_.session().prefill_alone_min_rows(),
                rt_.session().prefill_running_min_rows());
            const int grid = gs.grid;
            const int64_t end = gs.end;
            on_grid = grid > 0;
            between = gs.between;
            ran = batch_running;
            pr.tokens = ids32.data() + at;
            pr.n_tokens = (int) (end - at);
            pr.pos = at;
            pr.total_tokens = (int) (n - 1 - at);
            pr.rows_after = to - end;
            pr.more = end < n - 1;
            if (as_text || next_block_ >= blocks_.size()) pr.rows_after = part_end - end;   // a stride does not end the part
            std::vector<basalt::model::PrefillImageSpan> spans;   // the pictures' rows in [at, end)
            for (size_t i = next_block_; as_text && i < blocks_.size() && blocks_[i].at < end; ++i) {
                const Block& b = blocks_[i];
                const int64_t a = std::max(b.at, at), e = std::min(b.at + b.n_rows, end);
                spans.push_back({a, b.rows->data() + (size_t) (a - b.at) * (b.rows->size() / (size_t) b.n_rows), (int) (e - a), b.grid});
            }
            pr.images = spans.data();
            pr.n_images = (int) spans.size();
            const bool last_part = at == read_from && end == n - 1;
            const bool renewing = renew_root && n - 1 - read_from <= 832 &&
                                  ((at == read_from && end == root_at) || (at == root_at && end == n - 1));
            const bool resumed_tail = (last_part || renewing) && at >= 1024 &&
                                      n <= 262145 && end - at <= 832 && !resumed_partial;
            const bool solo_text = runtime_.o.batch == 1 && !runtime_.o.reproducible && !geni && !ppl &&
                                   req_score < 0 && runtime_.req_imgs.empty();
            pr.adaptive_copies = solo_text && (n <= 1025 || resumed_tail);
            pr.resumed_text = solo_text && !resumed_partial && at == read_from &&
                              runtime_.live_imgs.empty() && (last_part || renewing);
            if (gs.next_n > 0) {
                pr.next_tokens = ids32.data() + end;
                pr.next_n = gs.next_n;
            }
            basalt::model::PrefillYield give_way;
            pr.chunk_rows = (int) resumed_chunk;
            if (can_yield) {
                give_way.requested = [&](int read, int chunk_rows) {
                    return end - base - read > std::max<int64_t>(chunk_rows, kWindowReadMax) && yield_requested();
                };
                pr.yield = &give_way;
            }
            const auto start = Clock::now();
            chunk_start = start;
            // beside running slots the chunk reads while their windows go on (read_beside); alone, or a chunk shorter than
            // the model reads beside, it reads at once and the windows run after it
            const bool beside = gs.beside;
            pr.between = gs.between;
            pr.others = rt_.batch_running();
            basalt::core::RunningState prefix, earlier, nearby;
            // A final part after a long, aligned checkpoint uses absolute
            // positions throughout. Never snapshot an intermediate subread.
            const bool final_part = at >= 32768 && at % 16384 == 0 && at == std::max(read_from, root_at) &&
                                    turn_at > 49152 && turn_at <= 262144 && end - at >= 4096;
            const bool separate = (end == root_at || (final_part && end == document_at)) &&
                                  prefix_at > at && prefix_at < end;
            // Leave space for the current turn. An explicit split captures
            // the document end later and needs just two intermediate views.
            const int64_t limit = !at && turn_at > 262144 && prefix_at > 0 ? kDeepDocumentLimit : 262144;
            const bool appended = pr.resumed_text && !final_part && !separate && end == turn_at &&
                                  at == read_from && prefix_at > at &&
                                  append_checkpoint(at, end, runtime_.checks.size(), runtime_.o.prompt_cache);
            const int64_t distant = appended ? -1 : separate ? prefix_at : prior_document_point(prefix_at, end, limit);
            const bool room = runtime_.o.prompt_cache >= 6 &&
                              runtime_.checks.size() + 4 <= (size_t) runtime_.o.prompt_cache;
            const int64_t near = room && distant > at
                ? near_document_point(distant, separate ? end : prefix_at, limit) : -1;
            const int64_t last = separate && near > at ? near : prefix_at;
            // A second spare slot can cover an edit to the last few lines.
            const bool small = !at && !separate && end == turn_at && end < 4096 && prefix_at >= 1024;
            int64_t prior = separate && near <= at ? -1 : distant;
            if ((appended || small) && runtime_.checks.size() + 3 <= (size_t) runtime_.o.prompt_cache) {
                prior = appended && end - at > 4096 ? append_fallback(at, prefix_at)
                                                    : near_document_point(small ? 1024 : at, prefix_at, kDeepDocumentLimit);
            }
            int64_t mid = -1;
            if (near > prior && prior > at) {
                if (!at && !separate && end == turn_at)
                    mid = interior_document_point(end, prior, runtime_.checks.size(), runtime_.o.prompt_cache);
                else if (final_part && (end == turn_at || (separate && end == document_at)))
                    mid = final_document_point(at, end, prior, runtime_.checks.size(), runtime_.o.prompt_cache);
            }
            basalt::core::RunningState interior;
            basalt::model::PrefillCheckpoint extra{prior, earlier}, close{near, nearby}, halfway{mid, interior};
            basalt::model::PrefillCheckpoint capture{last, prefix, prior > at ? &extra : nullptr,
                                                     !separate && near > at ? &close : nullptr, mid > at ? &halfway : nullptr};
            if (prefix_at > at && prefix_at < end && (at == 0 || final_part || appended) && (end == turn_at || separate) &&
                !beside && !batch_running && !gridded && !pr.yield)
                pr.captures = &capture;
            // No extra stop or KV copy. Hold the running state locally until the read succeeds.
            std::optional<ConvCheckpoint> pass;
            if (runtime_.o.late_edit_checkpoint && at == 0 && end == document_at && end >= 32768 + 8192 &&
                root_at < 0 && stride_at.empty() && !gridded && !beside && !pr.yield && !pr.others &&
                document_pass_room(runtime_.check_pool, runtime_.o.prompt_cache,
                                   runtime_.conversations->enabled(), runtime_.disk.enabled())) {
                pr.checkpoint = [&](int64_t pos, const basalt::core::RunningState& st, std::string& error) {
                    if (pass || !document_pass(pos, end)) return true;
                    const size_t bytes = st.bytes();
                    if (!runtime_.capture_admit(bytes + pos * sizeof(int32_t), runtime_.untiered_park_floor())) return true;
                    runtime_.ckd_finish();
                    try {
                        pass.emplace().ids.assign(ids32.begin(), ids32.begin() + pos);
                        pass->state_a.resize(bytes);
                    } catch (const std::bad_alloc&) {
                        pass.reset();
                        return true;   // the extra checkpoint is optional
                    }
                    pass->source = ConvCheckpoint::kPeriodic;
                    std::copy(st.head.begin(), st.head.end(), pass->state_a.begin());
                    return basalt::core::running_copy_out(st, pass->state_a.data(), error);
                };
            }
            bool failed = false;
            {
                const basalt::core::trace::Scope cs(basalt::core::trace::Site::prefill_chunk);
                mark_first_phase(FirstTokenTiming::Other);
                r = beside ? read_beside(pr, failed) : rt_.session().prefill_chunk(pr);
                mark_first_phase(FirstTokenTiming::Read);
            }
            if (failed) return Flow::error;
            if (pass && r.ok() && !runtime_.halted()) runtime_.keep_check(std::move(*pass));
            if (r.ok() && pr.captures && !prefix.regions.empty() && !runtime_.halted()) {
                // Keep the chain ordered. All snapshots borrow window scratch and
                // must be copied before any following window can use it.
                const auto save_document = [&](int64_t pos, const basalt::core::RunningState& state, const char* what) {
                    if (state.regions.empty()) return true;
                    if (state.bytes() == rt_.session().running_bytes() &&
                        rt_.checkpoint_at(pos, ConvCheckpoint::kDocument, ids, &state)) return true;
                    emit_err("saving %s failed: %s", what, runtime_.err.c_str());
                    return false;
                };
                if ((mid > at && !save_document(mid, interior, "a document midpoint")) ||
                    (prior > at && !save_document(prior, earlier, "an earlier document checkpoint")) ||
                    (capture.nearby && !save_document(near, nearby, "a nearby document checkpoint")))
                    return Flow::error;
                if (prefix.bytes() != rt_.session().running_bytes() ||
                    !rt_.checkpoint_at(last, separate || appended ? ConvCheckpoint::kDocument : ConvCheckpoint::kRoot, ids, &prefix)) {
                    emit_err("saving a document checkpoint failed: %s", runtime_.err.c_str());
                    return Flow::error;
                }
            }
            if (r.ok() && give_way.tokens > 0 && !runtime_.halted()) {
                at = base + give_way.tokens;
                return park_prompt(give_way.chunk_rows);
            }
            if (beside && r.ok()) progress_line("PP", end);
            if (!runtime_.halted()) {
                runtime_.burst_held += end - at;
                at = end;
                if (as_text) pass_blocks(true);
                resumed_chunk = 0;
                // a shorter request waits (BYIELD): the read gives way at this chunk's end, its part kept in its slot
                // A lone grid can be withdrawn after its part (for example, if a room check succeeded but the
                // prompt had to borrow expert slots). In that case finish the read without giving way.
                // Once a lagged turn read reaches `ck_to`, finish its remaining <= lag rows so the checkpoint at `ck_to` is saved.
                const bool past_lagged_ck = (ck_to >= 0 && ck_to < to && at >= ck_to) ||
                                            std::any_of(std::begin(late_media_), std::end(late_media_), [&](int64_t c) { return c >= 0 && at >= c; });
                const bool mid_image = as_text && next_block_ < blocks_.size() && blocks_[next_block_].at < at;
                if (r.ok() && grid > 0 && at < text_end && !past_lagged_ck && !mid_image &&
                    (batch_running || rt_.session().prefill_alone_rows() > 0) && yield_admission()) return Flow::quit;
                if (r.ok() && at < text_end && !beside) {
                    mark_first_phase(FirstTokenTiming::Other);
                    if (!prompt_decode_windows(start, [&] { return rt_.read_window_ready(); },
                                               [&] { return rt_.next_batch_window(); })) return Flow::error;
                    if (!rt_.drain_split_pipeline()) return Flow::error;
                    mark_first_phase(FirstTokenTiming::Slots);
                    if (runtime_.halted()) { cancelled = true; return Flow::quit; }
                    continue;   // the synchronized chunk already reported its progress
                }
            }
        }
        if (r.status == basalt::model::Status::Refused) {   // no room for this prompt: the engine serves on
            rt_.session().end_prompt();
            // beside running slots the room comes back when one ends: the admission waits for it (BWAIT, as admit_room's)
            if (runtime_.admit_slot >= 0 && rt_.batch_running()) {
                basalt::log::info("basalt serve", "a request of %lld tokens waits for room at %lld (%s)", (long long) n,
                                  (long long) at, r.message.c_str());
                std::printf("BWAIT %d\n", runtime_.admit_slot);
                runtime_.admit_slot = -1;
                return Flow::next;
            }
            basalt::log::warn("basalt serve", "%s", r.message.c_str());
            emit_err("%s", r.message.c_str());
            return Flow::next;
        }
        if (!r.ok()) {
            emit_engine_exit(r.message);
            return Flow::error;
        }
        if (runtime_.halted()) {
            // STOP, EOF and critical RAM are otherwise silent: say which one ended the read
            basalt::log::info("basalt serve", "a prompt read was halted: stop %d, stdin lost %d, ram %d",
                              (int) runtime_.stop_req.load(), (int) runtime_.stdin_lost.load(), (int) runtime_.ram_stopped());
            cancelled = true;
            return Flow::quit;
        }
        runtime_.pp_reached = std::max(runtime_.pp_reached, at);
        progress_line("PP", at);
        // The full projected block has landed. Keep the image and its state together.
        if (image && at < to && can_yield && n - 1 - at > kWindowReadMax && yield_requested()) return park_prompt(0);
        const bool image_past_lagged_ck = (ck_to >= 0 && ck_to < to && at >= ck_to) ||
                                          std::any_of(std::begin(late_media_), std::end(late_media_),
                                                      [&](int64_t c) { return c >= 0 && at >= c; });
        if (image && at < to && !image_past_lagged_ck && admission_yieldable() && n - 1 - at > kWindowReadMax &&
            yield_admission())
            return Flow::quit;
    }
    mark_first_phase(FirstTokenTiming::Other);
    // A model with a retained prompt window can save the preceding grid boundary without
    // interrupting the read. An explicit interval owns all periodic checkpoints when set.
    if (runtime_.o.late_edit_checkpoint && runtime_.o.kv_host_vmm && !runtime_.o.kv_host_vmm_auto &&
        !runtime_.o.prompt_cache_every &&
        ck_to > 0 && ck_to == turn_at && ck_to != root_at && at == to && at == n - 1 &&
        runtime_.o.batch == 1 && runtime_.o.prompt_cache > 0 && !runtime_.o.reproducible &&
        !geni && !ppl && req_score < 0 && !reply_drawn() && !req_decode_only && !req_bias_present &&
        runtime_.req_imgs.empty() && runtime_.live_imgs.empty() && !resumed_partial && !resumed_from0 &&
        document_pass_room(runtime_.check_pool, runtime_.o.prompt_cache,
                           runtime_.conversations->enabled(), runtime_.disk.enabled())) {
        const int64_t pos = late_edit_boundary(part_from, at, ck_to, rt_.session().prefill_window_rows(),
                                                rt_.session().checkpoint_lag_rows());
        if (pos > 0 && pos > root_at && !runtime_.halted() &&
            runtime_.capture_admit(runtime_.check_bytes + 2 * pos * sizeof(int32_t), runtime_.untiered_park_floor()) &&
            !rt_.checkpoint_at(pos, ConvCheckpoint::kPeriodic, ids)) {
            emit_engine_exit("saving a conversation checkpoint failed: " + runtime_.err);
            return Flow::error;
        }
    }
    for (int64_t& late : late_media_) {
        if (late < 0 || late > at) continue;
        if (!rt_.checkpoint_at(std::exchange(late, -1), ConvCheckpoint::kTurnEnd, ids)) {
            emit_engine_exit("saving a conversation checkpoint failed: " + runtime_.err);
            return Flow::error;
        }
    }
    if (ck_to >= 0 &&
        !rt_.checkpoint_at(ck_to, part_checkpoint_source(ids, ck_to, root_at, runtime_.o.turn_token,
                                                         stride_checkpoint(ck_to), ck_to == edit_at || ck_to == pre_root_at), ids)) {
        emit_engine_exit("saving a conversation checkpoint failed: " + runtime_.err);
        return Flow::error;
    }
    if (ck_to >= 0 && ck_to == turn_at && ck_to != root_at && turn_anchor) mark_turn_anchor(runtime_.checks, ck_to);
    mark_first_phase(FirstTokenTiming::Checkpoint);
    const bool stride = stride_checkpoint(to);
    if ((after_image || stride) && can_yield && n - 1 - at > kWindowReadMax && !runtime_.halted() && yield_requested()) return park_prompt(0);
    // the part goes on past a stride: what comes between two of its chunks comes here too
    const bool mid_image = as_text && next_block_ < blocks_.size() && blocks_[next_block_].at < at;
    if (((stride && on_grid && (ran || rt_.session().prefill_alone_rows() > 0)) ||
         (after_image && !runtime_.halted() && admission_yieldable() && n - 1 - at > kWindowReadMax)) &&
        !mid_image && yield_admission())
        return Flow::quit;
    if (stride && between) {
        mark_first_phase(FirstTokenTiming::Other);
        if (!prompt_decode_windows(chunk_start, [&] { return rt_.read_window_ready(); },
                                   [&] { return rt_.next_batch_window(); })) return Flow::error;
        if (!rt_.drain_split_pipeline()) return Flow::error;
        mark_first_phase(FirstTokenTiming::Slots);
        if (runtime_.halted()) { cancelled = true; return Flow::quit; }
    }
    return Flow::proceed;
}

// One chunk of a batch admission's prompt read beside the running slots: the chunk runs on a worker thread (its kernels on
// the model's prompt stream, at the lowest priority) while this thread runs the slots' windows (at the greatest), so the
// slots go on decoding and the chunk takes what the card has left. The chunk and the windows share no scratch and no
// session, so every row's bits are those of the same work run alone. `failed`: a window failed (its ERR is out).
basalt::model::Result SessionRequest::read_beside(basalt::model::PrefillRequest& pr, bool& failed) {
    basalt::model::ModelSession& ses = rt_.session();
    basalt::model::PrefillRequest req = pr;
    std::atomic<int64_t> reached{-1};
    const int64_t base = pr.pos;
    req.progress = [&reached, base](int k) { reached.store(base + k); };
    req.live = nullptr;
    req.stop = nullptr;
    req.beside = true;
    std::atomic<bool> done{false};
    basalt::model::Result res;
    auto& credit = basalt::model::beside_credit();
    auto& need = basalt::model::beside_need();
    auto& unpaced = basalt::model::beside_unpaced();
    const auto share = [&, step = ses.beside_step_tokens()] { return basalt::model::step_tokens(rt_.last_round_rows, step); };
    const bool paced = ses.prefill_beside_paced();
    const bool ready0 = paced && !failed && rt_.read_window_ready();
    credit.store(basalt::model::beside_initial_credit(share(), ready0), std::memory_order_release);
    need.store(0, std::memory_order_release);
    unpaced.store(!ready0, std::memory_order_release);
    basalt::model::batch_capture_held().store(true, std::memory_order_release);
    std::exception_ptr worker_error;
    struct BesideScope {
        basalt::model::ModelSession& session;
        std::atomic<bool>& finished;
        std::thread worker;
        ~BesideScope() {
            basalt::model::beside_unpaced().store(true, std::memory_order_release);
            if (worker.joinable()) {
                // If a window throws, the worker may still need the serving thread to return its loan.
                while (!finished.load(std::memory_order_acquire)) {
                    session.beside_service();
                    std::this_thread::sleep_for(std::chrono::microseconds(50));
                }
                worker.join();
            }
            basalt::model::beside_unpaced().store(false, std::memory_order_release);
            basalt::model::beside_need().store(0, std::memory_order_release);
            basalt::model::beside_credit().store(0, std::memory_order_release);
            basalt::model::batch_capture_held().store(false, std::memory_order_release);
        }
    } scope{ses, done, {}};
    scope.worker = std::thread([&] {   // (a session makes its own card current for a prompt read, on any thread)
        try {
            res = ses.prefill_chunk(req);
        } catch (...) {
            worker_error = std::current_exception();
        }
        done.store(true, std::memory_order_release);
    });
    // each step: the running slots' round first, then the chunk takes the step's budget (model::step_tokens)
    int64_t baseline_round_us = 0;
    auto last_round = Clock::now();
    while (!done.load(std::memory_order_acquire)) {
        ses.beside_service();
        if (!paced) {
            if (!failed && rt_.beside_window_ready()) {
                if (!rt_.next_batch_window()) failed = true;
                basalt::core::progress_beat();
            } else {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
            continue;
        }
        if (!failed && rt_.read_window_ready()) {
            unpaced.store(false, std::memory_order_release);
            const int64_t s = share();
            const int64_t waited_us = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - last_round).count();
            if (!basalt::model::beside_should_run_round(credit.load(std::memory_order_acquire), s,
                                                        need.load(std::memory_order_acquire), waited_us,
                                                        basalt::model::beside_wait_budget_us(baseline_round_us))) {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
                continue;
            }
            const auto t0 = Clock::now();
            if (!rt_.next_batch_window()) failed = true;
            const auto t1 = Clock::now();
            const int64_t round_us = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
            baseline_round_us = basalt::model::beside_update_round_us(baseline_round_us, round_us);
            last_round = t1;
            basalt::model::beside_grant(share());
            basalt::core::progress_beat();
        } else {
            unpaced.store(true, std::memory_order_release);   // nothing decodes: the chunk runs on unpaced
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
    }
    scope.worker.join();
    if (worker_error) std::rethrow_exception(worker_error);
    if (const int64_t k = reached.load(); k >= 0) runtime_.pp_reached = std::max(runtime_.pp_reached, k);
    return res;
}

// A batch admission's read gives way to a shorter waiting request when the server asks (BYIELD <slot>): the slot keeps the
// prompt read so far (cells and running state at `at`, a chunk boundary of the canonical grid), marked partial, and the
// same request goes on from there when it is admitted again (request_restore.cpp), reading the same chunks it would have.
bool SessionRequest::yield_admission() {
    runtime_.answer_left();
    const int b = runtime_.admit_slot;
    if (!admission_can_yield(b, runtime_.bs.size(), ppl != nullptr, runtime_.o.prompt_cache)) return false;
    {
        std::lock_guard<std::mutex> lk(runtime_.in_mu);
        const std::string want = "BYIELD " + std::to_string(b);
        auto it = std::find(runtime_.in_lines.begin(), runtime_.in_lines.end(), want);
        if (it == runtime_.in_lines.end()) return false;
        runtime_.in_lines.erase(it);
    }
    runtime_.ckd_finish();
    BSlot& sb = runtime_.bs[(size_t) b];
    auto sfx = std::move(sb.sfx);
    sb = BSlot{};
    sb.sfx = std::move(sfx);
    sb.ids.assign(ids32.begin(), ids32.begin() + at);
    sb.imgs = runtime_.imgs_below(runtime_.req_imgs, at);
    sb.adapter = runtime_.adapter_cached;
    sb.cached = true;
    sb.partial = true;
    sb.partial_from0 = read_from == 0 || resumed_from0;
    sb.partial_prompt = ids32;
    sb.partial_imgs = runtime_.req_imgs;
    sb.partial_owner = held_handle;
    sb.checks = share_chain(runtime_.checks);
    sb.idle_busy = runtime_.busy_now();
    sb.idle_wall = Clock::now();
    if (b == 0 && runtime_.slot0_solo()) {
        runtime_.live = sb.ids;
        runtime_.live_imgs = sb.imgs;
        runtime_.live_ok = true;
    }
    runtime_.pp_reached = std::max(runtime_.pp_reached, at);
    yielded_at = at;
    yielded_slot = b;
    cancelled = true;
    rt_.session().end_prompt();
    basalt::log::info("basalt serve", "slot %d's read gives way at %lld of %lld tokens", b, (long long) at, (long long) n);
    return true;
}

Flow SessionRequest::complete_begin() {
    if (!basalt::core::diagnostics().decode_timing || windows == 0) return Flow::proceed;
    using Host = basalt::core::DecodeHostTiming;
    const double w = (double) windows;
    const double emit = host_timing_.ms[Host::kEmit];
    const double draft = std::max(0.0, timing_commit_draft_emit_ - timing_commit_ - emit);
    basalt::log::info("basalt decode timing",
                      "%lld windows, avg T %.2f, %.2f tokens/window, %.2f ms/window: verify %.2f, commit/emit %.2f, draft %.2f",
                      (long long) windows, timing_rows_ / w, produced_n / w, decode_ms / w,
                      timing_verify_ / w, (timing_commit_ + emit) / w, draft / w);
    const auto adapt = rt_.session().decode_adapt_stats();
    std::string phases;
    for (int i = 0; i < Host::kHostPhases; ++i) {
        char b[80];
        std::snprintf(b, sizeof b, "%s%s %.3f", i == 0 ? "" : ", ", Host::names[i], host_timing_.ms[i] / w);
        phases += b;
    }
    basalt::log::info("basalt decode host", "ms/window: %s; adapt thread %.3f; swaps copied %.1f MiB in, %.1f MiB out",
                      phases.c_str(), (double) (adapt.worker_ns - adapt0_.worker_ns) / (w * 1e6),
                      (double) (adapt.in_bytes - adapt0_.in_bytes) / 1048576.0,
                      (double) (adapt.out_bytes - adapt0_.out_bytes) / 1048576.0);
    return Flow::proceed;
}

// Positions at..to as decode windows of up to `fw` rows, every row a prompt token: the rows a batch slot reads for the
// same prompt (BSlot::pend), so the cells are the same either way.
Flow SessionRequest::read_windows(int64_t to, int fw) {
    int32_t pick = 0;
    basalt::model::ModelSession* s = &rt_.session();
    // Return any open prompt-path cache loan before running verifier windows (mirrors slot_read's read_window path),
    // so folded prompt tail tokens run with the full resident expert cache instead of spilling to the doorbell graph.
    mark_first_phase(FirstTokenTiming::Other);
    if (const Flow flow = prompt_end(); flow != Flow::proceed) return flow;
    mark_first_phase(FirstTokenTiming::PromptEnd);
    while (at < to) {
        int keep = (int) std::min<int64_t>(fw, to - at);
        if (join_read_tail(at, to, n, fw, max_new) && !req_decode_only && !batch_first && read_from == 0 &&
            runtime_.o.prompt_cache == 0 && runtime_.o.batch == 1 && req_sp.greedy && req_logprobs < 0 &&
            !ppl && req_score < 0 && !req_bias_present && runtime_.req_imgs.empty() && !script_guard.on && (!gguard || !gguard->on()) &&
            s->fold_read_tail(ids32.data() + at, keep)) {
            // The first decode window will commit these prompt rows and emit only its last pick.
            fold_p0 = at;
            at = to;
            return Flow::proceed;
        }
        basalt::model::DecodeRequest d;
        d.tokens = ids32.data() + at;
        d.n_tokens = keep;
        d.pos = at;
        d.next_token = &pick;
        mark_first_phase(FirstTokenTiming::Other);
        basalt::model::Result r = s->decode_window(d);
        mark_first_phase(FirstTokenTiming::Windows);
        if (first_token_timing) ++first_token_timing->windows;
        if (r.ok()) r = s->decode_kept(&s, &keep, 1);
        mark_first_phase(FirstTokenTiming::Commit);
        if (!r.ok()) {
            emit_engine_exit(r.message);
            return Flow::error;
        }
        at += keep;
        runtime_.pp_reached = std::max(runtime_.pp_reached, at);
        progress_line("PP", at);
        if (runtime_.halted()) { cancelled = true; return Flow::quit; }
    }
    return Flow::proceed;
}

}  // namespace basalt::program::serve
