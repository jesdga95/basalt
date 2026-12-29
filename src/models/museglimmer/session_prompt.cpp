// src/models/museglimmer/session_prompt.cpp - a Muse Glimmer session's prompt: the chunks of the canonical grid.
#include "models/museglimmer/session_internal.hpp"

#include "basalt/core/cuda_error.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/vision/preprocess.hpp"
#include "basalt/vision/video.hpp"
#include "models/museglimmer/image_pair_plan.hpp"

#include <cstdlib>
#include <future>
#include <limits>

namespace basalt::models::museglimmer {

void Session::drain_split_prompt_error(const char* reason) const {
    if (!m_.cut().split()) return;
    // A failed submission may leave peer work without a fence on the primary stream.
    const auto drain = [this] {
        const cudaError_t primary = cudaStreamSynchronize(stream_);
        return split_sync() && primary == cudaSuccess;
    };
    if (drain()) return;
    (void) cudaGetLastError();
    if (drain()) return;
    try {
        basalt::log::error("basalt museglimmer", "cannot drain the split after a prompt error (%s)", reason);
    } catch (...) {
        // Error reporting must not prevent retirement.
    }
    core::end_engine(1);
}

// A prompt read in pieces of the canonical grid (each ends at the next grid boundary): a
// piece that reaches past its chunk's first decode window of rows runs the prompt path, one within them decode windows,
// so a prompt's rows take the same arithmetic in one call, one call a piece, or calls cut past a chunk's first window
// (the server's turn checkpoint). A piece read beside batch windows (r.beside, on a worker thread)
// runs on the prompt path's stream, paced, or (a decode window's rows) on the side scratch launched direct: it shares
// no scratch, stream or graph with the windows. A prompt-path piece that ends a drafter ring's cells or more before
// the read's stop (the call's last token, and the rows the request says follow it) passes the drafter by: no block
// reaches its rows (draft_reaches), so its taps and its commit are left out and the rings start again after it. One
// that ends before that stop gives no logits and leaves only its keys and values (and its taps, where they are taken),
// also when a stop ends the read there: the rows after it, a decode window and a saved state read nothing else of it. So
// the model's last layer ends at them (PromptPath::forward's kv_only).
// Pieces with pictures always run the prompt path, even inside the first window.
model::Result Session::prefill_chunk(const model::PrefillRequest& r) {
    std::optional<core::OnDevice> on;
    if (r.beside) on.emplace(m_.device());
    if (stale_ && r.pos > 0) return stale();
    keep_before(r.pos);
    if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "museglimmer: the prompt runs past the context"};
    if (model::Result b = kv_back(r.pos + r.n_tokens); !b.ok()) return b;
    mirrored_ = std::min<int64_t>(mirrored_, r.pos);
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    stale_ = true;   // until the rows are in (an error or an exception leaves it set)
    if (ds_) ds_->rewind(r.pos);   // even an interrupted read supersedes the last offer
    std::string err;
    const cudaStream_t ps = r.beside ? sh_->prompt.beside_stream() : stream_;
    if (r.beside) {   // after the session's own work
        if (const cudaError_t e = cudaStreamSynchronize(stream_); e != cudaSuccess)
            return {model::Status::Error, core::cuda_error_message("museglimmer", "the session stream failed", e)};
    }
    // the next chunk may start on the first card while this one runs on the second: always where this one leaves no taps,
    // else where the second card has room to hold them
    const bool pipeline = !r.beside && !r.between && split_ahead(m_.pack(), m_.cut(), false);
    const bool taps_wait = pipeline && split_ahead(m_.pack(), m_.cut(), true);
    bool staged = false;
    const int64_t end = r.pos + r.n_tokens + std::max<int64_t>(r.rows_after, 0);   // the read's stop
    int windows = 0;
    const int grid = prompt_grid(m_.pack(), m_.cut(), m_.flags().prompt_cache_every);
    if (r.n_images > 0) {
        end_drafter_swap();   // the prompt path's buffers back (and the drafter, if swapped), should a request read rows without images_done
    }
    std::vector<PromptPath::PictureRows> pics;    // the piece's
    for (int t0 = 0; t0 < r.n_tokens;) {
        // Drain a chunk already started on the first card, but never start another after a stop.
        const bool stop = r.stop && r.stop();
        if (stop && !staged) break;
        const int64_t at = r.pos + t0;
        const int n = (int) std::min<int64_t>(r.n_tokens - t0, (at / grid + 1) * grid - at);
        pics.clear();
        for (int i = 0; i < r.n_images; ++i) {
            const model::PrefillImageSpan& s = r.images[i];
            const int64_t a = std::max(s.pos, at), b = std::min(s.pos + s.n_rows, at + n);
            if (a < b) pics.push_back({(int) (a - at), (int) (b - a), s.rows + (size_t) (a - s.pos) * g_.n_embd});
        }
        if ((at + n - 1) % grid >= kRows || !pics.empty()) {   // the prompt path
            const int left = r.n_tokens - t0 - n;
            const bool drafted = ds_ && draft_reaches(*ds_, at, n, end);
            const int next = pipeline && (!drafted || taps_wait) && !stop && left > kRows ? std::min(grid, left) : 0;
            const bool next_drafted = next && ds_ && draft_reaches(*ds_, at + n, next, end);
            const bool kv_only = at + n < end;
            try {
                if (m_.cut().split()) split_prompt(r.tokens + t0, nullptr, n, at, drafted, kv_only, staged, next, next_drafted);
                else sh_->prompt.chunk(r.tokens + t0, n, at, caches_, ps, r.beside, -1, adapter_, drafted, kv_only, pics);
                staged = next > 0;
                if (drafted) sh_->prompt.draft_commit(*ds_, n, at, ps, staged);
                else if (ds_) note_skip(*ds_, at, n);
            } catch (const std::exception& e) {
                drain_split_prompt_error(e.what());
                return {model::Status::Error, std::string("museglimmer: the prompt: ") + e.what()};
            }
            if (!check(err)) return {model::Status::Error, "museglimmer: " + err};
            if (const cudaError_t e = cudaStreamSynchronize(ps); e != cudaSuccess)
                return {model::Status::Error, core::cuda_error_message("museglimmer", "the prompt failed", e)};
            hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
            for (const PromptPath::PictureRows& p : pics) std::fill_n(hist_.end() - n + p.at, p.n, g_.image_token);
            head_rows_ = 0;     // no logits for these rows
        } else if (r.beside) {   // the side scratch, launched direct (a graph holds the scratch it was captured on)
            if (!sh_->side) return {model::Status::Error, "museglimmer: a chunk beside the windows of a start without them"};
            x_ = sh_->side.get();
            stage(r.tokens + t0, n, at, nullptr);
            body(n, 0, logits_);
            draft_commit(x_->draft.dacc, n, at, stream_);
            x_ = sh_.get();
            if (!check(err)) return {model::Status::Error, "museglimmer: " + err};
            if (const cudaError_t e = cudaStreamSynchronize(stream_); e != cudaSuccess)
                return {model::Status::Error, core::cuda_error_message("museglimmer", "the prompt failed", e)};
            hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
        } else {
            if (!forward(r.tokens + t0, n, at, 0, err)) return {model::Status::Error, "museglimmer: " + err};
            draft_commit(x_->draft.dacc, n, at, stream_);
            hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
            ++windows;
        }
        t0 += n;
        if (r.progress && (n > kRows || windows % 64 == 0 || t0 == r.n_tokens)) {
            if (const cudaError_t e = cudaStreamSynchronize(stream_); e != cudaSuccess)
                return {model::Status::Error,
                        core::cuda_error_message("museglimmer", "the prompt failed before reporting progress", e)};
            r.progress(t0);
        }
        if (stop) break;
    }
    if (const cudaError_t e = cudaStreamSynchronize(stream_); e != cudaSuccess)
        return {model::Status::Error, core::cuda_error_message("museglimmer", "the prompt failed at the final sync", e)};
    if (m_.kv_host_vmm()) sh_->prompt.free_kv_prefetch();
    stale_ = false;
    return {};
}

// ---- [vision] pictures (vision/encoder.hpp): each <|patch|> run's rows are the projector's, read in place of the tokens'
// embeddings after their norm, at plain sequential positions and under the causal mask, as a prompt's chunks are.
void Session::end_drafter_swap() {
    const bool was_swapped = draft_swapped_;
    if (!draft_swapped_) {
        m_.encoder().release();
        m_.pair_encoder().release();
        return;
    }
    draft_swapped_ = false;
    m_.encoder().release();   // the region back first: the reload takes the card as the prompt path leaves it
    m_.pair_encoder().release();
    const bool reloaded = m_.reload_drafter();
    // LOCAL FEATURE (LOCAL-FEATURES.md §2): the swap-back — the drafter's weights come back (the prompt
    // path's buffers have their own restore line from the lender).
    if (was_swapped && reloaded && m_.encoder().movement_logs())
        basalt::log::info("basalt museglimmer", "vision restore: the drafter's %.2f GiB is back",
                          (double) m_.drafter_swap_bytes() / (double) kGiB);
    // The prompt path re-laid itself without the drafter's scratch while the weights were out (unpark reads
    // has_drafter() live): lay it again now that the weights are back, or wb_/dacc_/dact_ stay null.
    if (sh_) {
        sh_->prompt.park();
        std::string e;
        if (!sh_->prompt.unpark(e))
            basalt::log::error("basalt museglimmer", "the prompt path's buffers after the drafter swap: %s", e.c_str());
    }
    if (ds_) draft_reset(ds_->end);   // the rings' state is the last committed row either way; no tree survives the swap
}

model::Result Session::lend_encoder() {
    // LOCAL FEATURE (LOCAL-FEATURES.md §2, vision room — supply side): the lend list (prompt-path buffers,
    // then the drafter's weights as a no-flag candidate, BASALT_NO_DRAFTER_SWAP=1 vetoes).
    vision::ImageEncoder& enc = m_.encoder();
    if (!enc.staged()) return {model::Status::NotImplemented, "museglimmer: started without --vision"};
    // ENC runs between calls. Drain prompt and decode streams before reusing their shared staging planes.
    if (const cudaError_t e = cudaDeviceSynchronize(); e != cudaSuccess)
        return {model::Status::Error, core::cuda_error_message("museglimmer", "the session streams failed", e)};
    // The region a request's pictures take is lent from what may move: the prompt path's buffers (a cudaMalloc brings
    // them back) and, single card, alone and with no drafts in flight, the drafter's weights (end_drafter_swap reloads
    // them; the rings and scratch stay). Each lend call frees the smallest set covering its want + the card's spare -
    // the cheap park first, the drafter reload only when the park cannot cover the shortfall alone, and not at
    // all when the weights alone can - and a call nothing can cover is refused before anything moves.
    const bool can_swap = !m_.cut().split() && m_.has_drafter() && alone() && ds_ && ds_->pending == 0 && !ds_->tree_ready &&
                          !draft_swapped_;
    Shared* sh = sh_.get();
    const uint64_t spare = m_.card_spare();
    const bool drop_graphs = m_.kv_host_vmm() && m_.kv_alias_prompt() && alone();
    enc.set_lender({[this, sh, spare, drop_graphs, can_swap](uint64_t want, std::string& e) {
                        size_t free_b = 0, total_b = 0;
                        core::gpu_mem_info(&free_b, &total_b);
                        const uint64_t need = want + spare;
                        if (free_b >= need) return true;
                        const uint64_t shortfall = need - free_b;
                        const uint64_t park_b = sh->prompt.allocated_bytes();
                        const uint64_t drafter_b = can_swap ? m_.drafter_swap_bytes() : 0;
                        const auto mib = [](uint64_t b) { return (unsigned long long) (b >> 20); };
                        if (shortfall > park_b + drafter_b) {
                            e = "no device memory for the image encoder (" + std::to_string(mib(want)) + " MiB beside the card's " +
                                std::to_string(mib(spare)) + " MiB spare; " + std::to_string(mib(free_b)) + " MiB free, and the prompt " +
                                "path's " + std::to_string(mib(park_b)) + " MiB with the drafter's " + std::to_string(mib(drafter_b)) +
                                " MiB cannot cover it)";
                            return false;
                        }
                        const bool do_park = park_b > 0 && (shortfall <= park_b || drafter_b == 0 || shortfall > drafter_b);
                        const bool do_swap = drafter_b > 0 && shortfall > park_b;
                        if (do_park) {
                            if (drop_graphs) clear_graphs();
                            sh->prompt.park();
                        }
                        bool swapped_now = false;   // this lend call's swap outcome, for the borrow logs
                        if (do_swap) {
                            drop_draft_graphs();   // they read the drafter's weights: gone before the buffers are
                            draft_swapped_ = swapped_now = m_.unload_drafter();
                        }
                        core::gpu_mem_info(&free_b, &total_b);
                        if (free_b >= need) {
                            // LOCAL FEATURE (LOCAL-FEATURES.md §2): the borrow is logged like mistral5's
                            // "vision borrow:" line — what left the card and where it goes back from.
                            std::string what;
                            if (do_park) what += "prompt buffers " + std::to_string(park_b >> 20) + " MiB";
                            if (swapped_now) {   // the swap's outcome: unload_drafter can refuse after do_swap
                                if (!what.empty()) what += ", ";
                                what += "drafter";
                            }
                            if (!what.empty() && m_.encoder().movement_logs())
                                basalt::log::info("basalt museglimmer", "vision borrow: %s for the image encoder",
                                                  what.c_str());
                            // LOCAL FEATURE (LOCAL-FEATURES.md §2): the borrow's movement — each part's
                            // origin and where it went, and how it comes back.
                            if (m_.encoder().movement_logs()) {
                                std::string moved;
                                if (do_park)
                                    moved += "prompt buffers " + std::to_string(park_b >> 20) + " MiB off the card (re-allocated on restore)";
                                if (swapped_now) {
                                    if (!moved.empty()) moved += ", ";
                                    moved += "drafter " + std::to_string(drafter_b >> 20) + " MiB off the card (reloaded on restore)";
                                }
                                if (!moved.empty())
                                    basalt::log::info("basalt museglimmer", "vision room moved: %s", moved.c_str());
                            }
                            return true;
                        }
                        std::string ue;
                        if (!sh->prompt.unpark(ue))   // no prompt may run without them: the card is out of memory it just had
                            basalt::log::error("basalt museglimmer", "the prompt path's buffers: %s", ue.c_str());
                        // Re-entrant by design: end_drafter_swap() releases this encoder mid-attach, and
                        // release() is idempotent (the lent guard fires give_back once), so the restore
                        // above and the release below cannot double-lay the prompt buffers.
                        if (swapped_now) end_drafter_swap();   // the lend failed after the swap: reload now, or speculation stays off
                        e = "no device memory for the image encoder (" + std::to_string(mib(want)) + " MiB beside the card's " +
                            std::to_string(mib(spare)) + " MiB spare; " + std::to_string(mib(free_b)) +
                            " MiB free with the lendable buffers out)";
                        return false;
                    },
                    [this, sh] {
                        std::string e;
                        if (!sh->prompt.unpark(e)) {   // no prompt may run without them: the card is out of memory it just had
                            basalt::log::error("basalt museglimmer",
                                               "the prompt path's buffers lent to the image encoder cannot come back: %s", e.c_str());
                            std::abort();
                        }
                        // LOCAL FEATURE (LOCAL-FEATURES.md §2): the restore is logged like the borrow was.
                        if (m_.encoder().movement_logs())
                            basalt::log::info("basalt museglimmer", "vision restore: the prompt path's buffers are back");
                    }}, sh->prompt.vision_scratch());
    return {};
}

model::Result Session::encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::ImageGrid& grid) {
    if (model::Result r = lend_encoder(); !r.ok()) return r;
    std::string err;
    grid = {};
    if (!m_.encoder().encode(data, bytes, rows, n_rows, grid.w, grid.h, err)) {
        end_drafter_swap();   // the region may still be lent: reload before the request aborts without images_done
        return {model::Status::Error, "museglimmer: " + err};
    }
    return {};
}

model::Result Session::encode_large_image_pair(const std::vector<uint8_t>& first_file,
                                               const std::vector<uint8_t>& second_file,
                                               int first_patches, int second_patches,
                                               model::ImageEncoding& left_output, model::ImageEncoding& right_output) {
    vision::ImageEncoder& a = m_.encoder();
    vision::ImageEncoder& b = m_.pair_encoder();
    if (a.region_open() || b.region_open())
        return {model::Status::NotImplemented, "museglimmer: pictures use the combined encoder"};

    std::string ea, eb;
    const std::span<uint8_t> scratch = sh_->prompt.vision_scratch();
    const int combined_patches = a.batch_patches_for(scratch.size());
    size_t first_free = 0, first_total = 0, second_free = 0, second_total = 0;
    {
        const core::OnDevice on(m_.device_of(0));
        if (!on.ok() || core::gpu_mem_info(&first_free, &first_total) != cudaSuccess) {
            (void) cudaGetLastError();
            return {model::Status::Error, "museglimmer: the first image encoder's room could not be measured"};
        }
    }
    {
        const core::OnDevice on(m_.device_of(1));
        if (!on.ok() || core::gpu_mem_info(&second_free, &second_total) != cudaSuccess) {
            (void) cudaGetLastError();
            return {model::Status::Error, "museglimmer: the second image encoder's room could not be measured"};
        }
    }
    ImagePairRoom room{first_patches,
                       second_patches,
                       a.max_patches(),
                       combined_patches,
                       a.region_bytes(first_patches / 4),
                       a.region_bytes(second_patches / 4),
                       scratch.size(),
                       (uint64_t) first_free,
                       sh_->prompt.vision_lend_bytes(),
                       m_.card_spare(),
                       (uint64_t) second_free,
                       m_.pool_spare(1)};
    ImagePairRoom estimate = room;
    if (image_order(estimate) == ImageOrder::Decline)
        return {model::Status::NotImplemented, "museglimmer: the pictures use one encoder at a time"};

    vision::ImageEncoder::Prepared pa, pb;
    using PairClock = std::chrono::steady_clock;
    int prep_a_ms = 0, prep_b_ms = 0;
    const auto prepare = [&](const std::vector<uint8_t>& file, vision::ImageEncoder::Prepared& pic, int& ms, std::string& err) {
        const auto start = PairClock::now();
        const bool ok = a.prepare(file.data(), file.size(), pic, err);
        ms = (int) std::chrono::duration_cast<std::chrono::milliseconds>(PairClock::now() - start).count();
        return ok;
    };
    try {
        auto right = std::async(std::launch::async, [&] { return prepare(second_file, pb, prep_b_ms, eb); });
        const bool left = prepare(first_file, pa, prep_a_ms, ea);
        if (!right.get() || !left || pa.plan.patches() != first_patches || pb.plan.patches() != second_patches)
            return {model::Status::NotImplemented, "museglimmer: use the single tower for these pictures"};
    } catch (...) {
        return {model::Status::NotImplemented, "museglimmer: paired image preparation has no room"};
    }

    const auto setup_start = PairClock::now();
    vision::ImageEncoder::ResourceResult staged;
    try {
        staged = b.stage_shared(a, m_.device_of(1), eb);
    } catch (...) {
        return {model::Status::NotImplemented, "museglimmer: the second image encoder has no setup room"};
    }
    if (staged == vision::ImageEncoder::ResourceResult::NoRoom)
        return {model::Status::NotImplemented, "museglimmer: the second image encoder has no setup room"};
    if (staged == vision::ImageEncoder::ResourceResult::Error)
        return {model::Status::Error, "museglimmer: " + eb};

    const auto setup_end = PairClock::now();
    struct PairResources {
        vision::ImageEncoder& first;
        vision::ImageEncoder& second;
        PromptPath& prompt;
        bool prompt_parked = false;
        bool keep_secondary = false;
        ~PairResources() {
            first.release();
            second.release();
            first.set_lender({}, {});
            if (prompt_parked) {
                std::string err;
                if (!prompt.unpark(err)) std::abort();
            }
            if (!keep_secondary) second.clear_shared();
        }
    } resources{a, b, sh_->prompt};

    // Optional execution handles consume some of card two's margin. Recheck before either full region opens.
    {
        const core::OnDevice on(m_.device_of(1));
        if (!on.ok() || core::gpu_mem_info(&second_free, &second_total) != cudaSuccess) {
            (void) cudaGetLastError();
            return {model::Status::Error, "museglimmer: the second image encoder's room could not be remeasured"};
        }
    }
    room.second_free = second_free;
    const ImageOrder order = image_order(room);
    if (order == ImageOrder::Decline)
        return {model::Status::NotImplemented, "museglimmer: the second image encoder has no region room"};
    if (order == ImageOrder::Reverse) {
        std::swap(pa, pb);
        std::swap(prep_a_ms, prep_b_ms);
    }
    model::ImageEncoding& first = order == ImageOrder::Reverse ? right_output : left_output;
    model::ImageEncoding& second = order == ImageOrder::Reverse ? left_output : right_output;

    for (int card = 0; card < 2; ++card) {
        const core::OnDevice on(m_.device_of(card));
        if (!on.ok() || cudaDeviceSynchronize() != cudaSuccess)
            return {model::Status::Error, "museglimmer: the session streams failed"};
    }
    const bool park_prompt = room.first_region > room.first_scratch;
    if (park_prompt) {
        if (m_.kv_host_vmm() && m_.kv_alias_prompt() && alone()) clear_graphs();
        sh_->prompt.park();
        resources.prompt_parked = true;
        const uint64_t spare = room.first_spare;
        {
            const core::OnDevice on(m_.device_of(0));
            if (!on.ok() || core::gpu_mem_info(&first_free, &first_total) != cudaSuccess) {
                (void) cudaGetLastError();
                return {model::Status::Error, "museglimmer: the first image encoder's lent room could not be measured"};
            }
        }
        if (spare > std::numeric_limits<uint64_t>::max() - room.first_region || first_free < room.first_region + spare)
            return {model::Status::NotImplemented, "museglimmer: the first image encoder has no region room"};
        a.set_lender({[](uint64_t, std::string&) { return true; },
                      [&resources] {
                          std::string e;
                          if (!resources.prompt.unpark(e)) {
                              basalt::log::error("basalt museglimmer",
                                                 "the prompt path's buffers lent to the image encoder cannot come back: %s",
                                                 e.c_str());
                              std::abort();
                          }
                          resources.prompt_parked = false;
                      }}, {});
    } else {
        a.set_lender({}, scratch);
    }
    b.set_lender({}, {});

    const auto clean_refusal = [&](vision::ImageEncoder::ResourceResult result,
                                   const std::string& err) -> std::optional<model::Result> {
        if (result == vision::ImageEncoder::ResourceResult::NoRoom)
            return model::Result{model::Status::NotImplemented, "museglimmer: the image encoder region has no room"};
        if (result == vision::ImageEncoder::ResourceResult::Error)
            return model::Result{model::Status::Error, "museglimmer: " + err};
        return std::nullopt;
    };
    const auto upload_a = PairClock::now();
    if (auto refused = clean_refusal(a.reserve(pa, ea), ea)) return *refused;
    const auto upload_b = PairClock::now();
    if (auto refused = clean_refusal(b.reserve(pb, eb), eb)) return *refused;
    const auto uploads_done = PairClock::now();
    prep_a_ms += (int) std::chrono::duration_cast<std::chrono::milliseconds>(upload_b - upload_a).count();
    prep_b_ms += (int) std::chrono::duration_cast<std::chrono::milliseconds>((setup_end - setup_start) +
                                                                           (uploads_done - upload_b)).count();

    const auto remaining = [&](int card, uint64_t spare) -> std::optional<model::Result> {
        size_t free_b = 0, total_b = 0;
        const core::OnDevice on(m_.device_of(card));
        if (!on.ok() || core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
            (void) cudaGetLastError();
            return model::Result{model::Status::Error, "museglimmer: the image encoder's remaining room could not be measured"};
        }
        if (free_b < spare)
            return model::Result{model::Status::NotImplemented, "museglimmer: the image encoder cannot preserve the card's spare"};
        return std::nullopt;
    };
    if (auto refused = remaining(0, room.first_spare)) return *refused;
    if (auto refused = remaining(1, room.second_spare)) return *refused;

    first.grid = {0, 0, pa.plan.w(), pa.plan.h()};
    second.grid = {0, 0, pb.plan.w(), pb.plan.h()};
    first.n_rows = pa.plan.cells();
    second.n_rows = pb.plan.cells();
    std::future<bool> later;
    try {
        later = std::async(std::launch::async, [&] {
            try {
                const auto started = PairClock::now();
                const bool ok = b.run(pb.picture, nullptr, 1, second.rows, eb);
                second.encoder_ms = prep_b_ms +
                                    (int) std::chrono::duration_cast<std::chrono::milliseconds>(PairClock::now() - started).count();
                return ok;
            } catch (...) {
                eb = "the second image encoder stopped";
                return false;
            }
        });
    } catch (...) {
        return {model::Status::NotImplemented, "museglimmer: the second image encoder could not start"};
    }
    bool first_ok = false;
    try {
        const auto started = PairClock::now();
        first_ok = a.run(pa.picture, nullptr, 1, first.rows, ea);
        first.encoder_ms = prep_a_ms +
                           (int) std::chrono::duration_cast<std::chrono::milliseconds>(PairClock::now() - started).count();
    } catch (...) {
        ea = "the first image encoder stopped";
    }
    const bool second_ok = later.get();
    if (!first_ok || !second_ok) return {model::Status::Error, "museglimmer: " + (!first_ok ? ea : eb)};
    resources.keep_secondary = true;
    return {};
}

model::Result Session::encode_images(const std::vector<std::vector<uint8_t>>& files,
                                     const std::function<bool(size_t, model::ImageEncoding&&)>& done) {
    vision::ImageEncoder& enc = m_.encoder();
    const auto batch = [&](size_t begin, size_t end) -> model::Result {
        if (begin == end) return {};
        if (model::Result r = lend_encoder(); !r.ok()) return r;
        std::string err;
        const auto put = [&](size_t i, std::vector<float>&& rows, int n, int w, int h) {
            model::ImageEncoding image;
            image.rows = std::move(rows);
            image.n_rows = n;
            image.grid.w = w;
            image.grid.h = h;
            return done(begin + i, std::move(image));
        };
        if (!enc.encode_images(std::span(files).subspan(begin, end - begin), put, err)) {
            end_drafter_swap();   // the region may still be lent: reload before the request aborts without images_done
            return {model::Status::Error, "museglimmer: " + err};
        }
        return {};
    };
    const int cards = m_.cut().cards();
    if (files.size() < 2 || enc.region_open() ||
        !pair_session(alone(), cards, cards == 2 && m_.device_of(0) != m_.device_of(1), enc.staged()))
        return batch(0, files.size());

    // Inspect headers only. On a bad file the regular decoder publishes the valid prefix and its original error.
    std::vector<int> patches;
    for (const auto& file : files) {
        basalt::vision::Size size;
        std::string err;
        if (!basalt::vision::image_dimensions(file.data(), file.size(), size, err)) return batch(0, files.size());
        patches.push_back(vision::plan_image(size.w, size.h, enc.geometry().max_image_tokens).patches());
    }
    const int capacity = enc.batch_patches_for(sh_->prompt.vision_scratch().size());
    size_t begin = 0;
    for (size_t i : independent_image_pairs(patches, enc.max_patches(), capacity)) {
        if (begin != i) {
            if (model::Result r = batch(begin, i); !r.ok()) return r;
            enc.release();
        }
        model::ImageEncoding first, second;
        const model::Result paired = encode_large_image_pair(files[i], files[i + 1], patches[i], patches[i + 1], first, second);
        if (paired.status == model::Status::NotImplemented) return batch(i, files.size());
        if (!paired.ok()) { end_drafter_swap(); return paired; }   // no images_done will come for this pair
        if (!done(i, std::move(first)) || !done(i + 1, std::move(second))) {
            end_drafter_swap();
            return {model::Status::Error, "museglimmer: a picture's rows could not be written"};
        }
        begin = i + 2;
    }
    return batch(begin, files.size());
}

// A video as MuseGlimmerVideoProcessor reads it: frames sampled at `fps` (at most max_frames, an even count), each resized
// to the video plan as it is decoded, each pair encoded as one group; a group's time is its first frame's.
model::Result Session::encode_video(const std::string& path, double fps, int max_frames,
                                    const std::function<bool(const std::vector<float>& rows, int n)>& group, int& groups,
                                    model::ImageGrid& grid, std::vector<double>& times) {
    if (model::Result r = lend_encoder(); !r.ok()) return r;
    vision::ImageEncoder& enc = m_.encoder();
    const vision::Geometry& vg = enc.geometry();
    basalt::vision::VideoOptions vo;
    const int most = std::min(max_frames, vg.video_max_frames);
    const double rate = vision::sample_rate(fps, vg);
    const int cell = vg.video_cell();
    vo.sample = [&](int64_t total, double src_fps) { return vision::sample_frames(total, src_fps, rate, most); };
    vo.canvas = [&](int w, int h) {
        const vision::ImagePlan p = vision::plan_video(w, h, vg);
        return basalt::vision::Size{p.w(cell), p.h(cell)};
    };
    vo.resize = [](basalt::vision::Image f, basalt::vision::Size to) {
        vision::Rgb r = vision::resize_lanczos({f.w, f.h, std::move(f.rgb)}, to.w, to.h, vision::Lanczos::Pillow);
        return basalt::vision::Image{r.w, r.h, std::move(r.px)};
    };
    vo.max_held_pixels = 1ll << 30;   // twice what 600 frames of the plan's largest size hold
    basalt::vision::Video v;
    std::string err;
    if (!basalt::vision::read_video(path, vo, v, err)) {
        end_drafter_swap();
        return {model::Status::Error, "museglimmer: " + err};
    }
    const int n = (int) v.indices.size();
    int per = 0;
    if (!enc.encode_frames(v.frames, n, v.canvas.w, v.canvas.h, group, per, err)) {
        end_drafter_swap();
        return {model::Status::Error, "museglimmer: " + err};
    }
    groups = (n + 1) / 2;
    grid = {v.canvas.w / cell, v.canvas.h / cell};
    times.clear();
    for (int g = 0; g < groups; ++g) times.push_back((double) v.indices[(size_t) (2 * g)] / (v.fps > 0 ? v.fps : 24.0));
    return {};
}

void Session::images_done() { end_drafter_swap(); }

model::Result Session::prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid,
                                          const model::PrefillCallbacks&) {
    if (stale_ && pos > 0) return stale();
    keep_before(pos);
    if (n_rows < 1) return {model::Status::Error, "museglimmer: a picture of no rows"};
    if (pos + n_rows > m_.context()) return {model::Status::Refused, "museglimmer: the prompt runs past the context"};
    if (model::Result b = kv_back(pos + n_rows); !b.ok()) return b;
    end_drafter_swap();   // the prompt path's buffers back (and the drafter, if swapped), should a request read rows without images_done
    mirrored_ = std::min<int64_t>(mirrored_, pos);
    hist_.resize((size_t) std::min<int64_t>(pos, (int64_t) hist_.size()));
    stale_ = true;   // until the rows are in
    if (ds_) ds_->rewind(pos);   // discard the previous offer but keep live rows before the picture
    std::string err;
    const int E = g_.n_embd;
    const int grid = prompt_grid(m_.flags().prompt_cache_every, g_.chunk);
    for (int t0 = 0; t0 < n_rows;) {   // pieces of the canonical grid, as prefill_chunk reads a prompt
        const int64_t at = pos + t0;
        const int n = (int) std::min<int64_t>(n_rows - t0, (at / grid + 1) * grid - at);
        try {
            if (m_.cut().split()) split_prompt(nullptr, rows + (size_t) t0 * E, n, at, true, false);
            else sh_->prompt.picture(rows + (size_t) t0 * E, n, at, caches_, stream_, -1, adapter_);
            if (ds_) sh_->prompt.draft_commit(*ds_, n, at, stream_);
        } catch (const std::exception& e) {
            drain_split_prompt_error(e.what());
            return {model::Status::Error, std::string("museglimmer: the picture: ") + e.what()};
        }
        if (!check(err)) return {model::Status::Error, "museglimmer: " + err};
        hist_.insert(hist_.end(), (size_t) n, g_.image_token);
        t0 += n;
    }
    head_rows_ = 0;   // no logits for these rows
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "museglimmer: the picture failed"};
    stale_ = false;
    return {};
}

}  // namespace basalt::models::museglimmer
