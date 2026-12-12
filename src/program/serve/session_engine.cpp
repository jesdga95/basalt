// src/program/serve/session_engine.cpp - the shared server over a model's ModelSession: one token per window.
#include "basalt/core/gpu_mem_info.hpp"
#include "session_engine.hpp"

#include "batch_plan.hpp"
#include "media_cache.hpp"
#include "prompt_parts.hpp"
#include "prompt_window.hpp"
#include "decode_loop.hpp"
#include "basalt_version.h"
#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/core/trace.hpp"
#include "basalt/model/batch_driver.hpp"
#include "basalt/program/community_row.hpp"
#include "basalt/program/model_registry.hpp"
#include "basalt/program/conv_cache.hpp"
#include "basalt/protocol.hpp"
#include "basalt/spec/draft_policy.hpp"
#include "basalt/vision/ffmpeg_api.hpp"
#include "basalt/vision/video.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <iterator>
#include <limits>
#include <sstream>
#include <thread>

namespace basalt::program::serve {

namespace {

constexpr int32_t kEmbeddingsMagic = 0x31455653;

class SessionRuntime;

/// A picture's (or a video group's) embedding rows, placed at prompt position `at`, and its grid.
struct Block {
    int64_t at = 0;
    std::shared_ptr<const std::vector<float>> rows;
    uint64_t hash = 0;
    int n_rows = 0;
    basalt::model::ImageGrid grid;
};

class SessionRuntime final : public Runtime {
public:
    SessionRuntime(CommonOptions& options, basalt::core::ModelFile& file, std::string& error, basalt::model::Started& started)
        : Runtime(options, file, error, started.model->desc().n_vocab, vocab_), model_(*started.model),
          sessions_(std::move(started.sessions)) {}

    /// Joins the split-pipeline worker before any member is destroyed. Its stage 1 runs against the raw
    /// ModelSession* of sessions_ (make_job captures slot_session's pointers at launch), and every exit
    /// from execute() — run_requests' error return, an unwinding exception — destroys the members before
    /// ~Runtime's own stop_split_pipeline would join it: a use-after-free window on the error path.
    ~SessionRuntime() override { stop_split_pipeline(); }

    int init_before_input() override {
        if (sessions_.size() != (size_t) std::max(o.batch, 1)) {   // the start makes one per slot
            basalt::log::error("basalt serve", "the model has %zu sessions for %d slots", sessions_.size(), std::max(o.batch, 1));
            return 1;
        }
        // one policy for the solo windows and one for the batch windows, whose rounds cost differently; --reproducible
        // prices the windows by the prior shape alone, so the picks follow the drafts' outcomes
        const double off_card = session().off_card_expert_share();
        policy.emplace(session().max_window(), 0.03, session().timed_windows() && !o.reproducible, off_card);
        bpolicy.emplace(session().max_window(), 0.03, session().timed_windows() && !o.reproducible, off_card);
        if (lookup_on()) sfx.emplace(std::max(1, o.suffix_draft), 64, (size_t) o.max_context + 4096);
        if (o.batch > 0) {
            bs.resize((size_t) o.batch);
            slot_sampling.resize((size_t) o.batch);
        }
        conversations.emplace((size_t) o.conversation_cache_mib << 20, (size_t) o.conversation_cache_slots,
                              o.conversation_cache_eviction == CommonOptions::ConversationEviction::Value);
        if (o.conversation_cache_mib > 0 && o.conversation_cache_eviction == CommonOptions::ConversationEviction::Value)
            basalt::log::info("basalt serve", "conversation cache: value eviction, the least expected prefill saved per MiB leaves first");
        // Parked conversations are the one host region here nothing else pins, so left alone the OS compresses them
        // and every restore is paid for in major faults.
        conversations->enable_default_lock();
        if (o.conversation_cache_disk_mib > 0) {
            const auto t0 = Clock::now();
            std::string text = "basalt conversation state " + model_.desc().arch + " vision_in_engine " + (o.vision_in_engine ? "1" : "0");
            if (const std::string rope = basalt::model::rope_flag_words(o.rope); !rope.empty()) text += " " + rope;
            const uint64_t identity = basalt::core::conversation_store_hash_file(
                o.model, basalt::core::conversation_store_hash(text.data(), text.size(), 1));
            std::string de;
            disk.set_row_cells(session().disk_row_cells());
            if (o.prompt_cache <= 0) {
                basalt::log::warn("basalt serve", "conversation cache on disk off: --prompt-cache 0");
            } else if (!disk.open(o.conversation_cache_dir, identity, (uint64_t) o.conversation_cache_disk_mib << 20, de)) {
                basalt::log::warn("basalt serve", "conversation cache on disk off: %s", de.c_str());
            } else {
                conversations->set_spill(true);
                const auto st = disk.stats();
                basalt::log::info("basalt serve", "conversation cache on disk: %s, %zu conversations of this model "
                                  "(%.2f GiB), budget %lld MiB, at most %lld MiB of RAM on their way to it, indexed in "
                                  "%.0f ms", o.conversation_cache_dir.c_str(), st.files, (double) st.bytes / 1073741824.0,
                                  (long long) o.conversation_cache_disk_mib, (long long) o.conversation_cache_disk_queue_mib,
                                  std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
            }
        }
        if (o.grammar) {   // the token texts the grammar walks, read from the pack's tokenizer files
            std::vector<uint8_t> vj, tj;
            std::string gerr;
            basalt::program::grammar::PackVocab pv;
            std::vector<int32_t> ends(o.eos_ids.begin(), o.eos_ids.end());
            if (!basalt::core::read_range(model_file.range("tokenizer/vocab.json"), vj, gerr) ||
                !basalt::core::read_range(model_file.range("tokenizer/token_type.json"), tj, gerr) ||
                !basalt::program::grammar::vocab_from_pack(std::string_view((const char*) vj.data(), vj.size()),
                                                           std::string_view((const char*) tj.data(), tj.size()),
                                                           (size_t) n_vocab, ends, pv, gerr)) {
                basalt::log::error("basalt serve", "--grammar on: %s", gerr.c_str());
                return 2;
            }
            vocab_ = std::move(pv);
        }
        {
            auto sv = std::make_shared<basalt::program::ScriptVocab>();
            if (vocab_ && vocab_->vocab) {
                sv->build(*vocab_->vocab);
            } else {
                std::vector<uint8_t> vj, tj;
                std::string serr;
                std::vector<std::string> bytes;
                basalt::program::grammar::PackVocab markers;
                std::vector<int32_t> ends(o.eos_ids.begin(), o.eos_ids.end());
                if (basalt::core::read_range(model_file.range("tokenizer/vocab.json"), vj, serr) &&
                    basalt::core::read_range(model_file.range("tokenizer/token_type.json"), tj, serr) &&
                    basalt::program::grammar::decode_pack_bytes(std::string_view((const char*) vj.data(), vj.size()),
                                                                std::string_view((const char*) tj.data(), tj.size()),
                                                                (size_t) n_vocab, ends, bytes, markers, serr)) {
                    sv->build(bytes, ends);
                }
            }
            if (!sv->empty()) script_vocab = std::move(sv);
        }
        return 0;
    }
    // the pack's quantization label (the model registry's, from its tensor formats) and the PCI bus ids of the cards this engine computes on, primary first: what a
    // benchmark row records
    std::string identity_words() const {
        std::string ids;
        for (const basalt::model::GpuCards::Card& c : o.gpus.cards) {
            const int d = c.device;
            std::string bus;
            if (basalt::core::device_pci_bus_id(d, bus)) ids += (ids.empty() ? "" : ",") + bus;
        }
        const std::string quant = basalt::program::identify_pack(model_file).quant;
        return "quant=" + quant + " gpus=" + ids + " ";
    }
    int init_after_input() override {
        if (!reserve_checkpoints()) return 1;
        for (auto& s : sessions_)
            if (const basalt::model::Result r = s->prepare(); !r.ok()) {
                basalt::log::error("basalt serve", "%s", r.message.c_str());
                return 1;
            }
        note_free_vram();
        start_guard();
        // whether the in-engine encoder reads video: FFmpeg found, for a model that reads the shared patches
        if (o.vision_in_engine && sessions_[0]->reads_patches()) std::printf("%s\n", basalt::vision::video_line().c_str());
        std::printf("INFO %s%s\n", (identity_words() + sessions_[0]->info_words()).c_str(),
                    sessions_[0]->prefill_yieldable() ? " prefill_yield_media=1 media_cache=1" : " media_cache=1");
        kv_ceiling_note();
        std::printf("READY %lld stop\n", (long long) o.max_context);
        std::fflush(stdout);
        return 0;
    }
    void print_info() override {
        // continuous: the slots are state slots over a KV pool; every request runs in a slot, a lone one too (its window is
        // the solo window), so no request moves between the solo session and a slot
        const bool continuous = o.batch > 0 && !sessions_[0]->kv_pool_line().empty();
        const std::string slots = o.batch > 0 ? " batch_slots=" + std::to_string(o.batch) + " slot_cache=" +
                                                    std::to_string(o.prompt_cache > 0 ? 1 : 0) + " slot0_solo=1 solo_any_slot=1" +
                                                    (continuous ? " continuous=1" : "") + (slot_logit_bias() ? " slot_bias=1" : "")
                                              : std::string();
        std::printf("INFO logit_bias=%lld context=%lld spec=%d mtp_max=%d lookup=%d%s engine=" BASALT_VERSION "\n",
                    (long long) n_vocab, (long long) o.max_context, o.spec, o.mtp_max_t, lookup_on() ? o.suffix_draft : 0,
                    slots.c_str());
    }
    bool prompt_window_ready() {
        if (halted() || !batch_on()) return false;
        std::lock_guard<std::mutex> lk(in_mu);
        return prompt_window_queue(in_lines, bs);
    }
    /// A window during a prompt read, beside a chunk or between two (prompt_read_queue).
    bool read_window_ready() {
        if (halted() || !batch_on()) return false;
        std::lock_guard<std::mutex> lk(in_mu);
        return prompt_read_queue(in_lines, bs);
    }
    bool next_batch_window() override;
    bool swap_out(int b);
    bool swap_in(int b);
    basalt::model::Result preempt_for(int b, int64_t positions, basalt::model::Result refused);
    void sched_note();
    int sched_running_ = -1, sched_swapped_ = -1;
    int64_t preempted_total_ = 0;
    bool swap_short_ = false;   // a preemption was refused for want of RAM, and said so
    bool slot_ready(int b) override { return (size_t) b >= pool_ready_.size() || pool_ready_[(size_t) b]; }
    basalt::model::ModelSession& slot_session(int b) override { return *sessions_[(size_t) b]; }
    // VRAM <mib>: the session leaves that much free from now on; VRAM alone: the start's reserve.  One reply line.
    bool vram_command(const std::string& cmd, std::string& e, bool, std::string* reply) override {
        char* end = nullptr;
        const long long reserve = cmd.size() > 4 ? std::strtoll(cmd.c_str() + 4, &end, 10) : -1;
        if (cmd.size() > 4 && (end == cmd.c_str() + 4 || reserve < 0)) { e = "expected: VRAM [reserve_mib]"; return false; }
        if (reserve >= 0) {
            const int floor = vram_floor_mib();
            if (reserve < floor) {
                e = "VRAM reserve is below " + std::to_string(floor) + " MiB";
                return false;
            }
            if ((uint64_t) reserve > (UINT64_MAX >> 20)) {
                e = "VRAM reserve is too large";
                return false;
            }
        }
        int64_t slots = 0;
        if (const basalt::model::Result r = session().set_vram_reserve(reserve, slots); !r.ok()) {
            e = r.message;
            return false;
        }
        return model_reply(reserve, slots, reply);
    }
    void sleep_command(bool down, std::string& e, std::string& reply) override {
        int64_t slots = -1;
        if (const basalt::model::Result r = session().set_low_memory(down, slots); !r.ok()) {
            e = r.message;
            return;
        }
        model_reply(-1, slots, &reply);
    }
    void between_requests(const std::string&) override {}
    Flow run_request() override;
    void enc_command(const std::string& cmd) override;
    MediaCache<Block> media_cache;
    // The conversations the engine holds go to the disk tier when no stored copy reaches them: the RAM tier's at exit,
    // the solo session's and every idle slot's.
    int64_t disk_min_tokens() const override { return sessions_[0]->disk_min_tokens(); }
    size_t spill_to_disk(bool at_exit, size_t limit) override {
        ckd_finish();   // a turn checkpoint's state may still be on its way to the host
        size_t written = 0;
        if (at_exit)
            while (conversations->size() > 0) {
                basalt::core::SavedConversation s = conversations->take(conversations->size() - 1);
                if (disk_has(s.live.ids, s.live.imgs, s.checkpoints, s.cvec)) continue;
                disk.flush();   // each alone in the writer's queue, so none is lost to the ones ahead of it
                if (disk.put(std::move(s), disk_queue_cap())) ++written;
            }
        const uint64_t floor = std::max<uint64_t>((uint64_t) o.conversation_cache_min_free_mib << 20, disk_floor);
        const auto spill = [&](const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs, const std::vector<ConvCheckpoint>& cks, bool cvec) {
            if (at_exit) disk.flush();   // one image in RAM at a time
            const int64_t positions = (int64_t) ids.size();
            const uint64_t snapshot = session().running_bytes() + session().cells_bytes(positions);
            // RAM does not admit the image: written from the session, with no image of it in RAM; the writer's queue
            // holds none of it, so its cap does not apply (write_streamed asks the disk tier whether it takes it)
            if (session().streams_cells() && !capture_admit(snapshot, floor)) {
                const auto t0 = Clock::now();
                std::string se;
                if (!write_streamed(ids, imgs, cks, cvec, std::max<uint64_t>(guard_floor, basalt::platform::ram_reserve()), "disk write", se)) return;
                // between requests the caller goes on while one was written: only what it will not find to write again
                if (at_exit || disk_has(ids, imgs, cks, cvec)) ++written;
                if (!at_exit)
                    basalt::log::info("basalt serve", "conversation cache: %zu tokens to disk between requests "
                                      "(written from the session in %.0f ms)", ids.size(),
                                      std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
                return;
            }
            if (!disk.fits(snapshot, disk_queue_cap())) return;   // no copy the writer drops
            if (!disk.takes(snapshot, disk_queue_cap())) return;   // nor one its queue refuses now (the next idle spell asks again)
            if (!admit_parking(snapshot, floor, "disk write", ids.size(), snapshot)) return;
            basalt::core::SavedConversation image;
            std::string se;
            if (!capture(image, ids, imgs, cks, cvec, se)) {
                basalt::log::warn("basalt serve", "conversation cache: not written to disk (%s)", se.c_str());
                return;
            }
            if (disk.put(std::move(image), disk_queue_cap())) ++written;
        };
        const int active = active_;
        const bool slot0_cached = o.batch > 0 && !bs.empty() && bs[0].cached;
        if (live_ok && !live.empty() && !slot0_cached && !disk_has(live, live_imgs, checks, cvec_cached)) {
            set_active(0);
            spill(live, live_imgs, checks, cvec_cached);
        }
        for (int b = 0; b < (int) bs.size() && written < limit; ++b) {
            BSlot& sl = bs[(size_t) b];
            if (!sl.cached || sl.active || sl.partial || disk_has(sl.ids, sl.imgs, sl.checks, sl.cvec)) continue;
            set_active(b);
            spill(sl.ids, sl.imgs, sl.checks, sl.cvec);
        }
        set_active(active);
        if (at_exit) disk.flush();
        // the disk tier's figures leave the engine on report_conversations()'s line and nowhere else: a conversation
        // this wrote from the session is otherwise counted in the store and absent from every figure outside it.
        if (written > 0) report_conversations();
        return written;
    }

    // Idle sessions holding elastic KV past their start base, oldest-idle first (batch slot >= 0, or -1 for solo).
    std::vector<std::pair<double, int>> idle_slots(int exclude_session, bool any) const {
        std::vector<std::pair<double, int>> idle;
        const double now = busy_now();
        auto holds = [&](int idx, double since) {
            return idx != exclude_session && (any || now - since >= kParkAfterBusy) &&
                   sessions_[(size_t) idx]->kv_above_base();
        };
        const bool solo = solo_out != nullptr ? solo_out->live_ok && !solo_out->live.empty()
                                              : !solo_busy && live_ok && !live.empty();
        for (int b = 0; b < (int) bs.size(); ++b) {
            const BSlot& sl = bs[(size_t) b];
            if (b == 0 && slot0_solo() && !sl.cached && (solo || solo_busy)) continue;
            if (!sl.active && !sl.partial && b != park_keep && holds(b, sl.idle_busy))
                idle.emplace_back(sl.idle_busy, b);
        }
        if (solo && !(slot0_solo() && !bs.empty() && (bs[0].cached || bs[0].active || park_keep == 0)) &&
            holds(0, solo_idle_busy))
            idle.emplace_back(solo_idle_busy, -1);
        std::sort(idle.begin(), idle.end());
        return idle;
    }

    // Move an idle elastic-KV session's conversation out of VRAM (to RAM, or disk if already stored) and trim its KV to base.
    bool park_idle_slot(int b) {
        ckd_finish();
        const int idx = b >= 0 ? b : 0;
        const int prev_active = active_;
        struct RestoreActive {
            SessionRuntime* rt;
            int prev;
            ~RestoreActive() { rt->set_active(prev); }
        } guard{this, prev_active};
        set_active(idx);

        std::vector<int32_t>& ids = b >= 0 ? bs[(size_t) b].ids : solo_out != nullptr ? solo_out->live : live;
        std::vector<ImgKey>& imgs = b >= 0 ? bs[(size_t) b].imgs : solo_out != nullptr ? solo_out->live_imgs : live_imgs;
        std::vector<ConvCheckpoint>& cks = b >= 0 ? bs[(size_t) b].checks : solo_out != nullptr ? solo_out->checks : checks;
        const bool cvec = b >= 0 ? bs[(size_t) b].cvec : solo_out != nullptr ? solo_out->cvec : cvec_cached;
        const std::string who = b >= 0 ? "slot " + std::to_string(b) : std::string("the solo session");
        const auto t0 = Clock::now();

        const bool has_conv = b >= 0 ? (bs[(size_t) b].cached && !ids.empty()) : !ids.empty();
        const int64_t positions = has_conv ? (int64_t) ids.size() : 0;
        const size_t warm_credit = has_conv ? park_warm_credit(positions, active_slot()) : 0;
        const size_t cell_est = has_conv ? (session().running_bytes() + session().cells_bytes(positions) +
                                ids.size() * sizeof(int32_t) + imgs.size() * sizeof(ImgKey)) : 0;
        const uint64_t floor = std::max({(uint64_t) o.conversation_cache_min_free_mib << 20,
                                         disk.enabled() ? disk_floor : 0, basalt::platform::ram_reserve()});
        const bool keep = has_conv && (o.conversation_cache_min_tokens <= 0 || positions >= o.conversation_cache_min_tokens);
        bool to_ram = keep && conversations->enabled() && capture_admit(
            cell_est - std::min(cell_est, warm_credit) + park_prefault_inflight_bytes(), floor);
        if (keep && conversations->enabled() && !to_ram) {
            shed_park_pool();
            to_ram = capture_admit_shedding(cell_est + park_prefault_inflight_bytes(), floor);
        }
        double& noted = b >= 0 ? bs[(size_t) b].park_noted : solo_park_noted;
        const double since = b >= 0 ? bs[(size_t) b].idle_busy : solo_idle_busy;
        bool on_disk = keep && !to_ram && disk.enabled() && positions >= disk_min_floor() &&
                       disk_has(ids, imgs, cks, cvec);
        // RAM does not admit its image: the disk tier takes it from the session
        bool written = false;
        size_t written_bytes = 0;
        // Why the disk tier was never asked for it. Said with the RAM figure: without it a conversation that stayed
        // because its model copies its cells, or one under the tier's token floor, reads as a shortage of RAM.
        std::string why_disk;
        if (keep && !to_ram && !on_disk) {
            if (!disk.enabled()) why_disk = "there is no disk tier";
            else if (positions < disk_min_floor()) why_disk = "its conversation is below the disk tier's token floor";
            else if (!session().streams_cells())
                why_disk = "this model copies its cells rather than writing them a piece at a time";
        }
        if (keep && !to_ram && !on_disk && disk.enabled() && positions >= disk_min_floor() && session().streams_cells()) {
            std::string se;
            written_bytes = least_written(positions);
            written = write_streamed(ids, imgs, cks, cvec, std::max<uint64_t>(guard_floor, basalt::platform::ram_reserve()), "disk write", se,
                                     noted != since);
            on_disk = written;
            if (!written && why_disk.empty()) why_disk = se.empty() ? "the disk tier would not take it" : se;
        }
        if (!to_ram && !on_disk && keep) {
            if (noted != since) {
                if (why_disk.empty())
                    basalt::log::info("basalt serve", "%s's idle conversation stays in VRAM: %zu MiB do not fit in RAM above "
                                      "the %llu MiB floor", who.c_str(), cell_est >> 20, (unsigned long long) (floor >> 20));
                else
                    basalt::log::info("basalt serve", "%s's idle conversation stays in VRAM: %zu MiB do not fit in RAM above "
                                      "the %llu MiB floor, and the disk tier does not keep it: %s", who.c_str(),
                                      cell_est >> 20, (unsigned long long) (floor >> 20), why_disk.c_str());
            }
            noted = since;
            return false;
        }

        size_t bytes = 0;
        if (to_ram) {
            try {
                basalt::core::SavedConversation image;
                const std::vector<ConvCheckpoint> none;
                std::string se;
                if (!capture(image, ids, imgs, none, cvec, se)) {
                    basalt::log::warn("basalt serve", "%s's idle conversation stays in VRAM (%s)", who.c_str(), se.c_str());
                    return false;
                }
                if (!basalt::core::conversation_memory_admit(basalt::core::conversation_available_memory(), 0, floor)) {
                    basalt::log::info("basalt serve", "%s's idle conversation stays in VRAM: RAM below the %llu MiB floor "
                                      "after its capture", who.c_str(), (unsigned long long) (floor >> 20));
                    return false;
                }
                image.checkpoints = std::move(cks);
                if (b == 0 && slot0_solo() && solo_cvec() == cvec) {
                    merge_prefix_checkpoints(
                        solo_checks(), image.checkpoints, ids, imgs,
                        [this](const std::vector<ImgKey>& m, int64_t l) { return imgs_below(m, l); },
                        [](const int32_t* a, size_t n_ids, const int32_t* d) {
                            return basalt::core::conversation_ids_equal(a, n_ids, d);
                        });
                }
                bytes = image.bytes();
                conversations->put_slot(std::move(image), std::max<size_t>(bs.size(), 1));
                for (auto& sc : conversations->take_spilled())
                    if (!disk_has(sc.live.ids, sc.live.imgs, sc.checkpoints, sc.cvec)) disk.put(std::move(sc), disk_queue_cap());
            } catch (const std::bad_alloc&) {
                basalt::log::warn("basalt serve", "%s's idle conversation stays in VRAM: allocation failed", who.c_str());
                return false;
            }
        }

        if (b >= 0) bs[(size_t) b].cached = false;
        else if (solo_out != nullptr) solo_out->live_ok = false;
        else live_ok = false;
        ids.clear();
        imgs.clear();
        cks.clear();
        if (b == 0 && slot0_solo()) clear_solo_book();

        const int64_t freed = session().trim_kv(0);
        char where[96];
        if (!has_conv) std::snprintf(where, sizeof where, "uncached");
        else if (to_ram) std::snprintf(where, sizeof where, "to RAM (%.0f MiB, %llu MiB of the tier page-locked)",
                                       (double) bytes / 1048576.0, (unsigned long long) (conversations->locked_bytes() >> 20));
        else if (written) std::snprintf(where, sizeof where, "to disk from the session (%.0f MiB)", (double) written_bytes / 1048576.0);
        else if (on_disk) std::snprintf(where, sizeof where, "kept on disk only");
        else std::snprintf(where, sizeof where, "dropped, below the %d token minimum", o.conversation_cache_min_tokens);
        basalt::log::info("basalt serve", "%s's idle conversation, %lld tokens, %s in %.0f ms: %lld KV cells back",
                          who.c_str(), (long long) positions, where,
                          std::chrono::duration<double, std::milli>(Clock::now() - t0).count(), (long long) freed);
        if (to_ram || written) report_conversations();   // the tier's figures leave the engine only on this line
        return freed > 0;
    }

    void park_idle_for(int exclude_session, int64_t kv_need) {
        if (kv_need <= 0) return;
        while (true) {
            const int64_t ceil = sessions_[(size_t) exclude_session]->kv_ceiling();
            if (ceil < 0 || kv_need <= ceil) break;
            // no grace here: this runs only once the ceiling is already short of what the request needs, so an idle conversation
            // goes rather than the request being refused; the cells it frees cannot come from anywhere else
            const auto cand = idle_slots(exclude_session, /*any=*/true);
            bool parked = false;
            for (const auto& it : cand) {
                if (park_idle_slot(it.second)) {
                    kv_ceiling_note();
                    parked = true;
                    break;
                }
            }
            if (!parked) break;
        }
    }

    bool park_idle_engine(std::string&) override {
        const auto cand = idle_slots(-1, /*any=*/false);
        if (cand.empty()) return false;
        const auto slots_now = [&]() -> int64_t {
            const auto cards = sessions_[0]->experts_by_card();
            return cards.empty() ? -1 : cards[0].slots;
        };
        const int64_t before = slots_now();
        for (const auto& it : cand) {
            if (park_idle_slot(it.second)) {
                const int64_t after = slots_now();
                if (before >= 0 && after >= 0)
                    basalt::log::info("basalt serve", "idle: the expert cache %lld -> %lld slots",
                                      (long long) before, (long long) after);
                kv_ceiling_note();
                return true;
            }
        }
        return false;
    }
    // a model with an elastic KV: its ceiling as an INFO line whenever it moves (the server reports it in /v1/status)
    int64_t kv_ceiling_sent_ = -1;
    void kv_ceiling_note() override {
        const int64_t n = sessions_[0]->kv_ceiling();
        if (n < 0 || n == kv_ceiling_sent_) return;
        kv_ceiling_sent_ = n;
        std::printf("INFO elastic_kv_ceiling=%lld\n", (long long) n);
        std::fflush(stdout);
    }
    bool slot_logit_bias() override { return sessions_[0]->slot_logit_bias(); }
    LookupCounts lookup_counts() override {
        const basalt::model::ModelSession::ExpertCounts c = sessions_[0]->expert_counts();
        return {c.hits, c.lookups, c.offloaded, c.files};
    }
    bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override {
        return sessions_[0]->expert_map(total, homes, routed);
    }
    bool weight_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override {
        return sessions_[0]->weight_map(total, homes, routed);
    }
    std::vector<CardFacts> card_facts() override {
        std::vector<CardFacts> out;
        for (const basalt::model::ModelSession::CardExperts& c : sessions_[0]->experts_by_card())
            out.push_back({c.device, c.slots, 0.0, c.bytes, out.empty() ? -1 : 0});
        // every session's KV is on the main card; a second card holds experts only
        int64_t kv = 0;
        for (const auto& s : sessions_) kv = kv < 0 || s->kv_bytes() < 0 ? -1 : kv + s->kv_bytes();
        if (!out.empty()) out[0].kv_bytes = kv;
        return out;
    }
    /// The session's conversation as an image: its running state and its positional state by layer.
    bool capture(basalt::core::SavedConversation& image, const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs,
                 const std::vector<ConvCheckpoint>& cks, bool cvec, std::string& e,
                 basalt::core::ConversationSegmentPool* pool = nullptr, bool reuse_restored = false) {
        const int64_t positions = (int64_t) ids.size();
        const bool retained = reuse_restored && conversations->peek_reuse(&session()) != nullptr;
        // A retained capture admits its growth peak; warm credit only funds fresh captures.
        const bool warm = o.conversation_cache_prefault_mib > 0 && pool == nullptr && !retained;
        if (warm) {
            finish_park_prefault(true);
            pool = &conversations->segment_pool();
        }
        struct ClearWarm {
            basalt::core::ConversationSegmentPool* pool;
            ~ClearWarm() { if (pool) pool->clear(false); }
        } clear_warm{warm ? pool : nullptr};
        const size_t warm_before = warm ? pool->bytes() : 0;
        image.live.ids = ids;
        image.live.imgs = imgs;
        state_refused = false;
        basalt::model::Result r = save_running_now(image.live.state_a, positions);
        if (!r.ok()) state_refused = true;   // a model that keeps no running state, or none at this position
        if (r.ok()) {
            // Only callers admitting the retained buffers' allocation peak may reuse them.
            auto reuse = conversations->take_reuse(&session());
            if (!reuse_restored) reuse = {};
            size_t reused = 0;
            r = pool ? session().save_park_cells(image.kv, positions, pool)
                     : reuse_restored ? session().save_reusing_cells(image.kv, positions, reuse, &reused)
                                      : session().save_cells(image.kv, positions);
            if (r.ok() && reused) {
                size_t payload = 0;
                for (const auto& layer : image.kv)
                    payload += layer.k.size() + layer.v.size() + layer.k_scale.size() + layer.v_scale.size() + layer.pooled.size();
                basalt::log::info("basalt serve", "park KV: retained_bytes=%zu copied_bytes=%zu unchanged_tokens=%lld",
                                  reused, payload - reused, (long long) reuse.unchanged_tokens);
            }
        }
        if (!r.ok() && r.status == basalt::model::Status::NotImplemented) state_refused = true;
        if (!r.ok()) { e = r.message; return false; }
        if (warm) {
            const size_t reused = warm_before - pool->bytes();
            basalt::log::info("basalt serve", "park KV: reused %zu KiB warm allocations", reused >> 10);
        }
        image.checkpoints = cks;
        image.cvec = cvec;
        return true;
    }
    /// The session's conversation written to the disk tier from where it is, a write buffer at a time: its running state
    /// copied out, its cells read from the session's buffers (ModelSession::cells_source), no image of it in RAM.  The
    /// request waits for the write, whose progress is its heartbeat.  With `failed` the batch slots decode beside it
    /// (write_beside) when they can; `failed` then tells a failed window, which ends the request.  True when the disk
    /// tier holds it afterwards.
    bool write_from_session(const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs,
                            const std::vector<ConvCheckpoint>& cks, bool cvec, std::string& e, bool* failed = nullptr) {
        const int64_t positions = (int64_t) ids.size();
        basalt::core::SavedConversation head;   // the running state: the tokens and checkpoints are read where they are
        head.cvec = cvec;
        try {
            if (const basalt::model::Result r = save_running_now(head.live.state_a, positions); !r.ok()) {
                e = r.message;
                return false;
            }
            basalt::core::ConversationSource src = basalt::core::conversation_image_source(head);
            src.ids = &ids;
            src.imgs = &imgs;
            for (const ConvCheckpoint& c : cks) src.checkpoints.push_back(&c);
            if (const basalt::model::Result r = session().cells_source(src.kv, positions); !r.ok()) {
                e = r.message;
                return false;
            }
            if (failed != nullptr && writes_beside(src)) return write_beside(src, e, *failed);
            return disk.write(src, e, [] { basalt::core::progress_beat(); });
        } catch (const std::bad_alloc&) {
            e = "allocation failed";
            return false;
        }
    }
    /// Whether the batch slots can decode beside a write of the active session's `src`: some run, none of them is that
    /// session, and no layer of it reads a buffer their windows write.
    bool writes_beside(const basalt::core::ConversationSource& src) const {
        if (!batch_running() || ((size_t) active_ < bs.size() && bs[(size_t) active_].active)) return false;
        for (const basalt::core::ConversationKvSource& k : src.kv)
            if (k.shared) {
                basalt::log::info("basalt serve", "conversation cache: the slots wait for a write from the session "
                                  "(a layer of it is read where their windows write)");
                return false;
            }
        return true;
    }
    /// Writing between the slots' windows (write_beside): the most the write goes on before they run.
    static constexpr std::chrono::milliseconds kBesideWriteGap{100};
    static constexpr const char* kBesideFailed = "a batch window beside a disk-tier write failed";
    /// disk.write of `src` with the batch slots' windows between its pieces, as between a prompt's chunks
    /// (prompt_decode_windows, after each kBesideWriteGap of writing), and while it waits for the writer thread as often
    /// as the store calls back: a write of gigabytes holds them back a piece at a time instead of for its whole length.
    /// The windows run the other sessions and leave this one's buffers alone; no idle conversation leaves VRAM in them
    /// (pool_idle), whose park would wait for this write.  `failed`: a window failed, which ends the write.
    bool write_beside(basalt::core::ConversationSource& src, std::string& e, bool& failed) {
        failed = false;
        auto seg = Clock::now();
        int64_t windows = 0;
        double window_ms = 0;
        const auto tick = [&] {
            basalt::core::progress_beat();
            if (failed || Clock::now() - seg < kBesideWriteGap) return;
            const auto t0 = Clock::now();
            try {   // (the store takes an allocation failure for its own write's: one in a window ends the request)
                failed = !prompt_decode_windows(seg, [&] { return read_window_ready(); }, [&] {
                    ++windows;
                    return next_batch_window();
                });
            } catch (const std::bad_alloc&) {
                failed = true;
            }
            window_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            seg = Clock::now();
        };
        const auto stop = [&failed](basalt::core::ConversationBytes& b) {   // a window that failed ends the write
            if (b.read)
                b.read = [r = std::move(b.read), &failed](uint64_t o, uint8_t* d, uint64_t n) { return !failed && r(o, d, n); };
            if (b.view)
                b.view = [v = std::move(b.view), &failed](uint64_t o, uint64_t n) -> const uint8_t* {
                    return failed ? nullptr : v(o, n);
                };
        };
        for (auto& b : src.live) stop(b);
        for (auto& k : src.kv)
            for (auto& b : k.parts) stop(b);
        const bool ok = disk.write(src, e, tick);
        if (windows > 0)
            basalt::log::info("basalt batch", "%lld windows (%.0f ms) beside a disk-tier write of %.2f GB", (long long) windows,
                              window_ms, (double) src.bytes() / 1e9);
        if (failed) e = kBesideFailed;
        return ok && !failed;
    }
    /// The least such a write puts on disk, for the disk tier's checks before anything makes room for it: the running
    /// state and the cells, the checkpoints' states counted out (the store keeps only some of them).
    size_t least_written(int64_t positions) { return session().running_bytes() + session().cells_bytes(positions); }
    /// write_from_session after what decides before anything makes room for it: a write the disk tier refuses at once
    /// is not begun, and RAM for it is made as for any step of the disk tier (admit_streamed).  `what` names the step
    /// in the log; `say`: whether a refusal or a failure is said (an idle conversation is asked again and again).
    /// Refused without a word while a write from a session is going on (a window beside it asks): the disk tier takes
    /// one at a time, and making room would wait for that one.  `failed` as write_from_session's.
    bool write_streamed(const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs,
                        const std::vector<ConvCheckpoint>& cks, bool cvec, uint64_t floor, const char* what, std::string& e,
                        bool say = true, bool* failed = nullptr) {
        if (disk.writing_here()) {
            e = "a write from a session is going on";
            return false;
        }
        const size_t least = least_written((int64_t) ids.size());
        if (!disk.may_take(least)) {
            if (say)
                basalt::log::info("basalt serve", "conversation cache: %zu tokens not written to disk (%zu MiB do not fit "
                                  "the disk tier)", ids.size(), least >> 20);
            return false;
        }
        // the write's buffers and the running state, which is copied out first
        const uint64_t need = basalt::core::ConversationStore::write_bytes(ids.size()) + session().running_bytes();
        basalt::core::Admission why;
        if (!admit_streamed(need, floor, &why)) {
            if (say) refuse_parking(why, what, ids.size(), need);
            return false;
        }
        parking_admitted();
        if (!write_from_session(ids, imgs, cks, cvec, e, failed)) {
            if (say && !(failed && *failed)) basalt::log::warn("basalt serve", "conversation cache: not written to disk (%s)", e.c_str());
            return false;
        }
        return true;
    }
    // The outgoing conversation leaves the session for the RAM tier, or the disk tier when there is no RAM tier or
    // no room in it.  One written from the session has the batch slots decode beside it (write_beside).
    bool park_current(size_t held, int64_t kept) override {
        ckd_finish();   // a turn checkpoint's state may still be on its way to the host
        if (!live_ok || live.empty()) return true;
        if (o.conversation_cache_min_tokens > 0 && (int64_t) live.size() < o.conversation_cache_min_tokens) return true;
        if (basalt::core::conversation_keeps_latest_turn(checks, kept)) return true;
        const bool ram_on = conversations->enabled();
        if (!ram_on && !disk.enabled()) return park_untiered();
        const auto t0 = ram_on ? Clock::now() : Clock::time_point{};
        if (ram_on) {
            const auto cover = conversations->covers_park(live, live_imgs, checks, cvec_cached);
            const size_t dropped = cover
                ? conversations->refresh_park(*cover, live, live_imgs, checks, cvec_cached)
                : conversations->drop_superseded(live, live_imgs, checks, cvec_cached);
            if (dropped)
                basalt::log::info("basalt serve", "conversation cache: dropped %zu superseded cop%s of this "
                                  "conversation; parked=%zu", dropped, dropped == 1 ? "y" : "ies", conversations->size());
            if (cover) {
                if (dropped) report_conversations();
                return true;
            }
        }
        const bool disk_wants = disk.enabled() && !disk_has(live, live_imgs, checks, cvec_cached);
        bool to_disk = !ram_on;
        if (to_disk && !disk_wants) return true;
        const int64_t positions = (int64_t) live.size();
        size_t warm_credit = park_warm_credit(positions, active_slot());
        if (conversations->peek_reuse(&session())) {
            // Restored buffers save D2H copies. Do not credit warm segments they will not consume.
            shed_park_pool();
            warm_credit = 0;
        }
        size_t cell_peak = session().cells_capture_bytes(positions, conversations->peek_reuse(&session()));
        if (cell_peak == SIZE_MAX) {
            (void) conversations->take_reuse(&session());
            cell_peak = session().cells_bytes(positions);
        }
        size_t estimate = session().running_bytes() + cell_peak +
                          live.size() * sizeof(int32_t) + live_imgs.size() * sizeof(ImgKey);
        for (const ConvCheckpoint& c : checks) estimate += c.bytes();
        size_t warm_extra = o.conversation_cache_prefault_mib > 0
            ? conversations->prefault_bytes() - warm_credit : 0;
        // Discard the optional reserve before it could displace a useful park.
        if (warm_extra && estimate > conversations->prefault_room() + warm_credit) {
            shed_park_pool();
            warm_credit = 0;
        }
        const uint64_t floor = std::max<uint64_t>((uint64_t) o.conversation_cache_min_free_mib << 20, disk.enabled() ? disk_floor : 0);
        // what the disk tier needs held in RAM is only until the writer has it, so it asks the RAM guard's floor, not the
        // RAM tier's
        const uint64_t guard = std::max<uint64_t>(guard_floor, basalt::platform::ram_reserve());
        // RAM does not admit the whole image: what the disk tier takes is written from the session instead, before the
        // RAM tier makes room for an image that will not come
        if (disk_wants && session().streams_cells() && !capture_admit(estimate, floor)) {
            const auto t0 = Clock::now();
            std::string se;
            bool failed = false;
            const bool stored = write_streamed(live, live_imgs, checks, cvec_cached, guard, "parking", se, true, &failed);
            if (failed) {   // as a failed window beside a prompt read: the request ends
                err = se;
                return false;
            }
            basalt::log::info("basalt serve", "conversation cache: %s %zu tokens in %.1f ms; parked=%zu bytes=%zu "
                              "evictions=%zu (to disk, written from the session)", stored ? "parked" : "skipped",
                              live.size(), std::chrono::duration<double, std::milli>(Clock::now() - t0).count(),
                              conversations->size(), conversations->bytes(), conversations->evictions());
            report_conversations();
            return true;
        }
        const bool ram_room = !to_disk && conversations->make_room(estimate, held, warm_credit);
        if (!to_disk && !ram_room && disk_wants) to_disk = true;
        size_t disk_estimate = estimate + (o.conversation_cache_prefault_mib > 0
            ? conversations->segment_pool().bytes() - warm_credit : 0);
        if (to_disk && disk_estimate > estimate &&
            (!disk.fits(disk_estimate, disk_queue_cap()) || !disk.takes(disk_estimate, disk_queue_cap()))) {
            // Optional unused warm buffers must not prevent a useful disk capture.
            shed_park_pool();
            warm_credit = 0;
            disk_estimate = estimate;
        }
        if (to_disk && !disk.fits(disk_estimate, disk_queue_cap())) return true;   // no copy off the card that the writer drops
        if (to_disk && !disk.takes(disk_estimate, disk_queue_cap())) {
            basalt::log::warn("basalt serve", "conversation cache: the outgoing conversation of %zu tokens (%llu MiB) is "
                              "not written to disk: %llu MiB still wait for the writer, whose queue holds %lld MiB "
                              "(--conversation-cache-disk-queue-mib)", live.size(), (unsigned long long) (estimate >> 20),
                              (unsigned long long) (disk.queued_bytes() >> 20),
                              (long long) o.conversation_cache_disk_queue_mib);
            return true;
        }
        if (!to_disk && !ram_room) return true;
        // Try the RAM tier after dropping its optional reserve, then the disk tier's guard floor.
        auto capture_need = [&]() {
            return estimate - std::min(estimate, warm_credit) + park_prefault_inflight_bytes();
        };
        if (!capture_admit(capture_need(), to_disk ? guard : floor)) {
            shed_park_pool();
            warm_credit = 0;
        }
        const size_t need = capture_need();
        // RAM short for the RAM tier: the disk tier takes it, its image held only until the writer has it (pool_park)
        if (!to_disk && disk_wants && !capture_admit(need, floor) && disk.fits(estimate, disk_queue_cap()) &&
            disk.takes(estimate, disk_queue_cap()) && capture_admit(need, guard))
            to_disk = true;
        // The outgoing conversation arrives at a full RAM tier: shed the parked conversations that fit least before
        // refusing it. Without this the physical-RAM gate closes on every new park while every old one keeps its
        // space, and the request re-reads its whole prompt on the next turn (#1129, whose shed the shared park path
        // dropped). The disk tier, where it can take the image, was already preferred above.
        if (!admit_parking(need, to_disk ? guard : floor, "parking", live.size(), estimate, /*shed=*/!to_disk)) return true;
        basalt::core::SavedConversation image;
        if (!capture(image, live, live_imgs, checks, cvec_cached, err, nullptr, true)) {
            if (!state_refused) return false;
            // not a failure of the request: the conversation is read again if it comes back
            note_state_refused("parking a conversation", err);
            err.clear();
            return true;
        }
        if (to_disk) {
            (void) disk.put(std::move(image), disk_queue_cap());
        } else {
            const size_t bytes = image.bytes();
            if (conversations->put(std::move(image), held))
                basalt::log::info("basalt serve", "conversation cache: the outgoing conversation of %zu tokens went to RAM (%.0f MiB) in %.0f ms",
                                  live.size(), (double) bytes / 1048576.0,
                                  std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        }
        report_conversations();
        for (auto& s : conversations->take_spilled())
            if (!disk_has(s.live.ids, s.live.imgs, s.checkpoints, s.cvec)) disk.put(std::move(s), disk_queue_cap());
        return true;
    }
    // With neither tier on, a one-slot server keeps the outgoing conversation in RAM as pool_park keeps an idle slot's:
    // outside the RAM tier's budget, one at a time, while RAM stays above its floor. The turn after a request on another
    // prefix then resumes from it instead of reading it again.
    bool park_untiered() {
        if (bs.size() != 1) return true;
        const auto t0 = Clock::now();
        size_t full_segments = 0;
        const size_t cells = session().park_cells_bytes((int64_t) live.size(), full_segments);
        size_t est = session().running_bytes() + cells + live.size() * sizeof(int32_t) + live_imgs.size() * sizeof(ImgKey);
        for (const ConvCheckpoint& c : checks) est += c.bytes();
        est += park_prefault_inflight_bytes();   // cancellation can leave a segment in flight
        const uint64_t floor = untiered_park_floor();
        auto& pool = conversations->segment_pool();
        constexpr size_t segment = basalt::core::ConversationBuffer::segment_bytes;
        const size_t target = std::min(full_segments, est / segment);
        pool.trim(target, /*reclaim_heap=*/false);
        const bool dropped = conversations->drop_untiered_park(target * segment);
        if (dropped && !pool.bytes()) basalt::platform::release_free_heap();
        if ((!pool.bytes() || !capture_admit(est - pool.bytes(), floor)) && !capture_admit_shedding(est, floor)) {
            basalt::platform::release_free_heap();
            if (dropped) report_conversations();
            else report_park_pool();
            return true;
        }
        const size_t warm_bytes = pool.bytes();
        basalt::core::SavedConversation image;
        bool captured = false;
        try {
            captured = capture(image, live, live_imgs, checks, cvec_cached, err, warm_bytes ? &pool : nullptr);
        } catch (const std::bad_alloc&) {
            err = "out of memory";
        }
        const size_t reused = warm_bytes - pool.bytes();
        pool.clear(/*reclaim_heap=*/false);
        if (!captured) {
            image = {};
            basalt::platform::release_free_heap();
            note_state_refused("parking an untiered conversation", err);
            err.clear();
            if (dropped) report_conversations();
            else report_park_pool();
            return true;
        }
        image.recycle_segments = full_segments != 0;
        const size_t bytes = image.bytes();
        conversations->put_slot(std::move(image), bs.size());
        basalt::log::info("basalt serve", "conversation cache: the outgoing conversation of %zu tokens went to RAM (%.0f MiB) in %.0f ms",
                          live.size(), (double) bytes / 1048576.0, std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        if (reused) basalt::log::info("basalt serve", "park KV: reused %zu MiB", reused >> 20);
        report_conversations();
        return true;
    }
    // a checkpoint of slot `b`: its cells into this session, then its running state; a slot's own end is not copied
    bool copy_from_slot(int b, const ConvCheckpoint* at, std::string& e) override {
        if (at == nullptr) { e = "this model's slots copy only a checkpoint"; return false; }
        ckd_finish();
        const int64_t pos = (int64_t) at->ids.size();
        basalt::model::Result r = session().copy_cells_from(*sessions_[(size_t) b], pos);
        if (r.ok()) r = restore_running_from(at->state_a, pos);
        if (!r.ok()) { e = r.message; return false; }
        return true;
    }
    // slot 0 is the solo session, the only way a request reaches this with its state elsewhere
    bool copy_to_slot(int b, const std::vector<int32_t>&, std::string& e) override {
        if (b == 0) return true;
        e = "this model's slots copy no cells";
        return false;
    }
    bool slots_share_cells() const override { return false; }
    bool slots_copy_checkpoints() const override { return sessions_[0]->copies_cells(); }
    bool slot_copy_possible(int b, int64_t positions) override {
        return !bs[(size_t) b].swapped && session().can_copy_cells_from(*sessions_[(size_t) b], positions);
    }
    int64_t slot_context(int) const override { return o.max_context; }
    bool slot0_solo() const override { return o.batch > 0; }

    /// The running state at `to`, kept in the chain; the oldest goes first past --prompt-cache.
    bool checkpoint_at(int64_t to, ConvCheckpoint::Source source, const std::vector<int64_t>& prompt) {
        // a session with no running state (running_bytes() == 0, adapter.hpp) has nothing to checkpoint;
        // skip it the way reserve_checkpoints() already does, instead of failing the request with the
        // adapter's "this model keeps no checkpoint"
        if (o.prompt_cache <= 0 || to < 1 || session().running_bytes() == 0) return true;
        ckd_finish();   // the save before this one lands first; one that failed has left the chain
        if (touch_check(to, source)) return true;
        const std::vector<int32_t> ids(prompt.begin(), prompt.begin() + to);
        ConvCheckpoint c;
        if (!capture_check(session(), to, source, ids.data(), imgs_below(req_imgs, to), c)) {
            if (!state_refused) return false;
            note_state_refused("a prompt-cache checkpoint", err);
            err.clear();
            return true;
        }
        keep_check(std::move(c));
        return true;
    }

    /// The running state as it is now, into `to`: when this returns it has landed.
    basalt::model::Result save_running_now(basalt::core::CheckpointBytes& to, int64_t pos) {
        basalt::core::RunningState rs;
        if (const basalt::model::Result r = session().running_state(pos, true, rs); !r.ok()) return r;
        to.resize(rs.bytes());
        std::memcpy(to.data(), rs.head.data(), rs.head.size());
        std::string e;
        if (!basalt::core::running_copy_out(rs, to.data(), e)) return {basalt::model::Status::Error, e};
        return {};
    }
    /// The bytes a running state saved at `pos` holds (0: the model keeps none there): a ring's cells up to the position,
    /// so less than running_bytes(), the most any position holds, until the rings wrap.
    size_t running_bytes_at(int64_t pos) {
        basalt::core::RunningState rs;
        return session().running_state(pos, false, rs).ok() ? rs.bytes() : 0;
    }
    /// A checkpoint's or a parked conversation's running state back into the session.
    basalt::model::Result restore_running_from(const basalt::core::CheckpointBytes& from, int64_t pos) {
        basalt::core::RunningState rs;
        if (const basalt::model::Result r = session().running_state(pos, false, rs); !r.ok()) return r;
        if (from.size() != rs.bytes()) return {basalt::model::Status::Error, "a checkpoint's running state has the wrong size"};
        std::string e;
        const uint8_t* at = from.data() + rs.head.size();
        if (!ckd.restore({{at, rs.regions}}, (cudaStream_t) rs.stream, e)) return {basalt::model::Status::Error, e};
        if (!rs.peer_regions.empty()) {
            const basalt::core::OnDevice on(rs.peer_device);
            if (!ckd_peer.restore({{at + rs.regions_bytes(), rs.peer_regions}}, (cudaStream_t) rs.peer_stream, e))
                return {basalt::model::Status::Error, e};
        }
        size_t skip = rs.head.size() + rs.regions_bytes() + basalt::core::RunningState::sum(rs.peer_regions);
        int fi = 0;
        for (const basalt::core::RunningState::LaterCard& later : rs.further) {
            if (later.regions.empty()) continue;
            if (fi >= kFurtherCkpt) return {basalt::model::Status::Error, "a layer split runs on at most 8 cards"};
            const basalt::core::OnDevice on(later.device);
            const std::vector<basalt::core::RestoreSegment> later_seg{{from.data() + skip, later.regions}};
            if (!ckd_further[fi].restore(later_seg, (cudaStream_t) later.stream, e))
                return {basalt::model::Status::Error, e};
            skip += basalt::core::RunningState::sum(later.regions);
            ++fi;
        }
        return session().running_restored(pos, from.data());
    }

    /// The pool every chain's checkpoints share (page-locked host blocks, their pages written: what --checkpoint-pool-mib
    /// fits and the RAM left for the load) and the device buffer a save is snapshotted into, held before the models' RAM
    /// and VRAM tiers are sized so they plan beside them.  False when the device or the asked pool fails the load.
    bool reserve_checkpoints() {
        if (o.prompt_cache <= 0) return true;
        const size_t bytes = session().running_bytes();
        check_bytes = bytes;
        if (bytes == 0) return true;
        const size_t asked = basalt::program::conv_cache::pool_checkpoints((uint64_t) o.checkpoint_pool_mib << 20, bytes,
                                                                           o.prompt_cache, o.batch);
        check_pool = asked;
        if (asked == 0) {
            basalt::log::error("basalt serve", "--checkpoint-pool-mib %lld fits fewer than two checkpoints of this model "
                               "(%zu MiB each): raise it, or turn checkpoints off with --prompt-cache 0",
                               (long long) o.checkpoint_pool_mib, (bytes + (1u << 20) - 1) >> 20);
            return false;
        }
        // The blocks a model's load reserved before its RAM tiers read the free memory (the solo chain's, so a RAM copy
        // plans beside them) are the pool's first; the rest take what the load left: the host RAM that exists, less what
        // a request and a deferred save still need after it.
        const size_t held = basalt::core::CheckpointBytes::allocator_type::reserved_bytes() / bytes;
        bool known = false;
        const uint64_t budget = basalt::platform::ram_budget(&known);
        const uint64_t reserve_ram = basalt::platform::ram_reserve();
        const uint64_t free_ram = known ? budget + reserve_ram : 0;
        const uint64_t headroom = basalt::platform::kRamHardFloor + basalt::core::CheckpointDeferral::kBounceBytes;
        size_t pool = asked;
        if (known) {
            const uint64_t allowed = budget > headroom ? budget - headroom : 0;
            const uint64_t fit = held + allowed / bytes;   // one block stays for the save in flight
            pool = fit > 1 ? (size_t) std::min<uint64_t>(asked, fit - 1) : 0;
        }
        size_t pinned = 0;
        if (pool < 2) {
            basalt::log::warn("basalt serve", "checkpoint pool off: %llu MiB of host RAM free, %.1f MiB per "
                               "checkpoint, %llu MiB kept by --ram-reserve-mib, --checkpoint-pool-mib %lld fits "
                               "fewer than two with the load's headroom",
                               (unsigned long long) (free_ram >> 20), (double) bytes / 1048576.0,
                               (unsigned long long) (reserve_ram >> 20), (long long) o.checkpoint_pool_mib);
            check_pool = 0;
            check_bytes = 0;
        } else if (pool + 1 > held &&
                   !basalt::core::CheckpointBytes::allocator_type::reserve(bytes, pool + 1 - held, &basalt::core::kCheckpointPin)) {
            basalt::log::warn("basalt serve", "checkpoint blocks not reserved: out of host memory");
        } else {
            check_pool = pool;
            pinned = bytes * (pool + 1);
            basalt::log::info("basalt serve", "checkpoint pool: %zu checkpoints of %.1f MiB and one for a save, %.0f MiB page-locked",
                              check_pool, (double) bytes / 1048576.0, (double) pinned / 1048576.0);
        }
        if (std::string e; !ckd.reserve(bytes, e)) basalt::log::warn("basalt serve", "deferred checkpoint copy off: %s", e.c_str());
        basalt::core::RunningState rs;   // a split model's second card keeps a spare of its own part
        if (session().running_state(0, false, rs).ok() && !rs.peer_regions.empty()) {
            const basalt::core::OnDevice on(rs.peer_device);
            ckd_peer_dev = rs.peer_device;
            if (std::string e; !ckd_peer.reserve(basalt::core::RunningState::sum(rs.peer_regions), e))
                basalt::log::warn("basalt serve", "deferred checkpoint copy off on the second card: %s", e.c_str());
        }
        int fi = 0;
        for (const basalt::core::RunningState::LaterCard& later : rs.further) {
            if (later.regions.empty()) continue;
            if (fi >= kFurtherCkpt) break;
            const basalt::core::OnDevice on(later.device);
            ckd_further_dev[fi] = later.device;
            if (std::string e; !ckd_further[fi].reserve(basalt::core::RunningState::sum(later.regions), e))
                basalt::log::warn("basalt serve", "deferred checkpoint copy off on CUDA%d: %s", later.device, e.c_str());
            ++fi;
        }
        ckd_further_n = fi;
        // A reserve failure above is handled by its own path; this stops the load only for a fault still pending on the device.
        if (const cudaError_t e = cudaDeviceSynchronize(); e != cudaSuccess) {
            basalt::log::error("basalt serve", "startup: the GPU reported %s after the checkpoint pool "
                               "(%llu MiB page-locked, %llu MiB of host RAM free)",
                               cudaGetErrorString(e), (unsigned long long) (pinned >> 20),
                               (unsigned long long) (free_ram >> 20));
            return false;
        }
        return true;
    }

    // ---- the KV pool (model/adapter.hpp kv_back): a session backs its cells from one pool as its conversation grows, so
    // every slot reaches the whole context while the pool has room. When it is short, idle conversations leave VRAM, the
    // longest idle first: a cached batch slot's, or the solo session's (-1) while no request works in slot 0. None leaves
    // in a window beside a write from a session (write_beside): its park would wait for that write, and the window's
    // slot waits for room instead, as one does for a slot's end.
    std::vector<std::pair<double, int>> pool_idle(int keep, bool solo) const {
        std::vector<std::pair<double, int>> idle;
        if (disk.writing_here()) return idle;
        for (int b = 0; b < (int) bs.size(); ++b) {
            const BSlot& sl = bs[(size_t) b];
            if (b != keep && sl.cached && !sl.active && !sl.partial) idle.emplace_back(sl.idle_busy, b);
        }
        if (solo && keep != 0 && !solo_busy && solo_out == nullptr && live_ok && !live.empty() &&
            (bs.empty() || (!bs[0].cached && !bs[0].active)))
            idle.emplace_back(solo_idle_busy, -1);
        std::sort(idle.begin(), idle.end());
        return idle;
    }
    /// True when idle conversation `b` (a batch slot, -1: the solo session's) stayed in VRAM in its current idle spell because
    /// neither RAM nor the disk tier keeps it (pool_park's yield, park_idle_slot): the pool's yields do not offer it again
    /// there - their wish comes back at every window, and a capture refused once is not tried, nor RAM shed for it, at each.
    bool park_refused(int b) const {
        return b >= 0 ? bs[(size_t) b].park_noted == bs[(size_t) b].idle_busy : solo_park_noted == solo_idle_busy;
    }
    /// Idle conversation `b` (a batch slot, -1: the solo session's) out of VRAM and its cells back to the pool: into the RAM
    /// tier outside its budget when RAM admits its capture (ConversationCache::put_slot), else kept only where the disk tier
    /// holds it, else dropped (a running request needs the room more than an idle one). A yield (`yield`: room a request
    /// can run without - the experts', a read's buffers of its own) drops nothing: a conversation neither tier keeps stays
    /// in VRAM, as park_idle_slot keeps it, noted for its idle spell (park_refused). True when the conversation left VRAM.
    /// Written from the session outside a window, the batch slots decode beside the write (write_beside); `failed`, when
    /// given, is set when one of those windows failed (the conversation has left VRAM then, too).
    bool pool_park(int b, bool yield, bool* failed = nullptr) {
        ckd_finish();   // a turn checkpoint's state may still be on its way to the host
        const auto t0 = Clock::now();
        std::vector<int32_t>& ids = b >= 0 ? bs[(size_t) b].ids : live;
        std::vector<ImgKey>& imgs = b >= 0 ? bs[(size_t) b].imgs : live_imgs;
        std::vector<ConvCheckpoint>& cks = b >= 0 ? bs[(size_t) b].checks : checks;
        const bool cvec = b >= 0 ? bs[(size_t) b].cvec : cvec_cached;
        const std::string who = b >= 0 ? "slot " + std::to_string(b) : std::string("the solo session");
        const int active = active_;
        set_active(b >= 0 ? b : 0);
        const int64_t tokens = (int64_t) ids.size();
        const size_t est = session().running_bytes() + session().cells_bytes(tokens) + ids.size() * sizeof(int32_t) +
                           imgs.size() * sizeof(ImgKey);
        const uint64_t floor = std::max({(uint64_t) o.conversation_cache_min_free_mib << 20, disk.enabled() ? disk_floor : 0,
                                         basalt::platform::ram_reserve()});
        const bool keep = o.conversation_cache_min_tokens <= 0 || tokens >= o.conversation_cache_min_tokens;
        const size_t warm_credit = park_warm_credit(tokens, active_slot());
        bool to_ram = keep && capture_admit(est - std::min(est, warm_credit) + park_prefault_inflight_bytes(), floor);
        if (keep && !to_ram) {
            shed_park_pool();
            to_ram = capture_admit_shedding(est + park_prefault_inflight_bytes(), floor);
        }
        size_t bytes = 0;
        if (to_ram) {
            basalt::core::SavedConversation image;
            std::string e;
            if (capture(image, ids, imgs, {}, cvec, e)) {
                image.checkpoints = std::move(cks);
                if (b == 0 && slot0_solo() && solo_cvec() == cvec) {
                    merge_prefix_checkpoints(
                        solo_checks(), image.checkpoints, ids, imgs,
                        [this](const std::vector<ImgKey>& m, int64_t l) { return imgs_below(m, l); },
                        [](const int32_t* a, size_t n_ids, const int32_t* d) {
                            return basalt::core::conversation_ids_equal(a, n_ids, d);
                        });
                }
                bytes = image.bytes();
                conversations->put_slot(std::move(image), bs.size());
                for (auto& sc : conversations->take_spilled())
                    if (!disk_has(sc.live.ids, sc.live.imgs, sc.checkpoints, sc.cvec)) disk.put(std::move(sc), disk_queue_cap());
            } else {
                basalt::log::warn("basalt serve", "KV pool: %s's idle conversation could not be captured (%s)", who.c_str(), e.c_str());
                to_ram = false;
            }
        }
        // RAM short and not on disk yet: written straight to the disk tier. A session that streams its cells writes it from
        // the session; any other captures its image, held only until the writer has it. Either needs only the RAM guard's
        // floor, not the RAM tier's.
        const uint64_t guard = std::max<uint64_t>(guard_floor, basalt::platform::ram_reserve());
        bool to_disk = false, written = false, beside_failed = false;
        const bool stored = !to_ram && keep && disk.enabled() && disk_has(ids, imgs, cks, cvec);
        if (!to_ram && !stored && keep && disk.enabled() && tokens >= disk_min_floor()) {
            if (session().streams_cells()) {
                std::string se;
                written = write_streamed(ids, imgs, cks, cvec, guard, "disk write", se, true, in_window_ ? nullptr : &beside_failed);
            } else if (disk.fits(est, disk_queue_cap()) && disk.takes(est, disk_queue_cap()) && capture_admit(est, guard)) {
                basalt::core::SavedConversation image;
                std::string e;
                if (capture(image, ids, imgs, {}, cvec, e)) {
                    image.checkpoints = cks;
                    bytes = image.bytes();
                    to_disk = disk.put(std::move(image), disk_queue_cap());
                } else {
                    basalt::log::warn("basalt serve", "KV pool: %s's idle conversation could not be captured (%s)", who.c_str(), e.c_str());
                }
            }
        }
        if (failed) *failed = beside_failed;
        const bool on_disk = stored || written || to_disk;
        const char* home = sessions_[0]->cells_in_ram() ? "the pool's RAM" : "VRAM";
        if (yield && keep && !to_ram && !on_disk) {
            set_active(active);
            double& noted = b >= 0 ? bs[(size_t) b].park_noted : solo_park_noted;
            const double since = b >= 0 ? bs[(size_t) b].idle_busy : solo_idle_busy;
            if (noted != since)
                basalt::log::info("basalt serve", "KV pool: %s's idle conversation of %lld tokens stays in %s: neither RAM (%zu MiB "
                                  "above the %llu MiB floor) nor the disk tier keeps it; %s", who.c_str(), (long long) tokens,
                                  home, est >> 20, (unsigned long long) (floor >> 20), sessions_[0]->kv_pool_line().c_str());
            noted = since;
            return false;
        }
        session().kv_trim(0);
        set_active(active);
        if (b >= 0) bs[(size_t) b].cached = false;
        else live_ok = false;
        ids.clear();
        imgs.clear();
        cks.clear();
        if (b == 0 && slot0_solo()) clear_solo_book();
        char where[96];
        // The tier's locked total after this park: what the OS cannot take back while the conversation stays parked.
        if (to_ram) std::snprintf(where, sizeof where, "to RAM (%.0f MiB, %llu MiB of the tier page-locked)",
                                  (double) bytes / 1048576.0, (unsigned long long) (conversations->locked_bytes() >> 20));
        else if (written) std::snprintf(where, sizeof where, "to disk from the session");
        else if (to_disk) std::snprintf(where, sizeof where, "to disk (%.0f MiB)", (double) bytes / 1048576.0);
        else std::snprintf(where, sizeof where, "%s", on_disk ? "kept on disk only" : keep ? "dropped (RAM below its floor)" : "dropped (below the token minimum)");
        basalt::log::info("basalt serve", "KV pool: %s's idle conversation of %lld tokens left %s %s in %.0f ms; %s", who.c_str(),
                          (long long) tokens, home, where, std::chrono::duration<double, std::milli>(Clock::now() - t0).count(),
                          sessions_[0]->kv_pool_line().c_str());
        if (to_ram || written || to_disk) report_conversations();
        return true;
    }
    /// Slot `b`'s session backs `positions` positions; while the experts want room back (pool_yield) or the pool is short,
    /// idle conversations (other than b's, the solo one only with `solo`) leave VRAM. Refused when none is left to go; an
    /// error when a window beside one's write failed (pool_park).
    basalt::model::Result pool_back(int b, int64_t positions, bool solo) {
        basalt::model::ModelSession& s = *sessions_[(size_t) b];
        bool failed = false;
        const bool yielded = pool_yield(b, positions, solo, failed);
        if (failed) return {basalt::model::Status::Error, kBesideFailed};
        basalt::model::Result r = s.kv_back(positions);
        if (r.ok() && yielded) s.kv_room_take();
        if (r.status != basalt::model::Status::Refused) return r;
        bool noted = false;
        for (const auto& idle : pool_idle(b, solo)) {
            if (!noted)
                basalt::log::info("basalt serve", "KV pool short: slot %d needs %lld positions; idle conversations leave VRAM (%s)", b,
                                  (long long) positions, s.kv_pool_line().c_str());
            noted = true;
            bool beside_failed = false;
            pool_park(idle.second, false, &beside_failed);
            if (beside_failed) return {basalt::model::Status::Error, kBesideFailed};
            r = s.kv_back(positions);
            if (r.status != basalt::model::Status::Refused) return r;
        }
        return r;
    }
    /// Before slot `b` backs `positions` positions: while the model's experts want room back (kv_room_wanted), idle
    /// conversations other than b's leave VRAM, the longest idle first, so that cached KV never holds the card that the
    /// experts give up to running conversations - each to RAM or the disk tier: one neither keeps stays (pool_park's
    /// yield), since its next turn would read it all again, and is not offered again in that idle spell (park_refused).
    /// True when one left: the experts then take the room the back leaves. `failed`: a window beside a write failed
    /// (pool_park), and no other conversation leaves.
    bool pool_yield(int b, int64_t positions, bool solo, bool& failed) {
        // An idle conversation keeps its KV until the work beside it has run kParkAfterBusy seconds (state.hpp): until then
        // the cells a back needs come from the expert cache, a few slots against moving the conversation out and back at its
        // next turn (both stall the running slot, and each move halves the expert cache for a moment). Past that time it goes
        // before the expert cache, as the design says; one no tier keeps stays (pool_park's yield).
        const double now = busy_now();
        std::vector<std::pair<double, int>> idle;
        for (const auto& it : pool_idle(b, solo))
            if (now - it.first >= kParkAfterBusy) idle.push_back(it);
        if (idle.empty()) return false;
        basalt::model::ModelSession& s = *sessions_[(size_t) b];
        int parked = 0;
        for (const auto& it : idle) {
            if (s.kv_room_wanted(positions) == 0) break;
            if (park_refused(it.second)) continue;
            bool beside_failed = false;
            if (pool_park(it.second, true, &beside_failed)) ++parked;
            failed = beside_failed;
            if (failed) break;
        }
        if (parked > 0)
            basalt::log::info("basalt serve", "KV pool: %d idle conversations left VRAM for the experts (%s)", parked,
                              s.kv_pool_line().c_str());
        return parked > 0;
    }
    /// Before slot `b` reads `tokens` prompt tokens: while the read lacks room for buffers of its own (prompt_room_wanted),
    /// idle conversations other than b's leave VRAM, the longest idle first - a read without that room borrows the
    /// experts' and gives them back after it, which costs more than parking cached KV. As in pool_yield, one neither RAM
    /// nor the disk tier keeps stays (pool_park's yield): its next turn would read it all again. False when a window beside
    /// one's write failed (pool_park), and no other conversation leaves.
    bool pool_yield_read(int b, int64_t tokens) {
        basalt::model::ModelSession& s = *sessions_[(size_t) b];
        if (s.prompt_room_wanted(tokens) == 0) return true;
        int parked = 0;
        bool ok = true;
        for (const auto& it : pool_idle(b, b != 0)) {
            // the same grace as pool_yield: a conversation idle for less than kParkAfterBusy keeps its KV, and the read borrows the
            // experts' slots for its buffers as it does with no idle conversation beside it (a request's first read is a few tokens:
            // evicting for it cost the other session a restore at every turn)
            if (park_refused(it.second) || busy_now() - it.first < kParkAfterBusy) continue;
            bool beside_failed = false;
            const bool left = pool_park(it.second, true, &beside_failed);
            ok = !beside_failed;
            if (left) ++parked;
            if (!ok || (left && s.prompt_room_wanted(tokens) == 0)) break;
        }
        if (parked > 0)
            basalt::log::info("basalt serve", "KV pool: %d idle conversations left VRAM for a read of %lld tokens (%s)", parked,
                              (long long) tokens, s.kv_pool_line().c_str());
        return ok;
    }
    /// The active slots that sat out the last round for want of room (none: a new batch request is admitted).
    int pool_waiting() const {
        int n = 0;
        for (size_t b = 0; b < pool_ready_.size() && b < bs.size(); ++b) n += bs[b].active && !pool_ready_[b];
        return n;
    }

    /// Whether any batch slot runs a request (one that may yet give its room back).
    bool batch_running() const {
        for (const BSlot& sl : bs)
            if (sl.active) return true;
        return false;
    }

    basalt::model::ModelSession& session() { return *sessions_[(size_t) active_]; }
    int active_slot() const { return active_; }
    void set_active(int slot) { active_ = slot; }
    void set_slot_sampling(int slot, const basalt::kernels::SamplerParams& sp) { slot_sampling[(size_t) slot] = sp; }
    const basalt::model::ModelDesc& desc() const { return model_.desc(); }
    /// The solo windows' policy (basalt/spec/draft_policy.hpp; the batch windows' is bpolicy): learns this machine's round
    /// times and the drafter's acceptance across requests.
    std::optional<basalt::spec::DraftPolicy> policy;
    /// Prompt lookup (--suffix-draft) for a model whose sessions take copied drafts: the solo request's history.
    bool lookup_on() const { return o.suffix_draft > 0 && sessions_[0]->copy_drafts(); }
    std::optional<basalt::spec::SuffixDrafter> sfx;
    /// --draft-log FILE, opened once.
    FILE* draft_log() {
        static FILE* const f = basalt::platform::open_file_utf8(basalt::core::diagnostics().draft_log, "a");
        return f;
    }

private:
    // one reply line per command: the model's own when it writes one, else the short line
    bool model_reply(long long reserve, int64_t slots, std::string* reply) {
        std::string own = session().take_vram_line();
        if (own.empty()) return memory_reply(reserve, slots, reply);
        if (reply != nullptr) *reply = own;
        else std::fputs(own.c_str(), stdout);
        return true;
    }
    bool memory_reply(long long reserve, int64_t slots, std::string* reply) {
        size_t free_b = 0, total_b = 0;
        basalt::core::gpu_mem_info(&free_b, &total_b);
        char line[160];
        char held[48] = "";   // a session with no cache names no slots
        if (slots >= 0) std::snprintf(held, sizeof held, " expert_slots=%lld", (long long) slots);
        std::snprintf(line, sizeof line, "VRAM reserve_mib=%lld%s vram_free_mib=%lld\n", reserve, held,
                      (long long) (free_b >> 20));
        if (reply != nullptr) *reply = line;
        else std::fputs(line, stdout);
        return true;
    }

    std::optional<basalt::program::grammar::PackVocab> vocab_;
    std::vector<uint8_t> pool_ready_;   // per slot: whether it runs in this round (0: it waits for the KV pool)
    basalt::model::LoadedModel& model_;
    std::vector<std::unique_ptr<basalt::model::ModelSession>> sessions_;
    int active_ = 0;
    bool in_window_ = false;   ///< next_batch_window runs: a write from a session in it holds every slot (no window nests)
};

class SessionRequest final : public Request {
public:
    explicit SessionRequest(SessionRuntime& runtime) : Request(runtime), rt_(runtime) {}

    static constexpr bool kSpeculates = true;
    /// Before each decode window, the model's upkeep a batch round runs before its windows (an adaptive expert tier follows
    /// what the windows route), outside the window's time. The prompt's last window is a read, as a batch admission's is,
    /// and while slots decode their rounds run it.
    struct TierStep {
        explicit TierStep(SessionRequest& q) : q_(q) {}
        void before_window(int, int, bool) {
            q_.round_ = {};
            if (!q_.first_window && !q_.rt_.batch_running()) q_.round_ = q_.rt_.session().round_begin(1);
        }
        void after_commit() {}
        void finish() {}
        bool ok() const { return true; }
        SessionRequest& q_;
    };
    Flow decode_begin() { return Flow::proceed; }
    void seed_tiers() {}
    void decode_state_begin() {
        draws_ = (uint64_t) reply_drawn();
        n_draft_ = 0;
        hybrid_drafts_ = false;
        drafts_.assign((size_t) max_window(), 0);
        conf_.assign((size_t) max_window(), 0.0f);
        sbuf_.assign((size_t) max_window(), 0);
        if (rt_.sfx && (!in_slot || solo_req))
            rt_.sfx->sync(ids32.data(), ids32.size());
    }
    void decode_stats_begin() {
        if (basalt::core::DecodeHostTiming::current != nullptr)
            adapt0_ = rt_.session().decode_adapt_stats();
        // the request begins: the baseline its expert counts are read against
        counts0_ = rt_.session().expert_counts();
        draft_log_ = basalt::core::diagnostics().draft_log.empty() ? nullptr : rt_.draft_log();
        if (draft_log_ != nullptr) {
            std::fprintf(draft_log_, "R temp=%g S=%d\n", (double) req_temperature, max_window());
            std::fflush(draft_log_);
        }
    }
    int max_window() const { return rt_.session().max_window(); }
    int max_verify_window() const { return std::max({1, rt_.session().max_window(), rt_.session().max_verify_window()}); }
    int draft_window() {
        if (n_draft_ > 0 && conf_[0] > 1.5f)
            return (int) std::max<int64_t>(1, std::min<int64_t>(n_draft_ + 1, most_rows()));
        const int T = rt_.policy->window(conf_.data(), n_draft_);
        return (int) std::max<int64_t>(1, std::min<int64_t>(T, most_rows()));
    }
    // the context's end, or a position the session changes state at (window_limit)
    int64_t most_rows() const {
        const int limit = rt_.session().window_limit(p);
        const int64_t room = runtime_.o.max_context - p;
        return limit > 0 ? std::min<int64_t>(room, limit) : room;
    }
    // a lookup proposal takes the window when its first token is the drafter's (or the drafter has none) and the policy
    // expects more tokens per ms from it
    void lookup_window(int& T, bool& from_sfx, int& sfx_match) {
        if (!rt_.sfx || first_window || ppl != nullptr) return;
        const int most = (int) std::min<int64_t>(max_window(), most_rows());
        if (most < 2) return;
        const int k = rt_.sfx->propose(most - 1, sbuf_.data());
        sfx_match = rt_.sfx->last_match();
        const bool is_tree = n_draft_ > 0 && conf_[0] > 1.5f;
        const bool allow_override = sfx_match >= basalt::spec::SuffixDrafter::LONG_ORDER && (is_tree || n_draft_ == 0 || conf_[0] < 0.85f);
        if (k <= 0 || (n_draft_ > 0 && sbuf_[0] != drafts_[0] && !allow_override)) return;
        const basalt::spec::DraftPolicy::Pick pk = is_tree ? rt_.policy->choose(T, k, sfx_match)
                                                        : rt_.policy->choose_window(conf_.data(), n_draft_, k, sfx_match);
        if (pk.lookup) {
            T = std::min(pk.t, most);
            from_sfx = true;
        }
    }
    void fill_drafts(int T, bool from_sfx) {
        for (int i = 1; i < T; ++i) window[(size_t) i] = from_sfx ? sbuf_[(size_t) i - 1] : drafts_[(size_t) i - 1];
        own_drafts_ = !from_sfx;
        grammar_mutated_ = false;
    }
    bool window_held() const { return false; }
    bool is_tree_draft() const { return n_draft_ > 0 && conf_[0] > 1.5f; }
    int grammar_extend_limit(int n_in, bool from_sfx, int sfx_match) const {
        int lim = 0;
        double joint = 1.0;
        for (; lim < n_in; ++lim) {
            joint *= from_sfx ? rt_.policy->lookup_rate(sfx_match) : rt_.policy->chance_rate(conf_[(size_t) lim]);
            if (joint < 0.60) break;
        }
        return lim;
    }
    // Sessions returning copy_drafts() == false are pruning-only under grammars by design (no forced appends).
    bool can_grammar_draft() const { return rt_.session().copy_drafts(); }
    void note_grammar_draft(bool pruned, bool added) {
        if (added) own_drafts_ = false;
        if (pruned || added) grammar_mutated_ = true;
    }
    bool can_continue_after_redraw(bool greedy) const { return tree_acc_ < 0 && (!own_drafts_ || greedy); }
    // the window's positions backed from the KV pool; a pool that stays short ends the reply on kv_stop
    int before_window(int T, int64_t at) {
        const int b = rt_.active_slot();
        const int64_t want = std::min<int64_t>(at + T, runtime_.o.max_context);
        const basalt::model::Result r = rt_.pool_back(b, want, b != 0);
        if (r.ok()) return 0;
        if (r.status != basalt::model::Status::Refused) {
            runtime_.err = r.message;
            return 2;
        }
        kv_stop = "the KV pool has no room for this conversation to reach " + std::to_string(want) + " positions (" + r.message + ")";
        return 1;
    }
    int32_t* history_stage() {
        history_.resize((size_t) std::max<int64_t>({(int64_t) max_verify_window(), (int64_t) rt_.session().prompt_fold_window(), n - fold_p0}) * hist_n);
        return history_.data();
    }
    void upload_history(int) {}
    void mark_before_run() {}
    bool run_window(int T, int e0, int&) {
        if (!round_.ok()) {   // the round before the window failed: the window does not run
            refused_ = round_.status == basalt::model::Status::Refused;
            error_ = round_.message;
            return false;
        }
        basalt::model::DecodeRequest d;
        d.tokens = window.data();
        d.n_tokens = T;
        d.pos = p;
        const bool tail_only = e0 == T - 1 && T > 1 && req_logprobs < 0 && (gguard == nullptr || !gguard->on()) &&
                               !script_guard.on && ppl == nullptr;
        d.drawn_drafts = own_drafts_ && e0 == 0 && ppl == nullptr && T > 1;
        if (tail_only) d.next_token = &outv[(size_t) e0];
        else (T > 1 ? d.row_tokens : d.next_token) = outv.data();
        d.sampling = &req_sp;
        d.history = hist_n > 0 ? history_.data() + (tail_only ? (size_t) e0 * hist_n : 0) : nullptr;
        d.history_len = hist_n;
        req_sp.counter = draws_;
        tree_acc_ = -1;
        if (T > 1 && !tail_only && own_drafts_ && !grammar_mutated_ && ppl == nullptr) d.tree_accepted = &tree_acc_;
        const basalt::model::Result r = rt_.session().decode_window(d);
        if (r.ok() && tree_acc_ >= 0)
            for (int i = 1; i <= tree_acc_; ++i) window[(size_t) i] = outv[(size_t) i - 1];
        refused_ = r.status == basalt::model::Status::Refused;
        if (refused_) basalt::log::warn("basalt serve", "%s", r.message.c_str());
        if (!r.ok()) error_ = r.message;
        return r.ok();
    }
    bool take_held(int) { return false; }
    bool window_failed() const { return false; }
    bool window_refused() const { return refused_; }
    const char* window_error() const { return error_.c_str(); }
    void relax_note_forced(int) {}
    int accept_drafts(int T) {
        if (tree_acc_ >= 0) return tree_acc_;
        int a = 0;
        while (a < T - 1 && window[(size_t) a + 1] == outv[(size_t) a]) ++a;
        return a;
    }
    int tree_acc_ = -1;
    bool grammar_mutated_ = false;
    bool resample_row(int row, int64_t, const uint32_t* allow_mask, size_t, const float* bias, int32_t& tok, std::string& e) {
        const basalt::model::Result r = rt_.session().resample_row(row, allow_mask, bias, tok);
        if (!r.ok()) e = r.message;
        return r.ok();
    }
    bool copy_logits(int row, float* out) { return rt_.session().copy_logits(row, out).ok(); }
    bool row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
        return rt_.session().row_logprobs(row0, n, picks, top, out).ok();
    }
    bool after_accept(int, int&, int, bool, bool, bool, bool, bool& hold) {
        hold = false;
        return true;
    }
    void note_draft_probs(bool from_sfx, int n_neural) {
        if (from_sfx || n_neural <= 0) window_conf_.clear();
        else window_conf_.assign(conf_.begin(), conf_.begin() + std::min(n_neural, n_draft_));
    }
    void stamp_before_commit() {}
    // each row's pick is the draw of its own index, whatever the width of the window
    bool commit(int keep, std::string& e, int phase) {
        if (phase != 2) return true;
        draws_ += (uint64_t) keep;
        basalt::model::ModelSession* s = &rt_.session();
        const basalt::model::Result r = s->decode_kept(&s, &keep, 1);
        if (!r.ok()) e = r.message;
        return r.ok();
    }
    void on_token(int32_t tok) {
        if (rt_.sfx) rt_.sfx->append(tok);
    }
    void count_round() {}
    // The next window's drafts start before this window's tokens go out, which run in their shadow.
    template <class After>
    bool draft_next(int T, int a, int e0, int, bool, bool, bool grammar_window, bool will_draft, After& after_launch) {
        n_draft_ = 0;
        hybrid_drafts_ = false;
        if (!will_draft || max_window() < 2 || ppl != nullptr) return true;
        // Skip launching the GPU drafter when prompt lookup already has a long high-confidence exact match at the new tail.
        // (the token test is the window's own room, not LONG_ORDER: a lookup proposal never holds more than max_window() - 1
        // tokens, so a fixed LONG_ORDER test could only pass from a window of 9 up, never in a window of 8)
        if (rt_.sfx && ppl == nullptr && a >= e0) {
            int pre_match = 0;
            const int pre_k = rt_.sfx->propose_after(outv.data() + e0, (size_t) (a - e0 + 1), max_window() - 1, sbuf_.data(), &pre_match);
            if (basalt::spec::SuffixDrafter::replaces_launch(pre_match, pre_k, max_window(),
                                                            rt_.policy->lookup_rate(pre_match) >= 0.90, grammar_window)) {
                if (draft_log_ != nullptr) {   // --draft-log: one line per skipped drafter launch (the K counter)
                    std::fprintf(draft_log_, "K %d %d %d\n", pre_match, pre_k, max_window());
                }
                after_launch();
                return true;
            }
        }
        const int n = drafts_ahead(T, max_window());
        bool hooked = false;
        const std::function<void()> hook = [&] { hooked = true; after_launch(); };
        rt_.session().set_draft_launch_hook(&hook);
        const basalt::model::Result dr = rt_.session().draft_begin(outv[(size_t) a], p + a + 1, n);
        rt_.session().set_draft_launch_hook(nullptr);
        if (!dr.ok()) {
            if (dr.status == basalt::model::Status::NotImplemented) return true;
            runtime_.err = dr.message;
            return false;
        }
        if (!hooked) after_launch();
        // room for every draft the session makes (a block drafter may make more than asked, the policy picks); a draft
        // no window can hold need not be made, but a lookup proposal is matched against the first
        const auto need = [this](const float* c, int j, int m) { return (j == 0 && rt_.sfx) || rt_.policy->may_verify(c, j, m); };
        if (basalt::model::Result r = rt_.session().draft_end(drafts_.data(), conf_.data(), max_window() - 1, n_draft_, need); !r.ok()) {
            runtime_.err = r.message;
            return false;
        }
        // Hybrid drafter -> suffix continuation: when confident drafts re-enter verbatim prompt text after an edit,
        // extend the window up to max_window() - 1 using the suffix index.
        if (rt_.sfx && ppl == nullptr && n_draft_ >= 4 && n_draft_ < max_window() - 1) {
            double joint = 1.0;
            for (int i = 0; i < n_draft_; ++i) joint *= (double) conf_[(size_t) i];
            if (joint >= 0.60) {
                int tail_match = 0;
                const int ext = rt_.sfx->propose_after(drafts_.data(), (size_t) n_draft_, max_window() - 1 - n_draft_,
                                                       drafts_.data() + n_draft_, &tail_match);
                if (ext > 0 && tail_match >= 6) {
                    const float q = (float) rt_.policy->lookup_rate(tail_match);
                    for (int j = 0; j < ext; ++j) conf_[(size_t) (n_draft_ + j)] = q;
                    n_draft_ += ext;
                    hybrid_drafts_ = true;
                }
            }
        }
        return true;
    }
    bool draft_fatal() const { return false; }
    void window_timing(int T, int a, bool from_sfx, Clock::time_point round0, Clock::time_point tw0, Clock::time_point tw1, Clock::time_point tw2) {
        const auto msd = [](Clock::time_point x, Clock::time_point y) { return std::chrono::duration<double, std::milli>(y - x).count(); };
        if (basalt::core::DecodeHostTiming::current != nullptr) {
            timing_rows_ += T;
            timing_verify_ += msd(tw0, tw1);
            timing_commit_ += msd(tw1, tw2);
            timing_commit_draft_emit_ += msd(tw1, Clock::now());
        }
        if (draft_log_ == nullptr) return;
        std::fprintf(draft_log_, "W %d %d %d %.3f %.3f %.3f", T, a, from_sfx ? 1 : 0, msd(round0, tw0), msd(tw0, tw1), msd(tw1, Clock::now()));
        for (float c : window_conf_) std::fprintf(draft_log_, " %.4f", (double) c);
        std::fputc('\n', draft_log_);
    }
    bool window_parts(basalt::core::WindowParts& p) const { return rt_.session().window_parts(p); }
    bool window_cold() const { return rt_.session().window_cold(); }
    void observe_policy(bool from_sfx, bool from_grammar, int n_neural, int T, int a, int sfx_match, Clock::time_point round0) {
        if (ppl != nullptr) return;   // a quality gate's windows are forced, not drafted
        const basalt::model::ModelSession& s = rt_.session();
        const double ms = s.window_cold() ? 0.0 : std::chrono::duration<double, std::milli>(Clock::now() - round0).count() - s.window_capture_ms();
        if (!from_grammar) {
            if (from_sfx) rt_.policy->observe(true, T, a, sfx_match, ms);
            else rt_.policy->observe_window(window_conf_.data(), T, a, ms);
        } else {
            rt_.policy->observe_cost(T, ms);
            if (!from_sfx && n_neural > 0 && (int) window_conf_.size() >= n_neural)
                rt_.policy->observe_chances(window_conf_.data(), n_neural + 1, std::min(a, n_neural));
        }
    }
    void mark_after_window() {}
    void mark_loop_end() {
        if (ppl == nullptr && !batch_first) rt_.prefault_during_decode((int64_t) consumed.size(), rt_.active_slot());
    }
    void shed_low() { rt_.shed_if_low(); }
    void stamp_loop_end() {}
    void decode_end() {
        if (draft_log_ != nullptr) std::fflush(draft_log_);   // the lines of this request reach the file when it ends
    }

private:
    Flow prepare_image() override;
    Flow admit_room() override;
    Flow decode() override {
        using Host = basalt::core::DecodeHostTiming;
        const Host::Scope scope(basalt::core::diagnostics().decode_timing ? &host_timing_ : nullptr);
        const Flow flow = decode_loop(*this);
        rt_.finish_park_prefault(true);
        return flow;
    }
    Flow complete_begin() override;
    Flow make_room() override {
        const int64_t kv_need = std::max<int64_t>(n, incoming ? (int64_t) incoming->live.ids.size() : 0);
        runtime_.park_keep = slot_source;
        rt_.park_idle_for(rt_.active_slot(), kv_need);
        return Flow::proceed;
    }
    bool release_room() override {
        if (rt_.session().trim_kv(n + 4096) > 0) rt_.kv_ceiling_note();
        // a pooled session's cells past this request's prompt and first window go back to the pool, and the experts
        // take the room they leave
        rt_.session().kv_trim(std::min<int64_t>(n + max_window(), runtime_.o.max_context));
        rt_.session().kv_room_take();
        return true;
    }
    void set_cvec() override { rt_.session().set_control_vector(want_cvec); }
    bool checkpoint_mount(const ConvCheckpoint& c) override {
        const basalt::model::Result r = rt_.restore_running_from(c.state_a, (int64_t) c.ids.size());
        if (!r.ok()) runtime_.err = r.message;
        return r.ok();
    }
    Flow set_sampling() override {
        hist_n = req_sp.penalty_last_n;
        const basalt::model::Result r = rt_.session().set_logit_bias(req_bias_present ? req_bias.data() : nullptr);
        if (!r.ok()) {
            std::printf("ERR %s\n", r.message.c_str());
            return Flow::next;
        }
        return Flow::proceed;
    }
    Flow read_to(int64_t to) override;
    Flow read_windows(int64_t to, int fw);
    basalt::model::Result read_beside(basalt::model::PrefillRequest& pr, bool& failed);
    bool yield_admission();
    Flow slot_bind() override { rt_.set_active(slot_b); return Flow::proceed; }
    // a slot's prompt lookup history: the conversation, then the token its first window feeds
    void slot_init(BSlot& sl) override {
        if (!rt_.lookup_on()) return;
        if (!sl.sfx)
            sl.sfx = std::make_unique<basalt::spec::SuffixDrafter>(std::max(1, runtime_.o.suffix_draft), 64,
                                                                   (size_t) runtime_.o.max_context + 4096);
        const auto* prepared = runtime_.admit_slot == 0 && rt_.o.batch == 1 && rt_.sfx ? &*rt_.sfx : nullptr;
        sl.sfx->sync_and_append(runtime_.live.data(), runtime_.live.size(), x, prepared);
    }
    bool disk_kv_in_files(bool whole) const override { return !whole && rt_.session().streams_cells(); }
    Flow restore_image() override {
        const int64_t positions = (int64_t) incoming->live.ids.size();
        // a conversation stored by a build whose running state had another layout is read again, not mounted
        bool sized = incoming->live.state_a.size() == rt_.running_bytes_at(positions);
        for (const ConvCheckpoint& c : incoming->checkpoints)
            sized = sized && c.state_a.size() == rt_.running_bytes_at((int64_t) c.ids.size());
        basalt::model::Result r = !sized ? basalt::model::Result{basalt::model::Status::Error, "its running state has another size"}
                                  : incoming_kv ? rt_.session().restore_cells_read(incoming->kv, *incoming_kv, positions)
                                                : rt_.session().restore_cells(incoming->kv, positions);
        if (r.ok()) r = rt_.restore_running_from(incoming->live.state_a, positions);
        if (r.ok()) r = rt_.session().set_history(incoming->live.ids.data(), positions);
        rt_.conversations->limit_reuse(0);   // a restore replaced this session's former positional state
        if (!r.ok()) {
            basalt::log::warn("basalt serve", "conversation cache: restoring a parked conversation failed (%s); reading the prompt from the start", r.message.c_str());
            drop_incoming();
            runtime_.live.clear();
            runtime_.live_imgs.clear();
            runtime_.checks.clear();
            resume = 0;
            from_live = false;
        }
        return Flow::proceed;
    }
    void retain_image() override {
        if (rt_.session().reuses_restored_cells()) {
            // Physically restored buffers take priority over the optional fresh-allocation reserve.
            if (rt_.o.conversation_cache_prefault_mib > 0) rt_.shed_park_pool();
            rt_.conversations->retain(std::move(incoming->kv), (int64_t) runtime_.live.size(), {}, &rt_.session());
        }
    }
    void drop_stale_reuse() override { rt_.conversations->drop_reuse_unless(&rt_.session()); }
    void adopt_checkpoints() override { runtime_.checks = std::move(incoming->checkpoints); }
    bool slot_leave() override { rt_.set_active(0); return true; }
    void slot_set_sampling(int slot) override { rt_.set_slot_sampling(slot, req_sp); }
    Flow prompt_end() override {
        rt_.session().admissions_follow(runtime_.admit_hold);
        rt_.session().end_prompt();
        rt_.session().admissions_follow(false);
        return Flow::proceed;
    }
    bool turn_checkpoint_at_last_token() const override { return true; }
    DoneCounts done_counts() override {
        const basalt::model::ModelSession::ExpertCounts c = rt_.session().expert_counts();
        DoneCounts dc;
        dc.hits = c.hits - counts0_.hits;
        dc.lookups = c.lookups - counts0_.lookups;
        dc.offloaded = c.offloaded - counts0_.offloaded;
        dc.file_blobs = c.files - counts0_.files;
        return dc;
    }
    void report_request(const DoneCounts& dc) override { report_expert_counts(dc); }

    void progress_line(const char* tag, int64_t at_pos) {
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - r0).count();
        basalt::protocol::emit("%s %lld %lld %.0f %.1f\n", tag, (long long) at_pos, (long long) n, ms,
                               ms > 0.0 ? 1000.0 * (double) (at_pos - resume) / ms : 0.0);
    }

    basalt::core::DecodeHostTiming host_timing_{};
    basalt::core::DecodeHostTiming::AdaptStats adapt0_{};
    int64_t timing_rows_{};
    double timing_verify_{}, timing_commit_{}, timing_commit_draft_emit_{};
    SessionRuntime& rt_;
    std::vector<Block> blocks_;
    std::vector<int32_t> history_;
    uint64_t draws_ = 0;
    bool own_drafts_ = false;
    bool hybrid_drafts_ = false;   // the window's drafts are the drafter's (fill_drafts), not a lookup proposal
    std::vector<int32_t> drafts_, sbuf_;
    std::vector<float> conf_, window_conf_;
    int n_draft_ = 0;
    FILE* draft_log_ = nullptr;
    basalt::model::ModelSession::ExpertCounts counts0_;
    basalt::model::Result round_;   // the round TierStep ran before the window
    std::string error_;
    bool refused_ = false;   // the last window was refused (Status::Refused): the request ends, the engine serves on
    size_t next_block_ = 0;
    double live_ms_ = -1e9;
};

Flow SessionRuntime::run_request() {
    SessionRequest request(*this);
    return request.execute();
}

// Slot `b` preempted: its cells to RAM and its pool pages back (swap preemption); false when they could not be saved.
bool SessionRuntime::swap_out(int b) {
    BSlot& sl = bs[(size_t) b];
    basalt::model::ModelSession& s = *sessions_[(size_t) b];
    if (s.cells_in_ram()) {
        const uint64_t copy = s.cells_bytes(sl.p) + s.running_bytes();
        const uint64_t floor = std::max<uint64_t>(guard_floor, basalt::platform::ram_reserve());
        // parked conversations go only when their RAM would make the room: a slot that stays keeps them too
        const uint64_t parked = conversations ? conversations->bytes() : 0;
        const bool possible = basalt::core::conversation_available_memory().value_or(0) + parked >= copy + floor;
        if (!(possible ? capture_admit_shedding(copy, floor) : capture_admit(copy, floor))) {
            if (!swap_short_)
                basalt::log::warn("basalt serve", "KV pool: slot %d is not preempted: RAM has no room for a copy of its cells (%llu MiB)",
                                  b, (unsigned long long) (copy >> 20));
            swap_short_ = true;
            return false;
        }
        swap_short_ = false;
    }
    basalt::core::RunningState rs;
    basalt::model::Result r = s.running_state(sl.p, true, rs);
    if (r.ok()) r = s.save_cells(sl.swap, sl.p);
    if (r.ok()) {   // the running state too (its head, then its regions): the session's own buffers go back with its cells
        sl.swap_state.resize(rs.bytes());
        std::copy(rs.head.begin(), rs.head.end(), sl.swap_state.begin());
        if (std::string e; !basalt::core::running_copy_out(rs, sl.swap_state.data(), e)) r = {basalt::model::Status::Error, e};
    }
    if (!r.ok()) {
        basalt::log::warn("basalt serve", "KV pool: slot %d could not be preempted (%s)", b, r.message.c_str());
        sl.swap.clear();
        sl.swap_state.clear();
        return false;
    }
    s.kv_trim(0);
    sl.swapped = true;
    ++preempted_total_;
    basalt::log::info("basalt serve", "KV pool: slot %d preempted at %lld positions, its cells in RAM (%s)", b, (long long) sl.p,
                      s.kv_pool_line().c_str());
    return true;
}
// A request longer than every running slot's conversation that the pool cannot back takes its room from the newest running
// slots (preempted: they resume, oldest first, once the pool backs them); a shorter one waits for a slot's end.
// `refused` is the pool's refusal of the request: returned as it is when no slot is preempted, so the request ends
// with the pool's own reason.
basalt::model::Result SessionRuntime::preempt_for(int b, int64_t positions, basalt::model::Result refused) {
    std::vector<int> order;
    int64_t longest = 0;
    for (int i = 0; i < (int) bs.size(); ++i)
        if (i != b && bs[(size_t) i].active && !bs[(size_t) i].swapped) {
            order.push_back(i);
            longest = std::max(longest, bs[(size_t) i].p);
        }
    basalt::model::Result r = std::move(refused);
    if (order.empty() || positions <= longest) return r;
    std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return bs[(size_t) x].t0 > bs[(size_t) y].t0; });
    for (const int y : order) {
        if (!swap_out(y)) continue;
        r = pool_back(b, positions, b != 0);
        if (r.status != basalt::model::Status::Refused) break;
    }
    return r;
}

// A preempted slot back on the card when the pool backs its cells and its next window; false while it cannot.
bool SessionRuntime::swap_in(int b) {
    BSlot& sl = bs[(size_t) b];
    basalt::model::ModelSession& s = *sessions_[(size_t) b];
    const int64_t want = std::min<int64_t>(sl.p + s.max_window(), o.max_context);
    // idle conversations leave VRAM for it first (pool_back), as for any running slot
    if (pool_back(b, want, true).status == basalt::model::Status::Refused) return false;
    basalt::model::Result r = s.restore_cells(sl.swap, sl.p);
    basalt::core::RunningState rs;
    if (r.ok()) r = s.running_state(sl.p, false, rs);
    if (r.ok() && rs.bytes() != sl.swap_state.size()) r = {basalt::model::Status::Error, "the running state's size"};
    if (std::string e; r.ok() && !basalt::core::running_copy_in(rs, sl.swap_state.data(), e)) r = {basalt::model::Status::Error, e};
    if (r.ok()) r = s.running_restored(sl.p, sl.swap_state.data());
    if (r.ok() && (int64_t) sl.ids.size() >= sl.p) r = s.set_history(sl.ids.data(), sl.p);
    if (!r.ok()) {
        basalt::log::warn("basalt serve", "KV pool: slot %d could not resume (%s)", b, r.message.c_str());
        return false;
    }
    sl.swap.clear();
    sl.swap_state.clear();
    sl.swapped = false;
    basalt::log::info("basalt serve", "KV pool: slot %d resumes at %lld positions (%s)", b, (long long) sl.p, s.kv_pool_line().c_str());
    return true;
}
void SessionRuntime::sched_note() {
    int running = 0, swapped = 0;
    std::string which;
    for (size_t b = 0; b < bs.size(); ++b) {
        const BSlot& sl = bs[b];
        running += sl.active && !sl.swapped;
        if (sl.active && sl.swapped) {
            ++swapped;
            which += (which.empty() ? "" : ",") + std::to_string(b);
        }
    }
    if (running == sched_running_ && swapped == sched_swapped_) return;
    sched_running_ = running;
    sched_swapped_ = swapped;
    std::printf("INFO running=%d preempted=%d preemptions=%lld preempted_slots=%s\n", running, swapped, (long long) preempted_total_,
                which.empty() ? "-" : which.c_str());
    std::fflush(stdout);
}

// Every active slot's next window backed from the KV pool, the longest running first. Preempted slots resume first, oldest
// first, as the pool has room. A slot the pool cannot back preempts the newest running slot (its cells to RAM) and asks
// again; when nothing newer is left to preempt it sits out the round. When none can run, the newest such request ends
// (finish `room`): its conversation stays cached, so the next round's room comes from it.
bool SessionRuntime::next_batch_window() {
    struct InWindow {
        bool& on;
        const bool was;
        ~InWindow() { on = was; }
    } in_window{in_window_, in_window_};
    in_window_ = true;
    std::vector<int> order;
    for (int b = 0; b < (int) bs.size(); ++b)
        if (bs[(size_t) b].active) order.push_back(b);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return bs[(size_t) a].t0 < bs[(size_t) b].t0; });
    for (const int b : order) {   // preempted slots resume oldest first; a younger one waits behind an older one
        BSlot& sl = bs[(size_t) b];
        if (!sl.swapped) continue;
        if (sl.stop) {   // a stopped request ends without coming back (end_slot drops its swapped state and cache)
            end_slot(b, "cancel");
            continue;
        }
        if (!swap_in(b)) break;
    }
    std::vector<uint8_t> was = std::move(pool_ready_);
    pool_ready_.assign(bs.size(), 1);
    int ready = 0, newest = -1;
    for (const int b : order) {
        if (pipeline_slot_inflight(b)) {   // already backed before stage 0 and currently running on card 1
            ++ready;
            continue;
        }
        const BSlot& sl = bs[(size_t) b];
        if (!sl.active) continue;
        if (sl.swapped) {
            pool_ready_[(size_t) b] = 0;
            continue;
        }
        const int64_t want = std::min<int64_t>(sl.p + sessions_[(size_t) b]->max_window(), o.max_context);
        basalt::model::Result r = pool_back(b, want, true);
        // swap preemption: the newest running slot (younger than this one) gives its pages back, until this one fits
        for (auto it = order.rbegin(); r.status == basalt::model::Status::Refused && it != order.rend() && *it != b; ++it) {
            const BSlot& y = bs[(size_t) *it];
            if (!y.active || y.swapped) continue;
            // a job in flight on the split pipeline lands before a running slot gives its pages up: the job may hold that slot
            bool job_in_flight = false;
            for (int s = 0; s < (int) bs.size() && !job_in_flight; ++s) job_in_flight = pipeline_slot_inflight(s);
            if (!drain_split_pipeline()) return false;
            if (job_in_flight) {   // the landed job may have freed the room: ask again before a running slot is swapped out
                r = pool_back(b, want, true);
                if (r.status != basalt::model::Status::Refused) continue;
            }
            if (!y.active || !swap_out(*it)) continue;   // the drain may have ended this slot
            r = pool_back(b, want, true);
        }
        const bool waited = (size_t) b < was.size() && !was[(size_t) b];
        if (r.ok()) {
            if (waited) basalt::log::info("basalt serve", "KV pool: slot %d goes on at %lld positions", b, (long long) sl.p);
            ++ready;
            continue;
        }
        if (r.status != basalt::model::Status::Refused) {
            std::printf("ERR %s\n", r.message.c_str());
            return false;
        }
        if (sl.stop) {   // a stopped request that cannot run its window ends here
            end_slot(b, "cancel");
            continue;
        }
        pool_ready_[(size_t) b] = 0;
        newest = b;
        if (!waited) basalt::log::info("basalt serve", "KV pool: slot %d waits at %lld positions for room (%s)", b, (long long) sl.p,
                                       r.message.c_str());
    }
    if (ready == 0 && newest >= 0 && disk.writing_here()) return true;   // beside a write: its end may make room
    if (ready == 0 && newest >= 0) {
        basalt::log::warn("basalt serve", "KV pool: every running slot waits for room; slot %d's request ends at %lld positions",
                          newest, (long long) bs[(size_t) newest].p);
        end_slot(newest, "room");
        pool_ready_[(size_t) newest] = 1;
        std::fflush(stdout);
        sched_note();
        return true;
    }
    const bool ok = batch_round();
    sched_note();
    return ok;
}

// A request's prompt and first window backed from the KV pool before anything moves for it. A batch admission the pool
// cannot back, or one while running slots wait for room, answers BWAIT: the server keeps the request queued until a slot
// ends.
Flow SessionRequest::admit_room() {
    const int b = runtime_.solo_slot >= 0 ? runtime_.solo_slot : runtime_.admit_slot >= 0 ? runtime_.admit_slot : 0;
    const int cap = ppl != nullptr ? max_verify_window() : max_window();
    const int64_t want = std::min<int64_t>(n + cap, runtime_.o.max_context);
    const bool batch = runtime_.admit_slot >= 0;
    basalt::model::Result r;
    if (batch && rt_.pool_waiting() > 0) r = {basalt::model::Status::Refused, "running slots wait for room"};
    else r = rt_.pool_back(b, want, b != 0);
    if (batch && r.status == basalt::model::Status::Refused && rt_.pool_waiting() == 0) r = rt_.preempt_for(b, want, r);
    if (r.ok()) return Flow::proceed;
    if (r.status != basalt::model::Status::Refused) {
        std::printf("ERR %s\n", r.message.c_str());
        return Flow::error;
    }
    // nothing runs that could give room back and the idle conversations are out: the pool can never hold this prompt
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

// Each run of pad tokens takes the next picture's rows from the request's embeddings file.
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
    for (int64_t i = 0; bad.empty() && i < n;) {
        if (!is_pad(ids[(size_t) i])) { ++i; continue; }
        Block b;
        int32_t hdr[5] = {};
        if (manifest) {
            std::string handle;
            for (int c; (c = std::fgetc(ef)) != EOF && c != '\n';) {
                if (handle.size() >= 256) { bad = "bad media manifest"; break; }
                handle.push_back((char) c);
            }
            if (!bad.empty()) break;
            if (!rt_.media_cache.get(handle, b)) { bad = "media cache miss"; break; }
            hdr[1] = b.n_rows;
        } else {
            if (std::fread(hdr, sizeof(int32_t), 5, ef) != 5 || hdr[0] != kEmbeddingsMagic || hdr[1] < 1 || hdr[4] < 1 ||
                (expected_embd > 0 && (int64_t) hdr[4] != expected_embd)) { bad = "bad embeddings file"; break; }
        }
        int64_t run = 0;
        while (i + run < n && run < hdr[1] && ids[(size_t) (i + run)] == ids[(size_t) i]) ++run;
        if (hdr[1] != run || (i + run < n && ids[(size_t) (i + run)] == ids[(size_t) i])) { bad = "the prompt and its images do not match"; break; }
        b.at = i;
        if (!manifest) {
            if ((uint64_t) hdr[1] > (std::numeric_limits<size_t>::max)() / sizeof(float) / (uint64_t) hdr[4]) {
                bad = "bad embeddings file"; break;
            }
            b.n_rows = hdr[1];
            if (hdr[2] > 0 && hdr[3] > 0 && (int64_t) hdr[2] * hdr[3] == hdr[1]) b.grid = {hdr[2], hdr[3]};
            auto rows = std::make_shared<std::vector<float>>((size_t) hdr[1] * (size_t) hdr[4]);
            if (std::fread(rows->data(), sizeof(float), rows->size(), ef) != rows->size()) { bad = "short embeddings file"; break; }
            const int64_t grid[3] = {hdr[1], hdr[2], hdr[3]};
            b.hash = fnv1a(grid, sizeof grid);
            b.hash = fnv1a(rows->data(), rows->size() * sizeof(float), b.hash);
            b.rows = std::move(rows);
        }
        runtime_.req_imgs.push_back({i, b.hash});
        blocks_.push_back(std::move(b));
        i += run;
    }
    if (bad.empty() && manifest && std::fgetc(ef) != EOF) bad = "extra media manifest records";
    if (ef != nullptr) std::fclose(ef);
    if (bad.empty() && is_pad(ids[(size_t) (n - 1)])) bad = "the prompt must end with text";
    if (!bad.empty()) {
        std::printf("ERR %s\n", bad.c_str());
        std::fflush(stdout);
        return Flow::next;
    }
    return Flow::proceed;
}

// Positions at..to: text through the model's prompt path, or a short part before the last token as decode windows,
// pictures as rows, then the checkpoint of a turn or root part.
Flow SessionRequest::read_to(int64_t to) {
    if (at == read_from) rt_.prefault_during_prefill(n, rt_.active_slot());
    // A shorter admitted request can still owe its first windows. Give it a bounded turn before the parked read.
    if (at == read_from && resumed_partial && rt_.session().prefill_yieldable()) {
        if (!prompt_first_windows(rt_.bs, [&] { return runtime_.halted(); },
                                  [&] { return rt_.prompt_window_ready(); },
                                  [&] { return rt_.next_batch_window(); })) return Flow::error;
        if (runtime_.halted()) { cancelled = true; return Flow::quit; }
    }
    if (at == read_from)
        for (next_block_ = 0; next_block_ < blocks_.size() && blocks_[next_block_].at < at;) ++next_block_;
    const int fw = rt_.session().prompt_fold_window();
    if (fw > 1 && to == n - 1 && to > at && to - at <= kWindowReadMax && next_block_ >= blocks_.size() && ppl == nullptr) {
        // the slot reads it in the batch windows, its turn checkpoint after them; slot 0 too, being the solo session
        if (batch_first || (runtime_.slot0_solo() && runtime_.admit_slot == 0)) {
            batch_first = true;
            defer_read = at;
            fold_p0 = at;
            at = to;
            return Flow::proceed;
        }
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
        sl.cvec = runtime_.cvec_cached;
        sl.imgs = runtime_.imgs_below(runtime_.req_imgs, at);
        sl.checks = runtime_.checks;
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
    if (at < to && !rt_.pool_yield_read(rt_.active_slot(), n - at)) return Flow::error;
    bool after_image = false;
    const bool mixed_capable = rt_.session().prefill_mixed_images();
    const int64_t mixed_target = rt_.session().prefill_mixed_chunk_rows() > 0
                                     ? (int64_t) rt_.session().prefill_mixed_chunk_rows()
                                     : 16384;
    const bool cap_span = can_yield || blocks_.size() > 64;
    const bool one_part = to - at < rt_.session().prefill_between_min_rows();
    while (at < to) {
        const bool has_block_in_span = next_block_ < blocks_.size() && blocks_[next_block_].at < to &&
                                       blocks_[next_block_].at + blocks_[next_block_].n_rows <= to;
        const bool coalesce_mixed = mixed_capable && has_block_in_span &&
                                    (!cap_span || blocks_[next_block_].at - at < mixed_target);
        bool image = !coalesce_mixed && next_block_ < blocks_.size() && blocks_[next_block_].at == at;
        after_image = image;
        basalt::model::Result r;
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
            basalt::model::PrefillRequest pr;
            pr.tokens = ids32.data() + at;
            pr.n_tokens = (int) (end - at);
            pr.pos = at;
            pr.total_tokens = (int) (n - 1 - at);
            pr.rows_after = to - end;
            pr.more = end < n - 1;
            pr.images = spans.data();
            pr.n_images = (int) spans.size();
            pr.others = rt_.batch_running();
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
            {
                const basalt::core::trace::Scope cs(basalt::core::trace::Site::prefill_chunk);
                r = rt_.session().prefill_chunk(pr);
            }
            if (!runtime_.halted()) at = end;
        } else if (image) {
            const Block& b = blocks_[next_block_++];
            r = rt_.session().prefill_embeddings(b.rows->data(), b.n_rows, at, b.grid);
            at += b.n_rows;
        } else {
            const int64_t text_end = next_block_ < blocks_.size() ? std::min(to, blocks_[next_block_].at) : to;
            // a batch admission of a model that reads beside the windows reads one chunk of the canonical grid at a time (it
            // ends at the next multiple of the chunk), also with no slot decoding: a shorter request that arrives meanwhile
            // may still have it give way (BYIELD)
            const int cur = rt_.active_slot();
            const bool slot_idle = cur >= 0 && (size_t) cur < rt_.bs.size() && !rt_.bs[(size_t) cur].active;
            const PromptGridSlice gs = plan_prompt_grid(
                at, text_end,
                admission_gridded(rt_.batch_on(), runtime_.admit_slot, rt_.bs.size(), slot_idle, runtime_.o.prompt_cache),
                rt_.batch_running(), rt_.session().prefill_window_rows(), rt_.session().prefill_alone_rows(),
                rt_.session().prefill_beside_rows(), one_part);
            const int grid = gs.grid;
            const int64_t end = gs.end;
            basalt::model::PrefillRequest pr;
            pr.tokens = ids32.data() + at;
            pr.n_tokens = (int) (end - at);
            pr.pos = at;
            pr.total_tokens = (int) (n - 1 - at);
            pr.rows_after = to - end;
            pr.more = end < n - 1;
            if (gs.next_n > 0) {
                pr.next_tokens = ids32.data() + end;
                pr.next_n = gs.next_n;
            }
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
            basalt::model::PrefillYield give_way;
            pr.chunk_rows = (int) resumed_chunk;
            if (can_yield) {
                give_way.requested = [&](int read, int chunk_rows) {
                    return end - base - read > std::max<int64_t>(chunk_rows, kWindowReadMax) && yield_requested();
                };
                pr.yield = &give_way;
            }
            const auto start = end < text_end ? Clock::now() : Clock::time_point{};
            // beside running slots the chunk reads while their windows go on (read_beside); alone, or a chunk shorter than
            // the model reads beside, it reads at once and the windows run after it
            const bool beside = gs.beside;
            pr.between = gs.between;
            pr.others = rt_.batch_running();
            bool failed = false;
            {
                const basalt::core::trace::Scope cs(basalt::core::trace::Site::prefill_chunk);
                r = beside ? read_beside(pr, failed) : rt_.session().prefill_chunk(pr);
            }
            if (failed) return Flow::error;
            if (r.ok() && give_way.tokens > 0 && !runtime_.halted()) {
                at = base + give_way.tokens;
                return park_prompt(give_way.chunk_rows);
            }
            if (beside && r.ok()) progress_line("PP", end);
            if (!runtime_.halted()) {
                at = end;
                resumed_chunk = 0;
                // a shorter request waits (BYIELD): the read gives way at this chunk's end, its part kept in its slot
                if (r.ok() && grid > 0 && at < text_end && yield_admission()) return Flow::quit;
                if (r.ok() && at < text_end && !beside) {
                    if (!prompt_decode_windows(start, [&] { return rt_.read_window_ready(); },
                                               [&] { return rt_.next_batch_window(); })) return Flow::error;
                    if (!rt_.drain_split_pipeline()) return Flow::error;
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
            std::printf("ERR %s\n", r.message.c_str());
            return Flow::next;
        }
        if (!r.ok()) {
            basalt::log::error("basalt serve", "%s", r.message.c_str());
            std::printf("ERR %s\n", r.message.c_str());
            return Flow::error;
        }
        if (runtime_.halted()) { cancelled = true; return Flow::quit; }
        runtime_.pp_reached = std::max(runtime_.pp_reached, at);
        progress_line("PP", at);
        // The full projected block has landed. Keep the image and its state together.
        if (image && at < to && can_yield && n - 1 - at > kWindowReadMax && yield_requested()) return park_prompt(0);
    }
    if (part_checkpoint(to) &&
        !rt_.checkpoint_at(to, to == root_at ? ConvCheckpoint::kRoot : ConvCheckpoint::kTurnEnd, ids)) {
        std::printf("ERR saving a conversation checkpoint failed: %s\n", runtime_.err.c_str());
        return Flow::error;
    }
    if (after_image && can_yield && n - 1 - at > kWindowReadMax && !runtime_.halted() && yield_requested()) return park_prompt(0);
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
    std::thread worker([&] {   // (a session makes its own card current for a prompt read, on any thread)
        res = ses.prefill_chunk(req);
        done.store(true, std::memory_order_release);
    });
    basalt::model::batch_capture_held().store(true);
    struct Release {
        ~Release() { basalt::model::batch_capture_held().store(false); }
    } release;
    // each step: the running slots' round first, then the chunk takes the step's budget (model::step_tokens)
    auto& credit = basalt::model::beside_credit();
    credit.store(basalt::model::step_tokens(rt_.last_round_rows));
    basalt::model::beside_waiting().store(false);
    while (!done.load(std::memory_order_acquire)) {
        if (!failed && rt_.read_window_ready()) {
            // the next round once the chunk has spent most of this step's share (or waits for credit): its last slices
            // overlap the round
            if (!basalt::model::beside_waiting().load(std::memory_order_acquire) &&
                credit.load(std::memory_order_acquire) > basalt::model::step_tokens(rt_.last_round_rows) / 4) {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
                continue;
            }
            if (!rt_.next_batch_window()) failed = true;
            credit.fetch_add(basalt::model::step_tokens(rt_.last_round_rows));
            basalt::core::progress_beat();
        } else {
            credit.store(INT64_MAX / 2);   // nothing decodes: the chunk runs on unpaced
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
    }
    worker.join();
    credit.store(0);
    if (const int64_t k = reached.load(); k >= 0) runtime_.pp_reached = std::max(runtime_.pp_reached, k);
    return res;
}

// A batch admission's read gives way to a shorter waiting request when the server asks (BYIELD <slot>): the slot keeps the
// prompt read so far (cells and running state at `at`, a chunk boundary of the canonical grid), marked partial, and the
// same request goes on from there when it is admitted again (request_restore.cpp), reading the same chunks it would have.
bool SessionRequest::yield_admission() {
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
    sb.cvec = runtime_.cvec_cached;
    sb.cached = true;
    sb.partial = true;
    sb.partial_from0 = read_from == 0 || resumed_from0;
    sb.partial_prompt = ids32;
    sb.partial_imgs = runtime_.req_imgs;
    sb.checks = runtime_.checks;
    sb.idle_busy = runtime_.busy_now();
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
    while (at < to) {
        int keep = (int) std::min<int64_t>(fw, to - at);
        basalt::model::DecodeRequest d;
        d.tokens = ids32.data() + at;
        d.n_tokens = keep;
        d.pos = at;
        d.next_token = &pick;
        basalt::model::Result r = s->decode_window(d);
        if (r.ok()) r = s->decode_kept(&s, &keep, 1);
        if (!r.ok()) {
            basalt::log::error("basalt serve", "%s", r.message.c_str());
            std::printf("ERR %s\n", r.message.c_str());
            return Flow::error;
        }
        at += keep;
        runtime_.pp_reached = std::max(runtime_.pp_reached, at);
        progress_line("PP", at);
        if (runtime_.halted()) { cancelled = true; return Flow::quit; }
    }
    return Flow::proceed;
}

// ENC <image> <out> [<image> <out> ...]: one `ENC OK <n> <nx> <ny> <ms>` per image, or one `ENC ERR <message>`.
// ENCV <video> <out> [k=v ...] (a model that reads the shared preprocessor's patches): one `ENC OK <groups> <nx> <ny>
// <ms> <time,time,...>`, the file holding one record per two-frame group.
void SessionRuntime::enc_command(const std::string& cmd) {
    const bool video = cmd.rfind("ENCV ", 0) == 0;
    const bool retain = cmd.rfind("ENCM ", 0) == 0;
    std::vector<std::string> replies;
    std::string fail;
    const auto ms_since = [](Clock::time_point t) { return (int) std::chrono::duration<double, std::milli>(Clock::now() - t).count(); };
    const auto write_record = [&](std::FILE* fo, const std::vector<float>& rows, int n, basalt::model::ImageGrid grid) {
        const int32_t width = n > 0 ? (int32_t) (rows.size() / (size_t) n) : 0;
        const int32_t hdr[5] = {kEmbeddingsMagic, n, grid.nx, grid.ny, width};
        return std::fwrite(hdr, sizeof hdr, 1, fo) == 1 && std::fwrite(rows.data(), sizeof(float), rows.size(), fo) == rows.size();
    };
    if (video) {
        std::string vpath, opath;
        basalt::vision::VideoOptions vo;
        const basalt::vision::Geometry geo;
        vo.group_tokens = geo.max_tokens;
        basalt::vision::Video v;
        const auto te = Clock::now();
        if (!session().reads_patches()) fail = "this model reads no video";
        else if (!basalt::vision::parse_encv(cmd, vpath, opath, vo, fail)) {
        } else if (!basalt::vision::read_video(vpath, vo, v, fail)) {
        } else {
            std::vector<float> patches, rows;
            basalt::vision::patchify_video(v.frames, (int) v.indices.size(), v.canvas, geo, patches);
            std::vector<uint8_t>().swap(v.frames);   // release decoded RGB frames before group encoding
            const int groups = v.groups(), nx = v.canvas.w / 32, ny = v.canvas.h / 32;
            if (groups <= 0) {
                fail = "video has no frames";
            } else {
                const size_t per = patches.size() / (size_t) groups;
                std::FILE* fo = basalt::platform::open_file_utf8(opath, "wb");
                const int we = errno;                       // the code from the failed open, taken at the failing call
                if (!fo) fail = "cannot write " + opath + " (errno " + std::to_string(we) + ")";
                for (int gi = 0; fail.empty() && gi < groups; ++gi) {
                    const std::vector<float> part(patches.begin() + (ptrdiff_t) (gi * per), patches.begin() + (ptrdiff_t) ((gi + 1) * per));
                    const basalt::model::Result er = session().encode_patches(part, v.canvas.w, v.canvas.h, rows);
                    if (!er.ok()) fail = er.message;
                    else if (!write_record(fo, rows, nx * ny, {nx, ny})) fail = "short write to " + opath;
                }
                if (fo) std::fclose(fo);
                if (fail.empty())
                    replies.push_back("ENC OK " + std::to_string(groups) + " " + std::to_string(nx) + " " + std::to_string(ny) + " " +
                                      std::to_string(ms_since(te)) + " " +
                                      basalt::vision::times_text(basalt::vision::group_times(v.indices, v.fps)));
            }
        }
    } else {
        std::istringstream in(cmd);
        std::string word;
        in >> word;
        std::vector<std::string> words;
        while (in >> word) words.push_back(word);
        if (words.empty() || words.size() % 2 != 0) fail = "expected: ENC <image> <out> ...";
        for (size_t i = 0; i + 1 < words.size() && fail.empty(); i += 2) {
            std::vector<uint8_t> bytes;
            if (std::FILE* fi = basalt::platform::open_file_utf8(words[i], "rb")) {
                uint8_t buf[16384];
                for (size_t got = 0; (got = std::fread(buf, 1, sizeof buf, fi)) > 0;)
                    bytes.insert(bytes.end(), buf, buf + got);
                std::fclose(fi);
            }
            std::vector<float> rows;
            int rows_n = 0;
            basalt::model::ImageGrid grid;
            const auto te = Clock::now();
            const basalt::model::Result er = bytes.empty() ? basalt::model::Result{basalt::model::Status::Error, "cannot read the image " + words[i]}
                                                           : session().encode_image(bytes.data(), bytes.size(), rows, rows_n, grid);
            if (!er.ok()) { fail = er.message; break; }
            std::FILE* fo = basalt::platform::open_file_utf8(words[i + 1], "wb");
            const int we = errno;                           // the code from the failed open, before write_record/fclose touch it
            const bool ok = fo && write_record(fo, rows, rows_n, grid);
            if (fo) std::fclose(fo);
            if (!ok) { fail = "cannot write " + words[i + 1] + (fo ? "" : " (errno " + std::to_string(we) + ")"); break; }
            std::string handle;
            if (retain) {
                Block block;
                block.n_rows = rows_n;
                block.grid = grid;
                const int64_t dims[3] = {rows_n, grid.nx, grid.ny};
                block.hash = fnv1a(dims, sizeof dims);
                block.hash = fnv1a(rows.data(), rows.size() * sizeof(float), block.hash);
                block.rows = std::make_shared<const std::vector<float>>(std::move(rows));
                handle = media_cache.put(std::move(block));
            }
            replies.push_back("ENC OK " + std::to_string(rows_n) + " " + std::to_string(grid.nx) + " " + std::to_string(grid.ny) + " " +
                              std::to_string(ms_since(te)) + (handle.empty() ? "" : " media=" + handle));
        }
    }
    session().images_done();
    if (!fail.empty()) std::printf("ENC ERR %s\n", fail.c_str());
    else for (const std::string& r : replies) std::printf("%s\n", r.c_str());
    std::fflush(stdout);
}

}  // namespace

int run_session(CommonOptions& o, basalt::core::ModelFile& file, const basalt::model::ModelAdapter& adapter,
                basalt::model::Started& started) {
    std::string err;
    SessionRuntime runtime(o, file, err, started);
    const basalt::core::GpuLeftRunningExit left_running;
    runtime.pre_ = adapter.pretokenizer();
    runtime.pres_ = adapter.pretokenizers();
    return runtime.execute();
}

}  // namespace basalt::program::serve
