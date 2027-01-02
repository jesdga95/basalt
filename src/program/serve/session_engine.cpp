// src/program/serve/session_engine.cpp - the session server's start: its model and slots, the info lines, the memory
// commands, and run_session.
#include "prompt_window.hpp"
#include "session_runtime.hpp"
#include "basalt/platform/clock.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <sstream>
#include <utility>
#include <vector>

namespace basalt::program::serve {

int SessionRuntime::init_before_input() {
    if (sessions_.size() != (size_t) std::max(o.batch, 1)) {   // the start makes one per slot
        basalt::log::error("basalt serve", "the model has %zu sessions for %d slots", sessions_.size(), std::max(o.batch, 1));
        return 1;
    }
    // one policy for the solo windows and one for the batch windows, whose rounds cost differently; --reproducible
    // prices the windows by the prior shape alone, so the picks follow the drafts' outcomes
    const double off_card = session().off_card_expert_share();
    const int lookup = session().max_lookup_window();
    const bool timed = session().timed_windows() && !o.reproducible;
    const bool wide_solo = o.gpus.cards.size() == 1 && sessions_.size() == 1 && session().max_window() == 4 &&
                           lookup >= basalt::spec::DraftPolicy::kMaxT &&
                           session().measured_rounds() && session().copy_drafts();
    lookup_prompt_rows = wide_solo && !o.reproducible;
    lookup_full_series = session().full_series_only();
    policy.emplace(lookup, 0.03, timed, off_card, wide_solo);
    bpolicy.emplace(lookup, 0.03, timed, off_card, wide_solo);
    if (lookup_on()) sfx.emplace(std::max(1, o.suffix_draft), 64, (size_t) o.max_context + 4096, lookup_fill_cap());
    if (o.batch > 0) {
        bs.resize((size_t) o.batch);
        slot_sampling.resize((size_t) o.batch);
    }
    const bool value_eviction = o.conversation_cache_eviction == CommonOptions::ConversationEviction::Value;
    conversations.emplace((size_t) o.conversation_cache_mib << 20, (size_t) o.conversation_cache_slots,
                          value_eviction);
    conversations->on_drop([](const basalt::core::SavedConversation& gone, basalt::core::ConversationDrop cause) {
        basalt::log::info("basalt serve", "conversation cache: dropped a parked conversation of %zu tokens (%.0f MiB): %s",
                          gone.live.ids.size(), (double) gone.bytes() / 1048576.0, basalt::core::conversation_drop_text(cause));
    });
    if ((o.conversation_cache_mib > 0 || o.conversation_cache_disk_mib > 0) && value_eviction)
        basalt::log::info("basalt serve", "conversation cache: value eviction, the least expected prefill saved per MiB leaves first");
    // Parked conversations are the one host region here nothing else pins, so left alone the OS compresses them
    // and every restore is paid for in major faults.
    if (o.conversation_cache_page_lock) conversations->enable_default_lock();
    if (o.conversation_cache_disk_mib > 0) {
        const auto t0 = Clock::now();
        std::string text = "basalt conversation state " + model_.desc().arch + " vision_in_engine " + (o.vision_in_engine ? "1" : "0");
        if (const std::string rope = basalt::model::rope_flag_words(o.rope); !rope.empty()) text += " " + rope;
        disk.set_row_cells(session().disk_row_cells());
        if (o.prompt_cache <= 0) {
            basalt::log::warn("basalt serve", "conversation cache on disk off: --prompt-cache 0");
        } else {
            std::string extra;
            const bool extra_ok = session().disk_identity_extra(extra);
            if (!extra_ok) {
                basalt::log::warn("basalt serve", "conversation cache on disk off: an external input file cannot be identified");
            } else {
                if (!extra.empty()) text += " " + extra;
                const uint64_t identity = basalt::core::conversation_store_hash_file(
                    o.model, basalt::core::conversation_store_hash(text.data(), text.size(), 1));
                std::string de;
                if (!disk.open(o.conversation_cache_dir, identity, (uint64_t) o.conversation_cache_disk_mib << 20, de,
                               value_eviction)) {
                    basalt::log::warn("basalt serve", "conversation cache on disk off: %s", de.c_str());
                } else {
                    conversations->set_spill(true);
                    const auto st = disk.stats();
                    basalt::log::info("basalt serve", "conversation cache on disk: %s, %zu conversations of this model "
                                      "(%.2f GiB), budget %lld MiB, at most %lld MiB of RAM on their way to it, parks %s, "
                                      "indexed in %.0f ms", o.conversation_cache_dir.c_str(), st.files,
                                      (double) st.bytes / 1073741824.0,
                                      (long long) o.conversation_cache_disk_mib, (long long) o.conversation_cache_disk_queue_mib,
                                      park_mode_text(),
                                      std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
                }
            }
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
std::string SessionRuntime::identity_words() const {
    std::string ids;
    for (const basalt::model::GpuCards::Card& c : o.gpus.cards) {
        const int d = c.device;
        std::string bus;
        if (basalt::core::device_pci_bus_id(d, bus)) ids += (ids.empty() ? "" : ",") + bus;
    }
    const std::string quant = basalt::program::identify_pack(model_file).quant;
    return "quant=" + quant + " gpus=" + ids + " ";
}

int SessionRuntime::init_after_input() {
    if (!reserve_checkpoints()) return 1;
    for (auto& s : sessions_)
        if (const basalt::model::Result r = s->prepare(); !r.ok()) {
            basalt::log::error("basalt serve", "%s", r.message.c_str());
            return 1;
        }
    note_free_vram();
    start_guard();
    // whether the in-engine encoder reads video: FFmpeg found, for a model that reads the shared patches or its own
    if (o.vision_in_engine && (sessions_[0]->reads_patches() || sessions_[0]->reads_video())) std::printf("%s\n", basalt::vision::video_line().c_str());
    const bool yield_media = prefill_yields_media(sessions_[0]->prefill_yieldable(), o.batch, o.prompt_cache,
                                                  sessions_[0]->prefill_window_rows(), sessions_[0]->prefill_alone_rows());
    // a request that passes an encode has to be able to write before the rest of it
    const bool encode_yields = sessions_[0]->encode_turns() != basalt::model::ModelSession::EncodeTurns::None;
    std::printf("INFO %s media_cache=1 media_references=1%s%s\n", (identity_words() + sessions_[0]->info_words()).c_str(),
                encode_yields ? " encode_yields=1" : "", yield_media ? " prefill_yield_media=1" : "");
    // by these two the server weighs the pictures of a request that waits: a megapixel's tokens, and the most a picture makes
    if (encode_yields)
        std::printf("INFO image_tokens_mp=%d image_tokens_most=%d\n", sessions_[0]->image_tokens(1024, 1024), sessions_[0]->image_tokens(16384, 16384));
    kv_ceiling_note();
    std::printf("READY %lld stop\n", (long long) o.max_context);
    std::fflush(stdout);
    basalt::core::progress_at("idle");
    return 0;
}

void SessionRuntime::print_info() {
    // continuous: the slots are state slots over a KV pool; every request runs in a slot, a lone one too (its window is
    // the solo window), so no request moves between the solo session and a slot
    const bool continuous = o.batch > 0 && !sessions_[0]->kv_pool_line().empty();
    const std::string slots = o.batch > 0 ? " batch_slots=" + std::to_string(o.batch) + " slot_cache=" +
                                                std::to_string(o.prompt_cache > 0 ? 1 : 0) + " slot0_solo=1 solo_any_slot=1" +
                                                (continuous ? " continuous=1" : "") + (slot_logit_bias() ? " slot_bias=1" : "")
                                          : std::string();
    const std::string resident = o.resident_budget_given
        ? " resident_budget_requested_bytes=" + std::to_string(o.resident_budget) : std::string();
    std::printf("INFO logit_bias=%lld context=%lld spec=%d mtp_max=%d lookup=%d%s%s engine=" BASALT_VERSION "\n",
                (long long) n_vocab, (long long) o.max_context, o.spec, o.mtp_max_t, lookup_on() ? o.suffix_draft : 0,
                slots.c_str(), resident.c_str());
    std::printf("INFO prefix_min=%lld%s\n", (long long) prefix_min(), o.batch > 0 ? " left=1" : "");
}

bool SessionRuntime::prompt_window_ready() {
    if (halted() || !batch_on()) return false;
    std::lock_guard<std::mutex> lk(in_mu);
    return prompt_window_queue(in_lines, bs);
}

/// A window during a prompt read, beside a chunk or between two (prompt_read_queue).
bool SessionRuntime::read_window_ready() {
    if (halted() || !batch_on()) return false;
    answer_left();
    std::lock_guard<std::mutex> lk(in_mu);
    return prompt_read_queue(in_lines, bs);
}

bool SessionRuntime::beside_window_ready() {
    if ((halted() && !(stop_req.load() && !stdin_lost.load() && !ram_stopped())) || !batch_on()) return false;
    std::lock_guard<std::mutex> lk(in_mu);
    return prompt_read_queue(in_lines, bs);
}

// VRAM <mib>: the session leaves that much free from now on; VRAM alone: the start's reserve.  One reply line.
bool SessionRuntime::vram_command(const std::string& cmd, std::string& e, bool, std::string* reply) {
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

void SessionRuntime::sleep_command(bool down, std::string& e, std::string& reply) {
    int64_t slots = -1;
    if (const basalt::model::Result r = session().set_low_memory(down, slots); !r.ok()) {
        e = r.message;
        return;
    }
    model_reply(-1, slots, &reply);
}

bool SessionRuntime::experts_command(const std::string& cmd, std::string& e, std::string* reply) {
    std::istringstream in(cmd.substr(std::strlen("EXPERTS")));
    std::string op;
    if (!(in >> op) || (op != "RELEASE" && op != "RELOAD" && op != "STATUS")) {
        e = "EXPERTS: expected RELEASE, RELOAD or STATUS";
        return false;
    }
    if (op == "STATUS") {
        std::string body = "EXPERTS ok action=status cards=";
        const auto cards = session().experts_by_card();
        bool first = true;
        for (const auto& c : cards) {
            if (!c.capacity_bytes && !c.released_bytes && c.slots <= 0) continue;
            if (!first) body += ";";
            first = false;
            char item[160];
            std::snprintf(item, sizeof item, "%d:%lld:%llu:%llu:%llu:%lld:%lld", c.device, (long long) c.slots,
                          (unsigned long long) c.bytes, (unsigned long long) c.capacity_bytes,
                          (unsigned long long) c.released_bytes, (long long) c.resident_experts,
                          (long long) c.released_experts);
            body += item;
        }
        if (first) body += "none";
        body += "\n";
        if (reply != nullptr) *reply = body;
        else { std::fputs(body.c_str(), stdout); std::fflush(stdout); }
        return true;
    }
    int gpu = -1;
    if (in >> gpu) {
        if (gpu < -1) { e = "EXPERTS: gpu must be -1 (all) or a CUDA device id"; return false; }
    }
    int64_t mib = -1;   // release MiB; -1 releases the whole tier
    if (op == "RELEASE" && in >> mib) {
        if (mib < -1) { e = "EXPERTS: release_mib must be -1 (all) or non-negative"; return false; }
    }
    int64_t warm_mib = -1;   // warm host-RAM budget in MiB; -1 warms every released expert
    if (op == "RELEASE" && in >> warm_mib) {
        if (warm_mib < -1) { e = "EXPERTS: warm_mib must be -1 (all) or non-negative"; return false; }
    }
    std::string extra;
    if (in >> extra) { e = "EXPERTS: too many arguments"; return false; }
    basalt::model::ExpertMoveResult out;
    const basalt::model::Result r = op == "RELEASE"
        ? session().release_experts(gpu, mib < 0 ? -1 : (mib << 20), warm_mib < 0 ? -1 : (warm_mib << 20), out)
        : session().reload_experts(gpu, out);
    if (!r.ok()) { e = r.message; return false; }
    char line[192];
    std::snprintf(line, sizeof line, "EXPERTS ok action=%s gpu=%d bytes=%lld experts=%lld\n",
                  op == "RELEASE" ? "release" : "reload", gpu, (long long) out.bytes, (long long) out.experts);
    if (reply != nullptr) *reply = line;
    else { std::fputs(line, stdout); std::fflush(stdout); }
    return true;
}

int run_session(CommonOptions& o, basalt::core::ModelFile& file, const basalt::model::ModelAdapter& adapter,
                basalt::model::Started& started) {
    basalt::core::progress_at("starting the session");
    std::string err;
    SessionRuntime runtime(o, file, err, started);
    const basalt::core::GpuLeftRunningExit left_running;
    runtime.pre_ = adapter.pretokenizer();
    runtime.pres_ = adapter.pretokenizers();
    return runtime.execute();
}

}  // namespace basalt::program::serve
