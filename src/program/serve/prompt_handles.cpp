// src/program/serve/prompt_handles.cpp - prompts held by handle, and what the idle slots hold of them (the slots).
#include "prefix_anchor.hpp"
#include "prompt_parts.hpp"
#include "state.hpp"

#include <sstream>

namespace basalt::program::serve {

const std::vector<int32_t>* Runtime::idle_ids(int b) const {
    if (b < 0 || (size_t) b >= bs.size() || bs[(size_t) b].active) return nullptr;
    // slot 0 beside a solo session holds that session's conversation in place
    if (b == 0 && slot0_solo() && live_ok && !live.empty()) return &live;
    return bs[(size_t) b].cached && !bs[(size_t) b].ids.empty() ? &bs[(size_t) b].ids : nullptr;
}

std::vector<Runtime::SlotMeet> Runtime::slot_meets(const std::vector<int32_t>& prompt, bool media, uint64_t want_adapter) const {
    std::vector<SlotMeet> out(bs.size());
    const auto bytes = [this](int32_t id) { return token_bytes(id); };
    const int64_t n = (int64_t) prompt.size();
    const int64_t first_media = media ? first_media_pad(prompt.data(), n, o.image_pad_id, o.video_pad_id) : -1;
    for (size_t b = 0; b < bs.size(); ++b) {
        const std::vector<int32_t>* h = idle_ids((int) b);
        if (h == nullptr) continue;
        out[b].held = (int64_t) h->size();
        const bool solo0 = b == 0 && slot0_solo() && live_ok && !live.empty();
        // A slot holding another adapter's KV, a salted prefix, or an empty-SWA sparse MongrelKV injection
        // cannot be matched by unsalted PMATCH/LEFT: keep `held` real but report match 0.
        const uint64_t slot_ad = solo0 ? solo_adapter() : bs[b].adapter;
        const std::string& slot_salt = solo0 ? solo_cache_salt() : bs[b].cache_salt;
        const bool slot_sparse = solo0 ? solo_swa_sparse() : bs[b].swa_sparse;
        if (slot_ad != want_adapter || !slot_salt.empty() || slot_sparse) continue;
        const int64_t shared = shared_start(prompt.data(), n, h->data(), (int64_t) h->size());
        int64_t match = slot_cover(prompt.data(), n, h->data(), (int64_t) h->size(), shared,
                                   !media && text_tokenizer_note.empty(), bytes);
        const auto& himgs = solo0 ? live_imgs : bs[b].imgs;
        if (media && first_media >= 0 && text_tokenizer_note.empty() && match < n - 1) {
            const HeldMeet m = meet_held(prompt.data(), n, h->data(), (int64_t) h->size(), true, bytes);
            if (respell_keeps_pads(prompt.data(), h->data(), m, !himgs.empty(), o.image_pad_id, o.video_pad_id))
                match = std::max(match, std::min(m.held, n - 1));
        }
        // a checkpoint the prompt continues: the slot's canonical history, past the reply the model wrote in tokens
        // the client never sends back (its thinking), so the ids part but the bytes of the reply do not.  Counted only
        // inside what the slot's ids share, so a system prompt both conversations start with names neither.
        const auto& cks = solo0 ? checks : bs[b].checks;
        for (auto it = cks.rbegin(); it != cks.rend(); ++it) {
            const ConvCheckpoint& c = *it;
            const int64_t cl = (int64_t) c.ids.size();
            // a prompt that parts from the conversation inside a message is another version of it: where its start can be
            // copied into another slot, it names this one no more than a shared system prompt does, and both are kept
            if (is_stride(c) && checkpoint_copies((int) b, cl)) continue;
            if (cl > match && cl <= shared && cl < n &&
                basalt::core::conversation_ids_equal(c.ids.data(), c.ids.size(), prompt.data()))
                match = cl;
            // the restore respells a reply sent back in other tokens against the slot's checkpoints too
            // (Request::respell_prompt): the slot meets the prompt there, not only at the ids before that reply
            else if (cl > match && cl > shared && shared > 0 && !media && c.imgs.empty() &&
                     text_tokenizer_note.empty()) {
                const HeldMeet m = meet_held(prompt.data(), n, c.ids.data(), cl, true, bytes);
                if (m.respelled() && respell_cap(respell_grown(m, n), n, 1, slot_context((int) b), false) > 0)
                    match = cl;
            }
        }
        out[b].match = n > 0 ? std::min(match, n - 1) : 0;
        out[b].turn = !media && match > 0 && match < out[b].held &&
                      (basalt::core::conversation_keeps_latest_turn(cks, match) ||
                       basalt::core::conversation_keeps_anchor(cks, match));
    }
    return out;
}

uint64_t Runtime::hold_prompt(HeldPrompt&& p) {
    std::lock_guard<std::mutex> lk(gent_mu);
    const uint64_t handle = ++gent_seq;
    while (prompts.size() >= prompts_cap()) prompts.erase(prompts.begin());   // a request that never freed its prompt
    prompts[handle] = std::move(p);
    return handle;
}

void Runtime::take_prompt_ids(const std::string& cmd) {
    HeldPrompt p;
    const char* at = cmd.c_str() + 7;
    while (*at == ' ') ++at;
    if (std::strncmp(at, "img", 3) == 0) {
        p.media = true;
        at += 3;
    }
    std::vector<int64_t> v;
    std::string pe;
    if (!cli::parse_i64_list(at, v, pe)) {
        std::printf("PROMPT ERR bad request: %s\n", pe.c_str());
        std::fflush(stdout);
        return;
    }
    p.ids.assign(v.begin(), v.end());
    const size_t n = p.ids.size();
    const uint64_t handle = hold_prompt(std::move(p));
    std::printf("PROMPT %llu %zu\n", (unsigned long long) handle, n);
    std::fflush(stdout);
}

void Runtime::prompt_free_input(const std::string& cmd) {
    const uint64_t handle = std::strtoull(cmd.c_str() + 6, nullptr, 10);
    {
        std::lock_guard<std::mutex> lk(gent_mu);
        const auto it = prompts.find(handle);
        uint64_t replacement = 0;
        if (it != prompts.end()) {
            const auto again = std::find_if(prompts.begin(), prompts.end(), [&](const auto& p) {
                return p.first != handle && p.second.media == it->second.media && p.second.ids == it->second.ids;
            });
            if (again != prompts.end()) replacement = again->first;
            prompts.erase(it);
        }
        if (handle != 0) freed_partial_owners_.emplace_back(handle, replacement);
    }
    std::lock_guard<std::mutex> lk(in_mu);
    in_cv.notify_one();
}

void Runtime::drain_partial_releases() {
    std::vector<std::pair<uint64_t, uint64_t>> released;
    {
        std::lock_guard<std::mutex> lk(gent_mu);
        if (freed_partial_owners_.empty()) return;
        released.swap(freed_partial_owners_);
    }
    // A read that gave way waits in its slot for the request holding `partial_owner`. Once that prompt is freed the
    // request has gone, unless it holds the same prompt again under a new handle (after a wait for KV room) and
    // the read waits for that one. Else the part read stays as the slot's idle conversation, for the pool to take.
    for (const auto& [handle, replacement] : released) {
        for (BSlot& sl : bs) {
            if (!sl.partial || sl.partial_owner == 0 || sl.partial_owner != handle) continue;
            if (replacement != 0) sl.partial_owner = replacement;
            else sl.end_partial();
        }
    }
}

// The adapter whose slots a PMATCH line's request can go on in, as its GEN line resolves the name: without one it is the
// engine's unnamed adapter, where it has one. A decode-only vector's prompts are the base model's.
uint64_t Runtime::match_adapter(const std::string& words) {
    std::istringstream rest(words);
    std::string tok, name;
    while (rest >> tok)
        if (tok.rfind("adapter=", 0) == 0) name = tok.substr(8);
    bool known = false;
    const uint64_t id = adapter_id(name, known);
    if (!known) return kNoAdapter;
    return adapter_decode_only(id) ? 0 : id;
}

void Runtime::prompt_command(const std::string& cmd) {
    if (cmd.rfind("PFREE ", 0) == 0) {
        prompt_free_input(cmd);
        drain_partial_releases();
        return;
    }
    drain_partial_releases();
    char* end = nullptr;
    const uint64_t handle = std::strtoull(cmd.c_str() + 6, &end, 10);
    const uint64_t want_adapter = match_adapter(end);
    HeldPrompt p;
    {
        std::lock_guard<std::mutex> lk(gent_mu);
        const auto it = prompts.find(handle);
        if (it == prompts.end()) {
            std::printf("ERR the held prompt is gone\n");
            std::fflush(stdout);
            return;
        }
        p = it->second;
    }
    std::string reply = "PMATCH " + std::to_string((unsigned long long) handle);
    for (const SlotMeet& m : slot_meets(p.ids, p.media, want_adapter))
        reply += " " + std::to_string((long long) m.match) + ":" + std::to_string((long long) m.held) +
                 (m.turn ? ":turn" : "");
    std::printf("%s\n", reply.c_str());
    std::fflush(stdout);
}

void Runtime::left_command(const std::string& cmd) {
    char* end = nullptr;
    const uint64_t handle = std::strtoull(cmd.c_str() + 5, &end, 10);
    const uint64_t want_adapter = match_adapter(end);
    HeldPrompt p;
    {
        std::lock_guard<std::mutex> lk(gent_mu);
        const auto it = prompts.find(handle);
        if (it == prompts.end()) return;   // its request is over
        p = it->second;
    }
    int64_t held = 0;
    for (const SlotMeet& m : slot_meets(p.ids, p.media, want_adapter)) held = std::max(held, m.match);
    if (conversations && !p.media && want_adapter != kNoAdapter)
        held = std::max(held, conversations->best(p.ids, {}, want_adapter).tokens);
    std::printf("LEFT %llu %lld\n", (unsigned long long) handle, (long long) held);
    std::fflush(stdout);
}

void Runtime::answer_left() {
    std::vector<std::string> asked;
    {
        std::lock_guard<std::mutex> lk(in_mu);
        for (auto it = in_lines.begin(); it != in_lines.end();) {
            if (it->rfind("LEFT ", 0) != 0) { ++it; continue; }
            asked.push_back(std::move(*it));
            it = in_lines.erase(it);
        }
    }
    for (const std::string& cmd : asked) left_command(cmd);
}

void Runtime::prompt_heads(const std::string& cmd) {
    std::istringstream input(cmd);
    std::string name, own_word, others, extra;
    input >> name >> own_word >> others;
    auto number = [](const std::string& word, uint64_t& value) {
        if (word.empty() || word.find_first_not_of("0123456789") != std::string::npos) return false;
        char* end = nullptr;
        errno = 0;
        value = std::strtoull(word.c_str(), &end, 10);
        return errno == 0 && end == word.c_str() + word.size() && value != 0;
    };
    uint64_t handle = 0;
    std::vector<uint64_t> candidates;
    bool valid = name == "PHEAD" && number(own_word, handle) && !(input >> extra);
    for (size_t at = 0; valid && at < others.size();) {
        const size_t comma = others.find(',', at);
        uint64_t candidate = 0;
        valid = number(others.substr(at, comma == std::string::npos ? comma : comma - at), candidate) &&
                candidates.size() < prompts_cap();
        if (!valid) break;
        candidates.push_back(candidate);
        if (comma == std::string::npos) break;
        at = comma + 1;
        if (at == others.size()) valid = false;
    }
    if (!valid) {
        std::printf("PHEAD ERR bad request: expected a prompt handle and a bounded list of handles\n");
        std::fflush(stdout);
        return;
    }
    std::string reply = "PHEAD " + std::to_string(handle);
    {
        std::lock_guard<std::mutex> lock(gent_mu);
        const auto own = prompts.find(handle);
        for (const uint64_t candidate : candidates) {
            const auto other = prompts.find(candidate);
            int64_t shared = 0;
            if (own != prompts.end() && other != prompts.end() && handle != candidate)
                shared = shared_start(own->second.ids.data(), (int64_t) own->second.ids.size(),
                                      other->second.ids.data(), (int64_t) other->second.ids.size());
            reply += " " + std::to_string(candidate) + ":" + std::to_string(shared);
        }
    }
    std::printf("%s\n", reply.c_str());
    std::fflush(stdout);
}

}  // namespace basalt::program::serve
