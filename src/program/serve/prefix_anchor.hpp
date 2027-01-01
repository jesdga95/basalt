// src/program/serve/prefix_anchor.hpp - a held conversation met against a prompt (header-only, CPU).
//
// A conversation a session holds is the prompt it read, then every token the model wrote. The model can write a text
// in other pieces than the tokenizer cuts it into (two ids where the tokenizer makes one); a client that sends the
// reply back unchanged is tokenized canonically, so the prompt stops matching the held ids inside the reply although
// the bytes agree. `meet_held` finds that case: the held ids past the common prefix spell exactly the bytes of the
// prompt's next tokens and end on a prompt token boundary, so the held ids stand for those tokens.
#pragma once

#include <algorithm>
#include <cstdint>
#include <string_view>
#include <vector>

namespace basalt::program::serve {

/// How a held sequence meets a prompt.
struct HeldMeet {
    int64_t held = 0;     ///< the tokens of the held sequence the prompt continues; 0: it does not
    int64_t resume = 0;   ///< where the prompt's own tokens go on after them
    bool exact = false;   ///< the held ids are the prompt's first tokens as they are
    bool respelled() const { return held > 0 && !exact; }
};

/// Whether `id` is a configured image or video pad token (`< 0` disables that pad).
inline bool is_media_pad(int64_t id, int64_t image_pad, int64_t video_pad) {
    return (image_pad >= 0 && id == image_pad) || (video_pad >= 0 && id == video_pad);
}

/// Position of the first configured image or video pad token in `ids[0..n)`, or `-1` when none is found.
template <class Token>
inline int64_t first_media_pad(const Token* ids, int64_t n, int64_t image_pad, int64_t video_pad) {
    if (image_pad < 0 && video_pad < 0) return -1;
    for (int64_t i = 0; i < n; ++i)
        if (is_media_pad((int64_t) ids[i], image_pad, video_pad)) return i;
    return -1;
}

/// `bytes(id)` is the raw bytes a token stands for (empty when it has none). An exact prefix meets a prompt only when it is
/// shorter than it: the prompt's last token always starts the first window. With `respell` false only an exact
/// prefix meets the prompt. The held ids past the common prefix are walked as a byte stream against the prompt's,
/// at any length: a prompt token may span held ids and the other way, but an id without bytes meets only its
/// equal at a token boundary on both sides.
template <class Bytes>
HeldMeet meet_held(const int32_t* prompt, int64_t n, const int32_t* held, int64_t h, bool respell, Bytes bytes,
                   int64_t* shared = nullptr) {
    if (shared) *shared = 0;
    if (h < 1 || n < 1) return {};
    const int64_t k = std::mismatch(held, held + std::min(h, n), prompt).first - held;
    if (shared) *shared = k;
    if (k == h) return h < n ? HeldMeet{h, h, true} : HeldMeet{};
    if (!respell || k == 0) return {};
    int64_t i = k, j = k;
    size_t ioff = 0, joff = 0;
    while (i < h) {
        if (j >= n) return {};
        // Past a word in other pieces the two go on with the same ids, turn markers without bytes among them, up to the
        // next such word: compared in one run, or each turn would look up the bytes of the whole conversation.
        if (ioff == 0 && joff == 0 && held[i] == prompt[j]) {
            const int64_t same = std::mismatch(held + i, held + i + std::min(h - i, n - j), prompt + j).first - (held + i);
            i += same;
            j += same;
            continue;
        }
        const std::string_view hb = bytes(held[i]);
        const std::string_view pb = bytes(prompt[j]);
        if (hb.empty() || pb.empty()) return {};   // an id without bytes meets only itself
        const size_t take = std::min(hb.size() - ioff, pb.size() - joff);
        if (hb.compare(ioff, take, pb.data() + joff, take) != 0) return {};
        ioff += take;
        joff += take;
        if (ioff == hb.size()) {
            ioff = 0;
            ++i;
        }
        if (joff == pb.size()) {
            joff = 0;
            ++j;
        }
    }
    if (joff != 0 || j >= n) return {};
    return {h, j, false};
}

/// Answer tokens after respelling, or zero to keep the admitted prompt. Only a pass asking for all remaining
/// room with clipping enabled can give any of it up. A thinking budget or a fixed answer must still fit in full.
inline int64_t respell_cap(int64_t grown, int64_t n, int64_t want, int64_t ctx, bool clip) {
    if (grown <= n) return want;
    if (ctx <= 8 || grown >= ctx - 8) return 0;
    const int64_t room = ctx - 8 - grown;
    if (want <= room) return want;
    return clip && want == ctx - 8 - n ? room : 0;
}

/// The tokens the prompt grows to when the candidate's held ids stand for them: the held span, then the prompt's
/// own tokens from the boundary.
inline int64_t respell_grown(const HeldMeet& candidate, int64_t n) { return candidate.held + n - candidate.resume; }

/// Why a candidate cannot stand as the respell: `Shorter` - a longer or equal spelling already stands;
/// `NoRoom` - the context leaves the answer no room; `PastCells` - the cells run out. The cells are judged last, so
/// `PastCells` is the cells alone - the read writes K/V up to the grown length and backs nothing of its own.
enum class RespellRefusal { Eligible, Shorter, NoRoom, PastCells };

inline RespellRefusal respell_refusal(const HeldMeet& candidate, const HeldMeet& best, int64_t n, int64_t want,
                                      int64_t ctx, bool clip, int64_t backed) {
    if (candidate.held <= best.held) return RespellRefusal::Shorter;
    const int64_t grown = respell_grown(candidate, n);
    if (!respell_cap(grown, n, want, ctx, clip)) return RespellRefusal::NoRoom;
    if (grown > backed) return RespellRefusal::PastCells;
    return RespellRefusal::Eligible;
}

// Keep the longest eligible spelling and its answer cap together. An ineligible longer prefix cannot hide a shorter one.
inline bool respell_offer(const HeldMeet& candidate, int64_t n, int64_t want, int64_t ctx, bool clip,
                         int64_t backed, HeldMeet& best, int64_t& best_cap) {
    if (respell_refusal(candidate, best, n, want, ctx, clip, backed) != RespellRefusal::Eligible) return false;
    best = candidate;
    best_cap = respell_cap(respell_grown(candidate, n), n, want, ctx, clip);
    return true;
}

/// The ids two sequences share from the start.
inline int64_t shared_start(const int32_t* a, int64_t an, const int32_t* b, int64_t bn) {
    const int64_t lim = std::min(an, bn);
    return lim > 0 ? std::mismatch(a, a + lim, b).first - a : 0;
}

/// The ids a prompt shares with a held conversation whose next picture it lacks while it still has a later one: its client
/// took the picture out of the history. -1: they part elsewhere, in a message before that picture's or behind the pictures.
/// `turn_token` opens a message.
template <class Image>
int64_t picture_left_out(const std::vector<int32_t>& prompt, const std::vector<Image>& imgs, const std::vector<int32_t>& held,
                         const std::vector<Image>& held_imgs, int64_t turn_token) {
    const int64_t shared = shared_start(prompt.data(), (int64_t) prompt.size(), held.data(), (int64_t) held.size());
    size_t i = 0;
    while (i < held_imgs.size() && i < imgs.size() && held_imgs[i].start < shared && held_imgs[i] == imgs[i]) ++i;
    const auto stays = [&](const Image& later) {
        return std::any_of(imgs.begin(), imgs.end(), [&](const Image& image) { return image.hash == later.hash; });
    };
    if (i == held_imgs.size() || std::none_of(held_imgs.begin() + (std::ptrdiff_t) i + 1, held_imgs.end(), stays)) return -1;
    const int64_t at = std::min(shared, held_imgs[i].start);
    const auto picture = held.begin() + held_imgs[i].start;
    return std::find(held.begin() + at, picture, turn_token) == picture ? at : -1;
}

/// Whether the pictures a held conversation read are the first of a prompt's, in their order. Their places may differ:
/// a reply in other pieces moves what comes after it.
template <class Image>
bool leads_pictures(const std::vector<Image>& held, const std::vector<Image>& prompt) {
    return held.size() <= prompt.size() &&
           std::equal(held.begin(), held.end(), prompt.begin(), [](const Image& a, const Image& b) { return a.hash == b.hash; });
}

/// Whether the media pad tokens of a respelled held prefix are pictures of both: as many as in the prompt's tokens it
/// stands for, and none when the held conversation read no picture (`pictures`).
inline bool respell_keeps_pads(const int32_t* prompt, const int32_t* held, const HeldMeet& meet, bool pictures,
                               int64_t image_pad, int64_t video_pad) {
    if (!meet.respelled() || (image_pad < 0 && video_pad < 0)) return true;
    const auto pad = [&](int32_t id) { return is_media_pad(id, image_pad, video_pad); };
    const auto of_held = std::count_if(held, held + meet.held, pad);
    return (pictures || of_held == 0) && of_held == std::count_if(prompt, prompt + meet.resume, pad);
}

/// Whether the held ids from `k` on spell the bytes of the prompt's tokens from `k` on: the model wrote the start of
/// the prompt in other pieces than the tokenizer cuts it into (a reply the client sends back), so the ids part where
/// the bytes agree.  The prompt may end inside the held ids' last token, or run on past them into the next message.
template <class Bytes>
bool spells_the_prompt(const int32_t* prompt, int64_t n, const int32_t* held, int64_t h, int64_t k, Bytes bytes) {
    int64_t hi = k;
    size_t hoff = 0;
    for (int64_t j = k; j < n; ++j) {
        const std::string_view pb = bytes(prompt[j]);
        if (pb.empty()) return false;
        size_t po = 0;
        while (po < pb.size()) {
            if (hi == h) return true;                       // the held ids end inside this prompt token
            const std::string_view hb = bytes(held[hi]);
            if (hb.empty()) return false;
            const size_t take = std::min(hb.size() - hoff, pb.size() - po);
            if (hb.compare(hoff, take, pb.data() + po, take) != 0) return false;
            po += take;
            hoff += take;
            if (hoff == hb.size()) {
                hoff = 0;
                ++hi;
            }
        }
    }
    return true;                                            // the prompt ends inside (or at) the held ids: they spell it
}

/// The prompt tokens a slot's held conversation continues: the ids the two share from the start when the slot's
/// conversation goes on as this prompt (its reply the client sent back, cut into other pieces - `meet_held`, or the
/// bytes of its tail spelling the prompt's; `shared` is the ids the two share), else 0 - two conversations that share
/// a system prompt continue nothing of each other.  Never the prompt's last token, which starts the first window.
template <class Bytes>
int64_t slot_cover(const int32_t* prompt, int64_t n, const int32_t* held, int64_t h, int64_t shared, bool respell,
                   Bytes bytes) {
    if (n <= 0 || h <= 0) return 0;
    const HeldMeet m = meet_held(prompt, n, held, h, respell, bytes);
    if (m.held > 0) return std::min(m.held, n - 1);
    if (shared >= n) return n - 1;                          // the prompt is the start of the slot's conversation
    if (respell && shared > 0 && spells_the_prompt(prompt, n, held, h, shared, bytes)) return std::min(shared, n - 1);
    return 0;
}

/// The prompt with the held ids standing for the tokens they spell: the held sequence, then the prompt from `m.resume`.
template <class Out>
void splice_held(const int32_t* held, const HeldMeet& m, const int32_t* prompt, int64_t n, std::vector<Out>& out) {
    std::vector<Out> next;
    next.reserve((size_t) (m.held + n - m.resume));
    next.insert(next.end(), held, held + m.held);
    next.insert(next.end(), prompt + m.resume, prompt + n);
    out.swap(next);
}

}  // namespace basalt::program::serve
