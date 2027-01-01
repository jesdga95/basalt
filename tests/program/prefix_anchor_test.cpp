// tests/program/prefix_anchor_test.cpp - a held conversation met against a prompt: the model's own pieces stand for
// the bytes the prompt spells (header-only, CPU).
#include "program/serve/prefix_anchor.hpp"
#include "basalt/core/conversation_cache.hpp"

#include <climits>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

using basalt::program::serve::HeldMeet;
using basalt::program::serve::leads_pictures;
using basalt::program::serve::meet_held;
using basalt::program::serve::picture_left_out;
using basalt::program::serve::respell_cap;
using basalt::program::serve::respell_keeps_pads;
using basalt::program::serve::shared_start;
using basalt::program::serve::slot_cover;
using basalt::program::serve::splice_held;
using Ids = std::vector<int32_t>;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}
// ids 1-9 spell bytes; 3 is "ab", what the tokenizer makes of a+b; 10 and 11 open a prompt; 12 is a picture's id, no bytes
const std::map<int32_t, std::string> kBytes = {{1, "a"}, {2, "b"}, {3, "ab"}, {4, "<end>"}, {5, "\n"}, {6, "c"}, {7, "\n\n"},
                                               {10, "<sys>"}, {11, "hi"}};
std::string_view bytes(int32_t id) {
    const auto it = kBytes.find(id);
    return it == kBytes.end() ? std::string_view() : std::string_view(it->second);
}
HeldMeet meet(const Ids& prompt, const Ids& held, bool respell = true) {
    return meet_held(prompt.data(), (int64_t) prompt.size(), held.data(), (int64_t) held.size(), respell, bytes);
}
int64_t cover(const Ids& prompt, const Ids& held, bool respell = true) {
    return slot_cover(prompt.data(), (int64_t) prompt.size(), held.data(), (int64_t) held.size(),
                      shared_start(prompt.data(), (int64_t) prompt.size(), held.data(), (int64_t) held.size()),
                      respell, bytes);
}
}  // namespace

int run_prefix_anchor_test() {
    {
        const Ids held = {10, 11, 1, 2}, prompt = {10, 11, 6, 4, 5};
        int64_t shared = -1;
        const auto m = meet_held(prompt.data(), 5, held.data(), 4, true, bytes, &shared);
        check(!m.held && shared == 2, "a refused continuation still reports its shared ID prefix");
        meet_held(prompt.data(), 5, nullptr, 0, true, bytes, &shared);
        check(shared == 0, "empty history clears the shared length");
    }
    {   // the model wrote a, b; the prompt reads ab: the slot's ids stand for the prompt's
        const Ids held = {10, 11, 1, 2}, prompt = {10, 11, 3, 4, 5, 6};
        const HeldMeet m = meet(prompt, held);
        check(m.held == 4 && m.resume == 3 && m.respelled(), "the model's pieces stand for the prompt's token with the same bytes");
        Ids out;
        splice_held(held.data(), m, prompt.data(), (int64_t) prompt.size(), out);
        check(out == Ids({10, 11, 1, 2, 4, 5, 6}), "the prompt becomes the held ids, then its own tokens from the boundary");
    }
    {
        // The reply's text is respelled, then an image is added later in the prompt.
        const Ids held = {10, 11, 1, 2}, prompt = {10, 11, 3, 4, 5, 12, 6};
        const HeldMeet m = meet(prompt, held);
        check(m.held == 4 && m.resume == 3 && m.respelled(), "a held text reply meets before the later image");
        Ids out;
        splice_held(held.data(), m, prompt.data(), (int64_t) prompt.size(), out);
        check(out == Ids({10, 11, 1, 2, 4, 5, 12, 6}), "respelling preserves the later image and the text after it");
    }
    {   // the held conversation read a picture before the reply it wrote in other pieces
        const Ids held = {10, 12, 12, 1, 2}, prompt = {10, 12, 12, 3, 12, 6};
        const HeldMeet m = meet(prompt, held);
        check(m.held == 5 && m.resume == 4 && m.respelled(), "a reply behind a picture meets the prompt");
        const auto keeps = [&](const Ids& p, const Ids& h, bool pictures) {
            return respell_keeps_pads(p.data(), h.data(), meet(p, h), pictures, 12, -1);
        };
        const Ids moved = {10, 1, 2, 12, 12, 11}, after = {10, 3, 12, 12, 11, 6};
        check(meet(after, moved).held == 6 && keeps(after, moved, true), "a picture behind the reply keeps its pads");
        check(!keeps(after, moved, false), "pads of a conversation that read no picture are not the prompt's");
        using Image = basalt::core::ConversationImageKey;
        const std::vector<Image> one = {{1, 7}}, other = {{1, 8}}, two = {{3, 7}, {9, 8}};
        check(leads_pictures<Image>({}, one) && leads_pictures(one, two), "a held conversation's pictures lead the prompt's, wherever they start");
        check(!leads_pictures(other, two) && !leads_pictures(two, one), "another picture, or one the prompt lacks, does not");
    }
    {   // 13 opens a message, 12 is a picture's pad: what became of the pictures 7, 8 and 9 of a held conversation
        using Images = std::vector<basalt::core::ConversationImageKey>;
        const Ids held = {10, 13, 1, 12, 12, 13, 2, 13, 1, 12, 12, 13, 2, 13, 1, 12, 12, 13, 2};
        const Images three = {{3, 7}, {9, 8}, {15, 9}};
        const auto left = [&](const Ids& prompt, const Images& imgs) { return picture_left_out(prompt, imgs, held, three, 13); };
        check(left({10, 13, 1, 6, 13, 2, 13, 1, 12, 12, 13, 2, 13, 1, 12, 12, 13, 2}, {{8, 8}, {14, 9}}) == 3,
              "a text stands for the first picture");
        check(left({10, 13, 2, 13, 1, 12, 12, 13, 2, 13, 1, 12, 12, 13, 2}, {{5, 8}, {11, 9}}) == 2, "its whole message left");
        check(left({10, 13, 1, 12, 12, 13, 2, 13, 1, 12, 12, 13, 2}, {{3, 8}, {9, 9}}) == 3,
              "its message and the reply left: the same ids, other pictures");
        check(left({10, 13, 1, 12, 12, 13, 2, 13, 1, 6, 13, 2, 13, 1, 12, 12, 13, 2}, {{3, 7}, {14, 9}}) == 9, "the second one left");
        check(left({10, 13, 1, 12, 12, 13, 2, 13, 1, 12, 12, 13, 2, 13, 1, 12, 12, 13, 2}, {{3, 7}, {9, 8}, {15, 6}}) == -1,
              "another picture in the place of the last");
        check(left({10, 13, 1, 12, 12, 13, 2, 13, 1, 12, 12, 13, 2, 13, 1, 12, 12, 13, 2, 13, 6}, three) == -1, "all stayed");
        check(left({10, 13, 1, 12, 12, 13, 6, 13, 1, 12, 12, 13, 2, 13, 1, 12, 12}, three) == -1, "another text in a message before");
        check(left({10, 13, 1, 12, 12}, {{3, 6}}) == -1, "another conversation");
    }
    {   // two tokens of the model's one newline pair against the tokenizer's one token
        const Ids held = {10, 5, 5}, prompt = {10, 7, 6};
        const HeldMeet m = meet(prompt, held);
        check(m.held == 3 && m.resume == 2, "two newlines the model wrote stand for the tokenizer's one token");
    }
    {   // a split in one place and a merge in another: as many tokens, other ids
        const Ids held = {10, 1, 2, 6, 7}, prompt = {10, 3, 6, 5, 5, 4};
        const HeldMeet m = meet(prompt, held);
        check(m.held == 5 && m.resume == 5 && m.respelled(), "as many tokens but other ids is still a respelling");
        Ids out;
        splice_held(held.data(), m, prompt.data(), (int64_t) prompt.size(), out);
        check(out == Ids({10, 1, 2, 6, 7, 4}), "the held ids replace the prompt's tokens of the same bytes");
    }
    {   // a reply respelled a turn back, then the template's markers (ids without bytes) and the next turn
        const Ids held = {10, 1, 2, 13, 14, 11, 6, 2}, prompt = {10, 3, 13, 14, 11, 6, 2, 13, 14, 6};
        const HeldMeet m = meet(prompt, held);
        check(m.held == 8 && m.resume == 7 && m.respelled(), "an earlier respelled reply stays respelled past the turn markers");
        Ids out;
        splice_held(held.data(), m, prompt.data(), (int64_t) prompt.size(), out);
        check(out == Ids({10, 1, 2, 13, 14, 11, 6, 2, 13, 14, 6}), "the held ids, then the prompt from the boundary");
        check(meet({10, 3, 14, 13, 11, 6, 2, 4}, held).held == 0, "markers in another order: the prompt is as it is");
        check(meet({10, 3, 13, 11, 6, 2, 4}, held).held == 0, "a marker the prompt lacks: the prompt is as it is");
        check(meet({10, 1, 6, 13, 14, 11, 6, 2, 4}, held).held == 0, "other bytes before a marker: the prompt is as it is");
    }
    check(meet({10, 11, 3, 4}, {10, 11, 1, 6}).held == 0, "other bytes: the prompt is as it is");
    check(meet({10, 11, 3, 4}, {10, 11, 1}).held == 0, "a prompt token across the held ids' end: the prompt is as it is");
    {
        const HeldMeet m = meet({10, 11, 3, 4}, {10, 11, 3});
        check(m.held == 3 && m.resume == 3 && !m.respelled(), "a held conversation that is the prompt's start changes nothing");
    }
    check(meet({10, 11, 3}, {10, 11, 3}).held == 0, "a held conversation is never the whole prompt");
    check(meet({10, 11, 3}, {10, 11, 3, 4}).held == 0, "nor longer than it");
    check(meet({10, 7, 6}, {10, 5, 5}).held == 3, "held ids that spell fewer tokens than they are meet a prompt that goes on past them");
    check(meet({10, 11, 3}, {10, 11, 1, 2}).held == 0, "the held ids must end before the prompt's last token");
    check(meet({3, 4, 5}, {1, 2}).held == 0, "nothing shared before the reply: another conversation");
    check(meet({10, 11, 3, 4}, {10, 11, 1, 2}, false).held == 0, "without a tokenizer table only a prefix meets");
    check(meet({10, 11, 3, 4}, {10, 11, 1, 12}).held == 0, "an id without bytes (a picture's): the prompt is as it is");
    check(meet({10, 11, 12, 4}, {10, 11, 1, 2}).held == 0, "a prompt id without bytes: the prompt is as it is");
    {   // a respelled reply from an earlier turn, followed by a turn marker (no bytes) and another turn
        const Ids held = {10, 11, 1, 2, 12, 6}, prompt = {10, 11, 3, 12, 6, 4};
        const HeldMeet m = meet(prompt, held);
        check(m.held == 6 && m.resume == 5 && m.respelled(), "an earlier respelled reply stays respelled past turn markers");
        Ids out;
        splice_held(held.data(), m, prompt.data(), (int64_t) prompt.size(), out);
        check(out == Ids({10, 11, 1, 2, 12, 6, 4}), "the held ids, then the prompt from the boundary");
        // a different marker id (13 != 12) does not match
        check(meet({10, 11, 3, 13, 6, 4}, held).held == 0, "a different id without bytes does not match");
        // a marker at the end of held still leaves room for the prompt's last token
        check(meet({10, 11, 3, 12}, {10, 11, 1, 2, 12}).held == 0, "a trailing marker at the prompt's end does not meet");
    }
    {   // a reply of 1<<17 + 1 pieces is another conversation, not a reply sent back
        Ids held = {10, 11}, prompt = {10, 11};
        for (int i = 0; i < (1 << 17) + 1; ++i) held.push_back(5);
        for (int i = 0; i < (1 << 17) + 1; ++i) prompt.push_back(5);
        prompt[2] = 3;
        prompt.push_back(4);
        check(meet(prompt, held).held == 0, "another conversation past any length: the bytes part, the prompt is as it is");
    }
    {   // the same bytes in other pieces at any length: a reply sent back, however long it is
        const int64_t m = (1 << 17) + 1;
        Ids held = {10, 11}, prompt = {10, 11};
        for (int64_t i = 0; i < m; ++i) held.push_back(7);       // the model's newline pairs: 2m bytes
        for (int64_t i = 0; i < 2 * m; ++i) prompt.push_back(5); // the tokenizer's single newlines
        prompt.push_back(4);
        const HeldMeet r = meet(prompt, held);
        check(r.held == 2 + m && r.resume == 2 + 2 * m && r.respelled(), "a reply of any length past the shared start keeps the held ids");
        prompt.pop_back();
        check(meet(prompt, held).held == 0, "the held ids ending at the prompt's end leave no prompt token to start a window");
    }
    {   // A fork shares an earlier respelled turn checkpoint, even when the live conversation goes on differently.
        const Ids live = {10, 11, 1, 2, 13, 6, 13, 1, 1};
        basalt::core::ConversationCheckpoint turn;
        turn.ids = {10, 11, 1, 2, 13, 6};
        const Ids prompt = {10, 11, 3, 13, 6, 13, 2, 4};
        check(meet(prompt, live).held == 0, "a fork: the live ids past the fork do not meet");
        check(basalt::core::conversation_prefix(turn, prompt, {}) == 0, "unrespelled, the fork misses the turn checkpoint");
        const HeldMeet m = meet(prompt, turn.ids);
        check(m.held == 6 && m.resume == 5 && m.respelled(), "the turn checkpoint before the fork meets it");
        Ids out;
        splice_held(turn.ids.data(), m, prompt.data(), (int64_t) prompt.size(), out);
        check(basalt::core::conversation_prefix(turn, out, {}) == 6, "respelled, the fork resumes at the turn checkpoint");
    }
    {   // the slot that holds the conversation is told from one that does not
        const Ids prompt = {10, 11, 3, 4, 5, 6};
        const Ids slot_a = {10, 11, 1, 2}, slot_b = {10, 99, 1, 2};
        check(meet(prompt, slot_a).held == 4 && meet(prompt, slot_b).held == 0, "the slot with the conversation meets the prompt, the other does not");
    }
    {   // the slot a conversation sits in: the ids its held conversation continues, not the head two conversations share
        check(cover({10, 11, 1, 6, 5, 4}, {10, 11, 1, 2}) == 0,
              "a shared start whose bytes part: another conversation, not the slot's");
        check(cover({10, 11, 6, 5}, {10, 11, 3, 4, 5}) == 0, "a system prompt two conversations share is no conversation of the slot's");
        check(cover({10, 11, 3}, {10, 11, 1, 2}) == 2,
              "the reply the client sent back, the tokenizer's last token spilling past the held ids: still the slot's");
        check(cover({10, 11, 3, 4, 5, 6}, {10, 11, 1, 2}) == 4, "a respelled reply covers all its held ids");
        check(cover({10, 11, 3}, {10, 11, 3}) == 2, "a slot holding the whole prompt covers it but for its last token");
        check(cover({10, 11, 3}, {10, 11, 3, 4}) == 2, "nor does one holding more of the conversation");
        check(cover({3, 4, 5}, {1, 2}) == 0, "another conversation covers nothing");
        check(cover({10, 11, 1, 6, 5, 4}, {10, 11, 1, 2}, false) == 0, "without a tokenizer table only a whole prefix continues");
    }
    {   // a conversation parked in the RAM cache with a reply in the model's pieces: the cache matches by ids, so the
        // canonical prompt reaches it only through the root; respelled against the parked live ids it reaches them all
        using basalt::core::ConversationCache;
        using basalt::core::ConversationCheckpoint;
        using basalt::core::SavedConversation;
        const auto parked = [](const Ids& live, uint64_t adapter) {
            SavedConversation s;
            s.live.ids = live;
            s.live.state_a.resize(64, 7);
            s.adapter = adapter;
            ConversationCheckpoint root;
            root.source = ConversationCheckpoint::kRoot;
            root.ids = {10, 11};
            root.state_a.resize(64, 7);
            ConversationCheckpoint turn;   // past the respelled reply, as a turn end is
            turn.source = ConversationCheckpoint::kTurnEnd;
            turn.ids = Ids(live.begin(), live.end() - 1);
            turn.state_a.resize(64, 7);
            s.checkpoints = {root, turn};
            return s;
        };
        const Ids held = {10, 11, 1, 2, 4, 6, 6};          // the model wrote a, b; the client sends back ab
        const Ids prompt = {10, 11, 3, 4, 6, 6, 5, 6};     // canonical: ab is one token
        ConversationCache cache(1 << 20, 4);
        cache.put(parked(held, 0));
        auto other = parked({10, 11, 1, 2, 4, 6, 6, 6}, 1);   // another adapter's: not a source
        cache.put(std::move(other));
        const auto before = cache.best(prompt, {}, 0);
        check(before.tokens == 2 && !before.live, "unrespelled, the parked conversation is reached only through its root");
        int offered = 0;
        HeldMeet m;
        Ids from;
        cache.each_live(0, [&](const std::vector<int32_t>& ids, const auto&) {
            ++offered;
            const HeldMeet k = meet(prompt, ids);
            if (k.held > m.held) { m = k; from = ids; }
        });
        check(offered == 1, "each_live offers only the entries read with the wanted adapter");
        check(m.held == 7 && m.resume == 6 && m.respelled(), "the parked live ids meet the canonical prompt");
        Ids out;
        splice_held(from.data(), m, prompt.data(), (int64_t) prompt.size(), out);
        const auto after = cache.best(out, {}, 0);
        check(after.tokens == 7 && after.live, "respelled, the prompt reaches the parked conversation's live end");
        SavedConversation pictured = parked({10, 11, 6, 6, 6}, 0);   // another conversation, with a picture
        pictured.live.imgs = {{2, 99}};
        cache.put(std::move(pictured));
        size_t pictures = 0;
        cache.each_live(0, [&](const std::vector<int32_t>&, const auto& imgs) { pictures += imgs.size(); });
        check(pictures == 1, "a parked conversation is offered with its pictures");
    }
    constexpr int64_t ctx = 8 + 6 + 16;
    check(respell_cap(7, 6, 16, ctx + 1, false) == 16, "a longer prompt that leaves max_new room is taken");
    check(respell_cap(7, 6, 16, ctx, false) == 0, "a fixed answer that filled the context keeps the original prompt");
    check(respell_cap(7, 6, 16, ctx, true) == 15, "a wrap-up pass asking for the rest follows the new room");
    check(respell_cap(10, 6, 15, ctx, true) == 0, "a pass capped below the room keeps its whole budget");
    check(respell_cap(21, 6, 16, ctx, true) == 1, "one token of answer still fits");
    check(respell_cap(22, 6, 16, ctx, true) == 0, "a respell cannot take the last answer token");
    check(respell_cap(5, 6, 16, ctx, true) == 16, "a shorter spelling never raises a cap");
    check(respell_cap(6, 6, 16, ctx, false) == 16, "the same length keeps the admitted cap");
    check(respell_cap(7, 6, LLONG_MAX, 1024, true) == 0, "a large cap does not overflow the fit check");
    check(respell_cap(7, 6, 1, 4, true) == 0, "the eight free context positions stay free");
    {   // A longer parked spelling must not hide a shorter one that fits the admitted answer.
        HeldMeet best;
        int64_t cap = 0;
        const HeldMeet live{101, 100, false}, parked{102, 100, false};
        check(respell_offer(live, 262125, 10, 262144, false, 262135, best, cap), "live spelling fits");
        check(!respell_offer(parked, 262125, 10, 262144, false, 262135, best, cap) && best.held == 101 && cap == 10,
              "over-cap parked spelling leaves the qualified live spelling");
        check(respell_offer(parked, 262125, 10, 262145, false, 262135, best, cap) && best.held == 102 && cap == 10,
              "the longer spelling wins when it fits");
        const HeldMeet over{103, 100, false};   // grown 262128, one past the backed cells; the context leaves it room
        check(!respell_offer(over, 262125, 10, 262200, false, 262127, best, cap) && best.held == 102,
              "a respell past the backed cells leaves the qualified one");
    }
    return failures == 0 ? 0 : 1;
}
