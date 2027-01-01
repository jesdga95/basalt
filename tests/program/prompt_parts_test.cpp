// tests/program/prompt_parts_test.cpp - where a prompt read from token 0 places the chain's root (header-only, CPU).
#include "program/serve/prompt_parts.hpp"

#include "basalt/core/conversation_cache.hpp"
#include "basalt/program/conv_cache.hpp"

#include <cstdint>
#include <limits>
#include <cstdio>
#include <string_view>
#include <vector>

using basalt::program::conv_cache::eviction_victim;
using basalt::program::serve::root_boundary;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}
constexpr int64_t kTurn = 9, kSystem = 1, kUser = 2, kReply = 3, kText = 5, kBos = 7;
// a turn: the turn token, its role, `len` tokens of text
void turn(std::vector<int64_t>& ids, int64_t role, int len) {
    ids.push_back(kTurn);
    ids.push_back(role);
    ids.insert(ids.end(), (size_t) len, kText);
}
}  // namespace

int run_prompt_parts_test() {
    {
        using basalt::program::serve::image_gap_tokens;
        check(!image_gap_tokens(400, 800, 400, 650), "a checkpoint inside the text keeps separate reads");
        check(image_gap_tokens(400, 800, 400, 800) == 400, "a checkpoint before the next picture admits all the text");
        check(!image_gap_tokens(400, 800, 400, 900), "a checkpoint inside the second picture keeps separate reads");
        check(image_gap_tokens(400, 800, 400, 1200) == 400, "a complete second picture can share the pass");
        check(!image_gap_tokens(400, 400, 400, 1000), "adjacent pictures have no intervening tokens");
        constexpr auto end = std::numeric_limits<int64_t>::max();
        check(!image_gap_tokens(10, end, 400, end), "a text span must fit an int");
        check(!image_gap_tokens(end - 2, end - 1, 400, end), "checking the row extent does not overflow");
    }
    {
        using basalt::program::serve::fixed_prefix_span_start;
        const std::vector<int64_t> planned{-1, 4096, 12288, 30000, 300000};
        check(fixed_prefix_span_start(0, 258600, planned, 2, false, false) == 30000,
              "fixed prefix starts after the latest existing turn or shared stop");
        check(!fixed_prefix_span_start(0, 30000, planned, 2, false, false),
              "an existing stop at the first media row needs no extra cut");
        check(!fixed_prefix_span_start(0, 258600, planned, 65, false, false) &&
                  !fixed_prefix_span_start(0, 258600, planned, 2, true, false) &&
                  !fixed_prefix_span_start(0, 258600, planned, 2, false, true),
              "capped, partial and yielding spans decline a fixed-prefix cut");
        check(!fixed_prefix_span_start(0, 258600, planned, 0, false, false) &&
                  !fixed_prefix_span_start(7, 7, planned, 1, false, false),
              "missing media and empty spans decline a fixed-prefix cut");
    }
    {
        using basalt::program::serve::late_edit_boundary;
        using basalt::program::serve::stride_stops;
        check(late_edit_boundary(0, 66559, 66558, 2048, 2048) == 65536 &&
                  stride_stops(0, 66558, -1, 2048, 4) == std::vector<int64_t>({57344, 59392, 61440, 63488}),
              "the last complete chunk is inside the interval's half-stride exclusion");
        check(late_edit_boundary(57344, 67584, 67584, 2048, 2048) == 65536 &&
                  late_edit_boundary(57345, 67584, 67584, 2048, 2048) < 0,
              "a distinct save must cover at least 8192 new tokens even after a restore");
        check(late_edit_boundary(0, 67585, 67584, 2048, 2048) < 0 &&
                  late_edit_boundary(0, 66559, 66558, 2048, 1022) < 0,
              "reading through the turn can overwrite the last distinct boundary by one row");
        check(late_edit_boundary(0, 66559, 66558, 0, 2048) < 0 &&
                  late_edit_boundary(0, 66559, 66558, 2048, 0) < 0 &&
                  late_edit_boundary(0, 65536, 66558, 2048, 2048) < 0,
              "no grid, no retained window or an incomplete read means no extra checkpoint");
    }
    {
        using basalt::program::serve::document_prefix;
        std::vector<int32_t> ids(50000, kText);
        const auto bytes = [](int32_t t) -> std::string_view { return t == 28 ? "data\n" : t == 27 ? "\nabc" : "x"; };
        const auto find = [&](int64_t n) { return document_prefix(ids, n, kTurn, bytes); };
        check(find(4100) < 0, "no user turn");
        ids[255] = kTurn;
        check(find(4095) < 0 && find(49153) < 0, "only inside the document length bounds");
        check(find(4096) == 3968 && find(49152) == 49024, "joined line fallback");
        ids[4079] = 28;
        check(find(4096) == 4080, "whole line at token boundary");
        ids[4079] = 27;
        check(find(4096) == 3968, "a token spanning the line stays intact");
        using basalt::program::serve::append_checkpoint;
        using basalt::program::serve::append_fallback;
        using basalt::program::serve::appended_document_point;
        check(!append_checkpoint(1024, 1856, 0, 6) && append_checkpoint(1024, 1857, 4, 6) &&
              !append_checkpoint(1024, 1857, 5, 6), "short append needs two spare slots and a fresh staged pass");
        check(append_checkpoint(1024, 8192, 6, 6) && !append_checkpoint(1024, 8192, 6, 5),
              "long append may replace an older leaf");
        check(appended_document_point(ids, 1027, 8192, kTurn, bytes, 6, 6) == 8051,
              "long append aligns relative to the restored cut");
        check(append_fallback(1024, 9216) == 5120 && append_fallback(1024, 33792) == 25600 &&
              append_fallback(1024, 1151) < 0, "append fallback stays near the final pass");
        using basalt::program::serve::short_document_point;
        using basalt::program::serve::interior_document_point;
        ids[639] = 28;
        check(short_document_point(ids, 644, kTurn, bytes, 0, 6) == 640, "short note with a separate instruction");
        check(short_document_point(ids, 643, kTurn, bytes, 0, 6) < 0 &&
              short_document_point(ids, 644, kTurn, bytes, 5, 6) < 0, "short note needs both a tail and a cache slot");
        check(interior_document_point(8192, 7168, 1, 6) == 4096 && interior_document_point(42732, 42000, 0, 6) == 20480,
              "use a rounded midpoint for one staged read");
        check(interior_document_point(8191, 7168, 0, 6) < 0 && interior_document_point(49153, 48000, 0, 6) < 0 &&
              interior_document_point(8192, 5119, 0, 6) < 0 && interior_document_point(8192, 7168, 2, 6) < 0,
              "midpoint needs room before the late checkpoint and in the cache");
        using basalt::program::serve::final_document_point;
        check(final_document_point(32768, 66438, 65728, 1, 6) == 49152,
              "align the midpoint after a separate document beginning");
        check(final_document_point(32769, 66438, 65728, 1, 6) < 0 &&
              final_document_point(32768, 66438, 49151, 1, 6) < 0 &&
              final_document_point(32768, 66438, 65728, 2, 6) < 0 &&
              final_document_point(32768, 66438, 65728, 0, 5) < 0,
              "the last pass needs an aligned start, a full gap and spare cache slots");
        ids[4079] = 28;
        ids[500] = kTurn;
        check(find(4096) < 0, "keep multi-turn conversations out");
    }
    {
        using basalt::program::serve::fold_turn_prefix;
        using basalt::program::serve::folded_prompt_rows;
        std::vector<int64_t> ids;
        turn(ids, kUser, 40);
        turn(ids, kReply, 4);
        const int64_t last = (int64_t) ids.size() - 1;
        const int64_t cut = basalt::program::serve::turn_boundary(ids, last + 1, 0, kTurn, kReply, true);
        check(cut == 42 && fold_turn_prefix(0, cut, cut, 42, 8, true), "fresh turn at the model's short-read limit folds");
        check(!fold_turn_prefix(0, cut, cut, 64, 1, true) && !fold_turn_prefix(0, cut, cut, 64, 8, false),
              "a single slot with a queue or a lone request with spare slots keeps its admission read");
        check(!fold_turn_prefix(0, cut, cut, 41, 8, true) && !fold_turn_prefix(0, cut, cut, 0, 8, true),
              "a prefill part or disabled prefix folding stays on the admission path");
        check(!fold_turn_prefix(0, 10, cut, 64, 8, true) && !fold_turn_prefix(10, cut, cut, 64, 8, true),
              "an earlier checkpoint or a restored prefix keeps the turn on the admission path");
        const auto stops = [&](int64_t checkpoint) {
            std::vector<int64_t> ends;
            for (int64_t p = 0; p < last;) {
                const int rows = folded_prompt_rows(p, last - p, checkpoint, 8);
                if (rows <= 0) break;
                p += rows;
                ends.push_back(p);
            }
            return ends;
        };
        check(stops(cut) == std::vector<int64_t>{8, 16, 24, 32, 40, 42, 47},
              "a forced window ends exactly before the reply header, then the slot reads the header");
        const std::vector<int64_t> full = {8, 16, 24, 32, 40, 47};
        check(stops(40) == full && stops(last) == full && stops(-1) == full,
              "an aligned turn, a final checkpoint and an uncached read keep the full windows");
        // the slot's position walk (slot_window_begin's rows, slot_window_end's take at sl.p == pend_check): it
        // reaches a checkpoint inside the read exactly - a non-final position too - and never an absent or
        // past-the-read one; the sentinel -1 is no position
        const auto reaches = [&](int64_t checkpoint) {
            for (int64_t p = 0; p < last;) {
                p += folded_prompt_rows(p, last - p, checkpoint, 8);
                if (p == checkpoint) return true;
            }
            return false;
        };
        check(reaches(cut) && reaches(last) && !reaches(-1) && !reaches(last + 1),
              "the slot takes the checkpoint when it reaches it, mid-read or at the last token, and never without one");
    }
    {
        using basalt::program::serve::lag_turn_checkpoint;
        check(lag_turn_checkpoint(2060, 2060, 2061, 1),
              "a one-row turn tail is read with the part before it when the checkpoint lags a row");
        check(!lag_turn_checkpoint(2060, 2060, 2062, 1), "a tail longer than the lag stays its own part");
        check(lag_turn_checkpoint(100, 100, 140, 40) && !lag_turn_checkpoint(100, 100, 141, 40),
              "a turn tail fits the lag at the limit and not past it");
        check(!lag_turn_checkpoint(100, 100, 100, 2048) && !lag_turn_checkpoint(100, 101, 101, 2048),
              "a turn at the last token and an earlier stop keep their part");
        check(!lag_turn_checkpoint(0, 0, 10, 2048) && !lag_turn_checkpoint(-1, -1, 10, 2048),
              "the prompt's start or no turn checkpoint is no turn tail");
        check(!lag_turn_checkpoint(100, 100, 101, 0), "a model without a checkpoint lag reads the tail as its own part");
    }
    {
        using basalt::program::serve::user_turn_boundary;
        std::vector<int64_t> ids;
        turn(ids, kSystem, 10);                  // 0..11
        const int64_t root = (int64_t) ids.size();  // 12
        turn(ids, kUser, 5);                     // 12..18
        turn(ids, kReply, 4);                    // 19..24
        const int64_t u2 = (int64_t) ids.size();    // 25
        turn(ids, kUser, 6);                     // 25..32
        const int64_t t_at = (int64_t) ids.size();  // 33
        turn(ids, kReply, 2);                    // 33..36
        check(user_turn_boundary(ids, t_at, root, kTurn, kReply) == u2,
              "user_turn_boundary lands at the last non-reply turn before turn_at");
        check(user_turn_boundary(ids, t_at, u2, kTurn, kReply) == -1,
              "user_turn_boundary skips a turn that does not pass floor");
        check(user_turn_boundary(ids, t_at, root, kTurn, -1) == -1,
              "user_turn_boundary requires a reply_role token");
        std::vector<int64_t> first_user{1};
        turn(first_user, kUser, 5);
        const int64_t reply = (int64_t) first_user.size();
        turn(first_user, kReply, 2);
        check(user_turn_boundary(first_user, reply, 0, kTurn, kReply) == -1,
              "the opening turn after BOS does not create a one-token checkpoint");
        std::vector<int64_t> one;
        turn(one, kSystem, 10);
        const int64_t r1 = (int64_t) one.size();
        turn(one, kUser, 5);
        const int64_t t1 = (int64_t) one.size();
        turn(one, kReply, 2);
        check(user_turn_boundary(one, t1, r1, kTurn, kReply) == -1,
              "user_turn_boundary returns -1 when the only user turn starts at root");
        using basalt::program::serve::checkpoint_source;
        using Source = basalt::core::ConversationCheckpoint::Source;
        constexpr Source kT = basalt::core::ConversationCheckpoint::kTurnEnd;
        constexpr Source kP = basalt::core::ConversationCheckpoint::kPeriodic;
        constexpr Source kR = basalt::core::ConversationCheckpoint::kRoot;
        check(checkpoint_source(root, root, t_at, u2, 40, 41, 42) == kR, "a declared root is tagged kRoot");
        check(checkpoint_source(u2, root, t_at, u2, 40, 41, 42) == kT && checkpoint_source(t_at, root, t_at, u2, 40, 41, 42) == kT,
              "the prompt's turn end and the non-reply turn before it are turn checkpoints");
        check(checkpoint_source(40, root, t_at, u2, 40, 41, 42) == kT && checkpoint_source(41, root, t_at, u2, 40, 41, 42) == kT &&
                  checkpoint_source(42, root, t_at, u2, 40, 41, 42) == kT,
              "document and media boundaries are turn checkpoints");
        check(checkpoint_source(50, root, t_at, u2, 40, 41, 42) == kP, "a stride or shared-prompt cut is periodic");
    }
    {
        using Groups = std::vector<std::vector<size_t>>;
        struct Slot { int64_t p, pend_check; std::vector<int> pend; };
        std::vector<Slot> slots(8, Slot{8, 24, std::vector<int>(20)});
        const auto limit = [&](Groups groups, int cap) {
            basalt::program::serve::limit_turn_groups(groups, std::vector<int>(8, 8), cap,
                                                      [&](size_t i) -> const Slot& { return slots[i]; });
            return groups;
        };
        const Groups full = {{0, 1, 2, 3, 4, 5, 6, 7}};
        check(limit(full, 32) == Groups{{0, 1, 2, 3}, {4, 5, 6, 7}} && limit(full, 64) == full,
              "eight forced prefixes stay within the preferred rows or share a full resident window");
        slots[0].pend_check = -1;
        slots[1].pend_check = 28;
        slots[2].pend_check = 8;
        slots[3].pend_check = 4;
        slots[4].pend.clear();
        const Groups mixed = {{0, 1, 2, 3, 4}, {5, 6, 7}};
        check(limit(mixed, 16) == Groups{{0, 1, 2, 3, 4}, {5, 6}, {7}} &&
              limit(full, 16) == Groups{{0, 1, 2, 3, 4}, {5, 6}, {7}},
              "headers, final checkpoints, uncached reads and decoders retain their group");
        check(limit({{7, 2, 1, 5}}, 4) == Groups{{7}, {2, 1}, {5}},
              "an oversized forced window runs alone without dropping or reordering slots");
        // Shared-prefix folded tails without a pending turn checkpoint also stay within preferred rows.
        Groups shared = {{0, 1, 2, 3, 4, 5}};
        basalt::program::serve::limit_folded_groups(
            shared, {6, 8, 8, 8, 8, 8}, 32, [](size_t i) { return i >= 1; });
        check(shared == Groups{{0, 1, 2, 3}, {4, 5}},
              "concurrent folded shared-prefix tails split to stay within the device-planned row cap");
    }
    {
        struct Image { int64_t start; uint64_t hash; };
        using basalt::program::serve::media_prefix_boundary;
        std::vector<Image> imgs{{10, 100}, {30, 200}};
        check(media_prefix_boundary(imgs, 0, 60) == 30, "media prefix stops before the last image, excluding its identity");
        imgs.back().hash = 300;
        check(media_prefix_boundary(imgs, 0, 60) == 30, "changing a same-sized final image leaves the cut unchanged");
        check(media_prefix_boundary(imgs, 30, 60) == -1, "an already restored media prefix is not read again");
        check(media_prefix_boundary(imgs, 40, 60) == -1, "a cut never moves behind the restored prefix or root");
        check(media_prefix_boundary(imgs, 0, 30) == -1, "a media cut stays below the turn boundary");
        imgs.resize(1);
        check(media_prefix_boundary(imgs, 0, 60) == -1, "one image retains only the existing after-media checkpoint");
        imgs.clear();
        check(media_prefix_boundary(imgs, 0, 60) == -1, "text requests add no checkpoint");
    }
    {
        using basalt::program::serve::document_question;
        using basalt::program::serve::document_pass;
        using basalt::program::serve::document_pass_room;
        check(document_pass_room(7, 6, false, false) && !document_pass_room(6, 6, false, false) &&
              !document_pass_room(5, 6, false, false), "a spare checkpoint beyond the regular slots is required");
        check(!document_pass_room(9, 6, true, false) && !document_pass_room(9, 6, false, true) &&
              !document_pass_room(9, 6, true, true), "a parked pass must not compete with other conversations");
        check(document_pass(98304, 131072) && document_pass(32768, 81920) && document_pass(32768, 40960),
              "an interior pass can cover a late edit");
        check(!document_pass(32767, 65536) && !document_pass(32768, 81921) && !document_pass(32768, 40959) &&
              !document_pass(131072, 131072), "skip early passes and the document tail");
        const auto bytes = [](int32_t token) -> std::string_view {
            switch (token) {
                case 10: return ".\r\n";
                case 11: return "now?";
                case 12: return "\nWhat";
                case 13: return {};
                default: return "word";
            }
        };
        std::vector<int32_t> ids(402, kText);
        ids[13] = kTurn;
        ids[396] = 10;
        ids[400] = 11;
        const auto cut = [&] { return document_question(ids, (int64_t) ids.size() - 1, kTurn, bytes); };
        check(document_question(ids, 401, kTurn, bytes, 392) == 397 &&
              document_question(ids, 401, kTurn, bytes, 397) < 0 && document_question(ids, 401, kTurn, bytes, 399) < 0,
              "checkpoint the revised document only beyond the restored prefix");
        check(cut() == 397, "save through the newline after 384 tokens including the unique user marker");
        check(document_question(ids, 400, kTurn, bytes) < 0 && document_question(ids, 401, -1, bytes) < 0,
              "a partial turn or disabled marker adds no document checkpoint");
        ids[13] = kText;
        check(cut() < 0, "missing user marker");
        ids[14] = kTurn;
        check(cut() < 0, "a long system header cannot count towards the document");
        ids[13] = kTurn;
        check(cut() < 0, "more than one user turn");
        ids[14] = kText;
        ids[396] = 12;
        check(cut() < 0, "a newline inside a token cannot split the question from the document");
        ids[396] = 10;
        ids[397] = 13;
        check(cut() < 0, "a special token or missing tokenizer bytes interrupts the question");
        ids[397] = 10;
        check(cut() < 0, "a three-token final line is too short");
        ids[397] = ids[400] = kText;
        ids[395] = 11;
        check(cut() < 0, "a question mark in the document does not qualify the last line");
        ids[400] = 11;
        ids.insert(ids.begin() + 399, 60, kText);
        check(cut() == 397, "a 64-token question fits");
        ids.insert(ids.begin() + 399, kText);
        check(cut() < 0, "a 65-token question stays with the document");
    }
    {
        using basalt::program::serve::document_question;
        std::vector<int32_t> ids(384, kText);
        ids.front() = kTurn;
        ids.insert(ids.end(), {0, 1, 2, 3, kText});
        const auto cut = [&](std::string_view a, std::string_view b,
                             std::string_view c, std::string_view d, int64_t from = 0) {
            const std::string_view line[]{a, b, c, d};
            return document_question(ids, 388, kTurn, [&](int32_t id) -> std::string_view {
                return id >= 0 && id < 4 ? line[id] : "\n";
            }, from);
        };
        check(cut("Task: Return", " the", " code", ".") == 384, "a labeled task needs no question mark");
        check(cut("Task: Return", " the", " code", ".", 383) == 384 &&
              cut("Task: Return", " the", " code", ".", 384) < 0 &&
              cut("Task: Return", " the", " code", ".", 385) < 0,
              "a labeled request can only create a document checkpoint beyond the restored prefix");
        check(cut("Query", ":", " code", ".") == 384, "a query can split before the colon and space");
        check(cut("Re", "quest", ":", " code") == 384, "a request label can span several tokens");
        check(cut("Re", "quest", ":", " ") < 0, "a label alone does not qualify");
        check(cut("task: Return", " the", " code", ".") < 0, "a label is case sensitive");
        check(cut("Query", ":", "code", ".") < 0, "a colon without a space does not start a query");
        check(cut("Task", ":", " ", " code") < 0, "a label requires exactly one space");
        check(cut("My ", "Task: ", "code", ".") < 0, "a label in the middle of a line is ordinary text");
    }
    {
        using basalt::program::serve::repeated_document_boundary;
        std::vector<int32_t> previous(1410, 5), prompt = previous;
        const auto cut = [&](int64_t root, int64_t end) {
            return repeated_document_boundary(previous, prompt, root, end);
        };
        check(cut(347, 1408) == -1, "an identical turn needs no document checkpoint");
        prompt[1397] = 6;
        check(cut(347, -1) == -1 && cut(347, 1411) == -1, "ignore turn positions outside the prompt");
        check(cut(347, 1408) == 1397, "a new question cuts before the first changed token");
        check(cut(1397, 1408) == -1, "an already restored document is not checkpointed again");
        prompt[12] = 6;
        check(cut(347, 1408) == -1, "a changed system prefix cannot supply a document boundary");
        prompt[12] = 5;
        prompt[512] = 6;
        check(cut(256, 640) == 512, "a 256-token document followed by 128 changed tokens qualifies");
        check(cut(256, 641) == -1 && cut(257, 640) == -1 && cut(255, 640) == -1,
              "a longer suffix, a shorter document or a short root leaves the read intact");
        previous.resize(512);
        check(cut(256, 640) == -1, "a previous prompt ending at the match supplies no changed token");
        previous.assign(8600, 5);
        prompt = previous;
        prompt[8448] = 6;
        check(cut(256, 8600) == -1 && repeated_document_boundary(previous, prompt, 256, 8600, true) == 8448,
              "a longer question qualifies only after a full packet");
        check(repeated_document_boundary(previous, prompt, 257, 8600, true) == -1,
              "the system root does not count toward the packet length");
    }
    // Qwen: the turn token opens every turn, the reply's too
    std::vector<int64_t> chat;
    turn(chat, kSystem, 3000);
    const int64_t user_at = (int64_t) chat.size();
    turn(chat, kUser, 500);
    const int64_t reply_at = (int64_t) chat.size();
    turn(chat, kReply, 4);
    const int64_t n = (int64_t) chat.size();
    check(root_boundary(chat, n - 1, kTurn, kReply, 2048) == user_at, "a system prompt: the root at its end, read from the last token");
    check(root_boundary(chat, reply_at, kTurn, kReply, 2048) == user_at, "a system prompt: the root at its end, read to the reply header");
    check(root_boundary(chat, n - 1, kTurn, kReply, 4096) == -1, "a system prompt shorter than the minimum: no root");

    // Qwen4: a short reasoning-effort system turn before the client's own system prompt
    std::vector<int64_t> effort;
    turn(effort, kSystem, 12);
    turn(effort, kSystem, 3000);
    const int64_t effort_user_at = (int64_t) effort.size();
    turn(effort, kUser, 500);
    turn(effort, kReply, 4);
    const int64_t en = (int64_t) effort.size();
    check(root_boundary(effort, en - 1, kTurn, kReply, 2048) == -1,
          "leading system turns, no system role known: the first boundary is too early, no root");
    check(root_boundary(effort, en - 1, kTurn, kReply, 2048, kSystem) == effort_user_at,
          "leading system turns: the root at the end of the last of them");
    check(root_boundary(chat, n - 1, kTurn, kReply, 2048, kSystem) == user_at,
          "one system turn with the system role known: the root at its end as before");
    check(root_boundary(chat, n - 1, kTurn, kReply, 0) == -1, "a minimum of 0: never a root");

    std::vector<int64_t> lone;   // a user turn and the reply's header, no system turn
    turn(lone, kUser, 5000);
    turn(lone, kReply, 4);
    check(root_boundary(lone, (int64_t) lone.size() - 1, kTurn, kReply, 2048) == -1,
          "no system turn: the reply's header is no root");
    check(root_boundary(lone, (int64_t) lone.size() - 1, kTurn, -1, 2048) == 5002,
          "a template whose turn token opens no reply: the first boundary is the root");

    // Gemma 4 and ERNIE-5.5: a token opens the prompt (a BOS), then the turn token opens every turn
    std::vector<int64_t> gemma{kBos};
    turn(gemma, kSystem, 3000);
    const int64_t gemma_user_at = (int64_t) gemma.size();
    turn(gemma, kUser, 500);
    turn(gemma, kReply, 4);
    check(root_boundary(gemma, (int64_t) gemma.size() - 1, kTurn, kReply, 2048) == gemma_user_at,
          "a BOS before the system turn: the root at the system prompt's end");
    std::vector<int64_t> gemma_lone{kBos};
    turn(gemma_lone, kUser, 5000);
    turn(gemma_lone, kReply, 4);
    check(root_boundary(gemma_lone, (int64_t) gemma_lone.size() - 1, kTurn, kReply, 2048) == -1,
          "a BOS and no system turn: the reply's header is no root");

    // DeepSeek: the turn token opens the user's turn only, so a first chat's root is the system prompt's end
    std::vector<int64_t> ds(3000, kText);
    ds.push_back(kTurn);
    ds.insert(ds.end(), 400, kText);
    ds.push_back(kReply);
    check(root_boundary(ds, (int64_t) ds.size() - 1, kTurn, -1, 2048) == 3000, "a user-turn token: the root at the system prompt's end");
    std::vector<int64_t> ds_bos{kBos, kTurn};   // a BOS, an empty system prompt, then two user turns
    ds_bos.insert(ds_bos.end(), 5000, kText);
    ds_bos.push_back(kTurn);
    ds_bos.insert(ds_bos.end(), 400, kText);
    check(root_boundary(ds_bos, (int64_t) ds_bos.size() - 1, kTurn, -1, 2048) == -1,
          "a BOS and a user-turn token at 1: an empty system prompt, no root");

    // Batch-slot checkpoint admission: an in_slot admission leaves live at n - 1 (no decode step yet), which equals
    // the turn checkpoint taken at n - 1; the slot must keep that checkpoint so a later thinking-budget wrap-up matches.
    struct FakeCk {
        std::vector<int32_t> ids;
        std::vector<int32_t> imgs;
        bool anchor = false;
        basalt::core::ConversationCheckpoint::Source source = basalt::core::ConversationCheckpoint::kTurnEnd;
        uint64_t used = 0;
    };
    {
        struct Tagged {
            enum Source { kTurnEnd, kPeriodic, kRoot };
            std::vector<int32_t> ids;
            std::vector<int32_t> imgs;
            Source source;
            bool anchor = false;
        };
        std::vector<Tagged> checks{{{1}, {}, Tagged::kPeriodic}, {{1, 2}, {}, Tagged::kRoot},
                                  {{1, 2, 3}, {}, Tagged::kTurnEnd}, {{1, 2, 3, 4}, {}, Tagged::kTurnEnd}};
        check(basalt::program::serve::checkpoint_root(checks) == 1,
              "an earlier sharing anchor does not replace the declared system root");
        check(basalt::program::serve::slot_checkpoint_victim(checks) == 2,
              "slot turn rotation keeps both the system root and its earlier shared anchor");
        std::vector<Tagged> kept;
        basalt::program::serve::select_slot_checkpoints(checks, std::vector<int32_t>{1, 2, 3, 4},
            [](const int32_t* a, size_t n, const int32_t* b) { return std::equal(a, a + n, b); }, kept);
        check(kept.size() == 4 && kept[0].ids.size() == 1 && kept[1].source == Tagged::kRoot && kept[3].ids.size() == 4,
              "sharing keeps periodic cuts in the stride budget without displacing the system root");
    }
    auto eq = [](const int32_t* a, size_t n_ids, const int32_t* b) {
        return std::equal(a, a + n_ids, b);
    };
    {
        std::vector<FakeCk> checks;
        check(basalt::program::serve::stopped_prompt_checkpoint(checks) == nullptr,
              "a stop before any completed part offers no prefix to cache");
        checks = {{{1, 2, 3, 4}, {7}}, {{1, 2}, {}}, {{}, {}}};
        const FakeCk* ck = basalt::program::serve::stopped_prompt_checkpoint(checks);
        check(ck == &checks[0] && ck->imgs == std::vector<int32_t>{7},
              "a stopped prompt keeps its longest completed part and its image identity, regardless of checkpoint order");
    }
    {
        const std::vector<int32_t> live = {1, 2, 3, 4, 5};
        std::vector<FakeCk> checks = {
            {{1, 2}, {}},
            {{1, 2, 3, 4, 5}, {}},        // turn checkpoint at live.size() == n - 1
            {{1, 2, 3, 4, 5, 6}, {}},     // longer than live: ignored
            {{1, 9, 3}, {}},              // different branch: ignored
        };
        std::vector<FakeCk> kept;
        basalt::program::serve::select_slot_checkpoints(checks, live, eq, kept);
        check(kept.size() == 2 && kept[0].ids.size() == 2 && kept[1].ids.size() == 5,
              "in_slot admission keeps both root and turn checkpoint at live.size()");
        check(checks.size() == 2 && checks[0].ids.size() == 6 && checks[1].ids.size() == 3,
              "the kept checkpoints leave the chain (moved, not copied); the others stay in order");
    }
    {
        const std::vector<int32_t> live = {1, 2, 3, 4, 5};
        std::vector<FakeCk> checks = {{{1, 2, 3, 4, 5}, {}}};
        std::vector<FakeCk> kept;
        basalt::program::serve::select_slot_checkpoints(checks, live, eq, kept);
        check(kept.size() == 1 && kept[0].ids.size() == 5,
              "single turn checkpoint at live.size() is kept once without root duplication");
        check(checks.empty(), "a lone kept checkpoint leaves the chain once");
    }
    {
        // the root and the two latest turn ends: a turn after a side request (a guess at the next message, sent with
        // the chat so far) resumes from the turn end before the side request's
        const std::vector<int32_t> live = {1, 2, 3, 4, 5, 6};
        std::vector<FakeCk> checks = {
            {{1, 2}, {}},              // the root
            {{1, 2, 3}, {}},           // an older turn end
            {{1, 2, 3, 4}, {}},        // the turn end before the side request's
            {{1, 2, 3, 4, 5}, {}},     // the side request's turn end
            {{1, 9}, {}},              // another branch
        };
        std::vector<FakeCk> kept;
        basalt::program::serve::select_slot_checkpoints(checks, live, eq, kept);
        check(kept.size() == 3 && kept[0].ids.size() == 2 && kept[1].ids.size() == 4 && kept[2].ids.size() == 5,
              "a slot keeps its root and its two latest turn ends, shortest first");
        check(checks.size() == 2 && checks[0].ids.size() == 3 && checks[1].ids == std::vector<int32_t>({1, 9}),
              "the older turn end and the other branch stay in the chain, in order");
    }
    {
        struct Image { int64_t start; };
        using basalt::program::serve::media_end_boundary;
        std::vector<Image> imgs{{10}, {30}};
        std::vector<int32_t> ids(65, 1);
        std::fill(ids.begin() + 30, ids.begin() + 40, 8);
        check(media_end_boundary(imgs, ids, 8, -1) == 40, "after-media anchor is the exact final pad edge");
        std::vector<int32_t> adj(65, 1);
        std::fill(adj.begin() + 10, adj.begin() + 25, 8);
        check(media_end_boundary(std::vector<Image>{{10}, {16}}, adj, 8, -1) == 25,
              "adjacent images place the after-media anchor at the end of the final image");
        check(media_end_boundary(imgs, ids, 7, -1) == -1, "a missing pad run creates no after-media anchor");
        check(media_end_boundary(imgs, ids, 7, 8) == 40, "video pads use the same media edge");
        check(media_end_boundary(std::vector<Image>{}, ids, 8, -1) == -1, "text has no media edge");
        check(media_end_boundary(std::vector<Image>{{30}}, ids, 8, -1) == 40, "a single image retains its media edge");
        check(media_end_boundary(std::vector<Image>{{-1}}, ids, 8, -1) == -1, "negative media starts are rejected");
        check(media_end_boundary(std::vector<Image>{{65}}, ids, 8, -1) == -1, "media starts beyond the prompt are rejected");
        auto ck = [](size_t n) { return FakeCk{std::vector<int32_t>(n, 1), {}}; };
        std::vector<int32_t> live(70, 1);
        std::vector<FakeCk> chain{ck(5), ck(10), ck(30), ck(40), ck(50), ck(60)}, kept;
        basalt::program::serve::select_slot_checkpoints(chain, live, eq, kept, 40);
        check(kept.size() == 4 && kept[1].ids.size() == 40 &&
                  kept[2].ids.size() == 50 && kept[3].ids.size() == 60,
              "slot admission retains the media end and two latest turn ends");
        std::vector<FakeCk> text_chain{ck(5), ck(10), ck(30), ck(40), ck(50), ck(60)}, text_kept;
        basalt::program::serve::select_slot_checkpoints(text_chain, live, eq, text_kept);
        check(text_kept.size() == 3 && text_kept[1].ids.size() == 50,
              "text admission retains its three-checkpoint policy");
        check(basalt::program::serve::slot_checkpoint_victim(text_kept, -1) == 1,
              "text turn rotation still replaces the oldest non-root checkpoint");
        for (size_t end = 61; end < 70; ++end) {
            size_t victim = basalt::program::serve::slot_checkpoint_victim(kept, 40);
            check(victim < kept.size() && kept[victim].ids.size() >= 50,
                  "question edits rotate turn ends without losing the media checkpoint");
            kept.erase(kept.begin() + (std::ptrdiff_t) victim);
            kept.push_back(ck(end));
        }
    }
    {
        const std::vector<int32_t> live(60, 1);
        auto ck = [](size_t n) { return FakeCk{std::vector<int32_t>(n, 1), {}}; };
        std::vector<FakeCk> checks{ck(5), ck(10), ck(30), ck(40), ck(50)}, kept;
        basalt::program::serve::select_slot_checkpoints(checks, live, eq, kept, 30);
        check(kept.size() == 4 && kept[0].ids.size() == 5 && kept[1].ids.size() == 30 &&
                  kept[2].ids.size() == 40 && kept[3].ids.size() == 50,
              "media admission keeps root, before-last, after-media and turn in the existing pool");
        check(basalt::program::serve::slot_checkpoint_victim(kept, 30) == 2,
              "a later turn rotates a leaf while preserving the media prefix");
        kept.erase(kept.begin() + 2);
        kept.push_back(ck(60));
        check(basalt::program::serve::slot_checkpoint_victim(kept, 30) == 2,
              "media prefix survives repeated turn rotation");
        std::vector<FakeCk> text{ck(5), ck(10), ck(30), ck(40), ck(50)}, text_kept;
        basalt::program::serve::select_slot_checkpoints(text, live, eq, text_kept);
        check(text_kept.size() == 3 && text_kept[1].ids.size() == 40,
              "text admission retains its unchanged three-checkpoint policy");
        std::vector<FakeCk> both_src{ck(5), ck(10), ck(30), ck(40), ck(50), ck(60)}, both_kept;
        basalt::program::serve::select_slot_checkpoints(both_src, std::vector<int32_t>(70, 1), eq, both_kept, 30, 40);
        check(both_kept.size() == 5 && both_kept[1].ids.size() == 30 && both_kept[2].ids.size() == 40,
              "both before-last and after-media checkpoints can be retained together");
        check(basalt::program::serve::slot_checkpoint_victim(both_kept, 30, 40) == 3,
              "turn rotation preserves both media boundaries");
    }
    {
        // a chain whose root is not first: the slot still takes it first
        const std::vector<int32_t> live = {1, 2, 3, 4, 5};
        std::vector<FakeCk> checks = {{{1, 2, 3}, {}}, {{1, 2}, {}}, {{1, 2, 3, 4}, {}}};
        std::vector<FakeCk> kept;
        basalt::program::serve::select_slot_checkpoints(checks, live, eq, kept);
        check(kept.size() == 3 && kept[0].ids.size() == 2 && kept[1].ids.size() == 3 && kept[2].ids.size() == 4 &&
                  checks.empty(),
              "the kept checkpoints leave the chain shortest first, whatever their order in it");
    }
    {
        std::vector<FakeCk> dst = {{{1, 2}, {}}, {{1, 2, 3, 4}, {}}};
        std::vector<FakeCk> src = {{{1, 2}, {}}, {{1, 2, 3, 4}, {7}}, {{1, 2, 3, 4, 5}, {}}};
        basalt::program::serve::merge_slot_checkpoints(src, dst, eq);
        check(src.empty() && dst.size() == 4 && dst[2].imgs == std::vector<int32_t>{7} && dst[3].ids.size() == 5,
              "merging idle slot 0 checkpoints back skips exact duplicates and preserves distinct checkpoints");
    }
    {
        // slot 0's root back from its slot: first in the chain again, ahead of the turn ends its admission left there
        std::vector<FakeCk> dst = {{{1, 2, 3}, {}}, {{1, 2, 3, 4}, {}}};
        std::vector<FakeCk> src = {{{1, 2}, {}}, {{1, 2, 3, 4, 5}, {}}};
        basalt::program::serve::merge_slot_checkpoints(src, dst, eq);
        check(dst.size() == 4 && dst[0].ids.size() == 2 && dst[1].ids.size() == 3 && dst[2].ids.size() == 4 &&
                  dst[3].ids.size() == 5,
              "merging slot 0's checkpoints back keeps the chain shortest first: its root first");
    }
    {
        // slot 0's turns as the serve loop runs them: each request merges the slot's checkpoints back into the solo
        // chain and checkpoints its turn end there (past --prompt-cache the evictor drops one, pinning the chain's
        // first), and its admission moves the slot's share out again.  No turn mounts the root, so its stamp is the
        // stalest of all: it outlives the turns only where the evictor pins it.
        struct StampedCk {
            std::vector<int32_t> ids;
            std::vector<int32_t> imgs;
            uint64_t used;
            bool anchor = false;
            basalt::core::ConversationCheckpoint::Source source = basalt::core::ConversationCheckpoint::kTurnEnd;
        };
        std::vector<StampedCk> chain, slot;
        uint64_t clock = 0;
        const int64_t cap = 6;   // --prompt-cache's default
        std::vector<int32_t> live(100, 1);   // the system prompt
        chain.push_back({live, {}, ++clock});
        bool root_kept = true;
        for (int32_t t = 0; t < 12; ++t) {
            basalt::program::serve::merge_slot_checkpoints(slot, chain, eq);
            live.insert(live.end(), 10, 2 + t);   // the turn
            chain.push_back({live, {}, ++clock});
            while ((int64_t) chain.size() > cap) {
                std::vector<uint64_t> stamps;
                for (const StampedCk& c : chain) stamps.push_back(c.used);
                chain.erase(chain.begin() + (std::ptrdiff_t) eviction_victim(stamps.data(), stamps.size(), cap));
            }
            basalt::program::serve::select_slot_checkpoints(chain, live, eq, slot);
            root_kept = root_kept && !slot.empty() && slot.front().ids.size() == 100;
        }
        check(root_kept, "slot 0's root outlives any number of turns: merged back first, it stays pinned");
    }
    {
        // Slot 0 parked after batch admission: middle checkpoint left behind in solo chain travels into the parked
        // slot image if it is a valid prefix, mismatched/longer checkpoints are dropped, and solo chain is emptied.
        const std::vector<int32_t> live = {1, 2, 3, 4, 5};
        const std::vector<int32_t> live_imgs = {2};
        auto imgs_below = [](const std::vector<int32_t>& imgs, int64_t pos) {
            std::vector<int32_t> out;
            for (int32_t x : imgs)
                if (x < pos) out.push_back(x);
            return out;
        };
        std::vector<FakeCk> dst = {{{1, 2}, {}}, {{1, 2, 3, 4, 5}, {2}}};
        std::vector<FakeCk> src = {
            {{1, 2}, {}},                   // duplicate of root in dst
            {{1, 2, 3}, {2}},               // orphaned middle checkpoint: valid prefix + matching images -> merged
            {{1, 2, 3, 4}, {}},             // wrong image identity -> dropped
            {{1, 9, 3}, {2}},               // diverged branch -> dropped
            {{1, 2, 3, 4, 5, 6}, {2}},      // past live -> dropped
        };
        basalt::program::serve::merge_prefix_checkpoints(src, dst, live, live_imgs, imgs_below, eq);
        check(src.empty() && dst.size() == 3 && dst[2].ids == std::vector<int32_t>({1, 2, 3}) && dst[2].imgs == std::vector<int32_t>{2},
              "merge_prefix_checkpoints keeps only valid unique prefixes and empties solo chain");
    }
    {
        // A conversation taken back from its batch slot at one of the slot's checkpoints (a client that sent the last
        // reply back in other tokens resumes at the turn end before it) keeps the slot's root too: without it the next
        // prompt that shared only the system prompt (a client that rewrote its history) was read from token 0.
        using basalt::program::serve::slot_root_checkpoint;
        auto imgs_below = [](const std::vector<int32_t>& imgs, int64_t pos) {
            std::vector<int32_t> out;
            for (int32_t x : imgs)
                if (x < pos) out.push_back(x);
            return out;
        };
        const std::vector<FakeCk> slot = {
            {{1, 2, 3, 4}, {}},           // the turn end the resume starts at
            {{1, 2}, {}},                 // the root, not first
            {{1, 2, 3}, {}},              // an older turn end
            {{1, 9}, {}},                 // another branch
        };
        const std::vector<int32_t> none;
        check(slot_root_checkpoint(slot, &slot[0], slot[0].ids, none, imgs_below, eq) == 1,
              "resumed at a turn end: the slot's shortest prefix of it is the root kept");
        const std::vector<int32_t> live = {1, 2, 3, 4, 5, 6};
        check(slot_root_checkpoint(slot, (const FakeCk*) nullptr, live, none, imgs_below, eq) == 1,
              "resumed at the slot's last token: the same root");
        const std::vector<FakeCk> lone = {{{1, 2}, {}}, {{1, 9, 9}, {}}};
        check(slot_root_checkpoint(lone, &lone[0], lone[0].ids, none, imgs_below, eq) == lone.size(),
              "resumed at the root itself: nothing shorter to add");
        const std::vector<FakeCk> pictured = {{{1, 2}, {1}}, {{1, 2, 3}, {}}, {{1, 2, 3, 4}, {}}};
        const std::vector<int32_t> with_picture = {1};
        check(slot_root_checkpoint(pictured, &pictured[2], pictured[2].ids, with_picture, imgs_below, eq) == 0,
              "a root with the conversation's picture below it is kept");
        check(slot_root_checkpoint(pictured, &pictured[2], pictured[2].ids, none, imgs_below, eq) == 1,
              "one whose picture the conversation does not have is not");
    }
    {
        // the turn checkpoint: Qwen's last turn token opens the reply's header, which the next turn may write differently
        // (#1152); Inkling's opens the user's turn only, and the next turn writes the whole prompt back (#1551)
        using basalt::program::serve::turn_boundary;
        std::vector<int64_t> q;
        turn(q, kSystem, 30);
        turn(q, kUser, 50);
        const int64_t header = (int64_t) q.size();
        turn(q, kReply, 4);
        const int64_t qn = (int64_t) q.size();
        check(turn_boundary(q, qn, 0, kTurn, kReply, true) == header, "a turn token that opens the reply: before its header");
        std::vector<int64_t> ink;
        turn(ink, kSystem, 30);
        turn(ink, kUser, 50);
        const int64_t in = (int64_t) ink.size();
        check(turn_boundary(ink, in, 0, kTurn, -1, true) == in - 1,
              "a turn token that opens the user's turn only: before a session model's last token");
        check(turn_boundary(ink, in, 0, kTurn, -1, false) == 32, "the same without a last-token read: before the last turn token");
        check(turn_boundary(ink, in, in - 1, kTurn, -1, true) == -1, "nothing past the resume: no checkpoint");
        using basalt::program::serve::tail_role_boundary;
        // two-token <turn><tail_role> opener
        std::vector<int64_t> two;
        turn(two, kSystem, 20);
        turn(two, kUser, 20);
        const int64_t two_tail = (int64_t) two.size();
        turn(two, kSystem, 5);
        const int64_t two_reply = (int64_t) two.size();
        turn(two, kReply, 2);
        check(tail_role_boundary(two, two_reply, 0, kTurn, kReply, kSystem) == two_tail,
              "two-token tail role opener steps turn_at back before the tail turn");
        // two-token template: bare tail_role_token in user prose must NOT match
        std::vector<int64_t> prose;
        turn(prose, kSystem, 10);
        turn(prose, kUser, 5);
        prose.push_back(kSystem);
        prose.insert(prose.end(), 5, 7);
        const int64_t prose_reply = (int64_t) prose.size();
        turn(prose, kReply, 2);
        check(tail_role_boundary(prose, prose_reply, 0, kTurn, kReply, kSystem) == prose_reply,
              "two-token template ignores bare tail_role_token inside user prose");
        // two-token template: leading [kTurn, kSystem] at index 0 with resume == 0 must not return 0
        std::vector<int64_t> lead = {kTurn, kSystem, 7, 7, 7, kTurn, kReply};
        check(tail_role_boundary(lead, 5, 0, kTurn, kReply, kSystem) == 5,
              "two-token opener at index 0 with resume == 0 stays at turn_at");
        // single-token <tail_role> opener (reply_role_token < 0) at exact distance 64
        std::vector<int64_t> exact64(10, 7);
        const int64_t exact64_tail = (int64_t) exact64.size();
        exact64.push_back(999);
        exact64.insert(exact64.end(), 63, 7);
        const int64_t exact64_reply = (int64_t) exact64.size();
        exact64.push_back(kTurn);
        check(tail_role_boundary(exact64, exact64_reply, 0, kTurn, -1, 999) == exact64_tail,
              "single-token tail role opener at exact distance 64 steps turn_at back");
        // single-token <tail_role> opener at distance 65 must not match
        std::vector<int64_t> far(10, 7);
        far.push_back(999);
        far.insert(far.end(), 64, 7);
        const int64_t far_reply = (int64_t) far.size();
        far.push_back(kTurn);
        check(tail_role_boundary(far, far_reply, 0, kTurn, -1, 999) == far_reply,
              "single-token tail role opener at distance 65 is ignored");
        // single-token <tail_role> at index 0 with resume == 0 must stay at turn_at
        std::vector<int64_t> single0 = {999, 7, 7, kTurn};
        check(tail_role_boundary(single0, 3, 0, kTurn, -1, 999) == 3,
              "single-token opener at index 0 with resume == 0 stays at turn_at");
        // earlier turn_token stops the scan before an older single-token occurrence
        std::vector<int64_t> blocked(10, 7);
        blocked.push_back(999);
        blocked.push_back(kTurn);
        blocked.push_back(kUser);
        blocked.insert(blocked.end(), 5, 7);
        const int64_t blocked_reply = (int64_t) blocked.size();
        blocked.push_back(kTurn);
        check(tail_role_boundary(blocked, blocked_reply, 0, kTurn, -1, 999) == blocked_reply,
              "a preceding turn_token stops the scan before an earlier tail_role_token");
        // negative resume and out-of-range turn_at are clamped safely
        check(tail_role_boundary(single0, 100, -5, kTurn, -1, 999) == 100,
              "negative resume and turn_at > ids.size() are safe");
    }
    {
        using basalt::program::serve::idle_tail;
        struct Slot {
            bool cached = true, active = false, partial = false, swapped = false, stop = false;
            int64_t p = 5;
            int32_t x = 6;
            std::vector<int32_t> ids{1, 2, 3, 4, 5}, imgs, pend;
        } sl;
        std::vector<int32_t> ids{1, 2, 3, 4, 5, 6, 7};
        bool held = true;
        auto eligible = [&](int, const auto& prefix, const auto&) { return held && std::equal(prefix.begin(), prefix.end(), ids.begin()); };
        const auto good = [&] { return idle_tail(sl, 0, 2, ids, 4, eligible); };
        check(good(), "an idle reply can extend its checkpoint through the short-read limit");
        check(!idle_tail(sl, 0, 2, ids, 3, eligible), "one row past the short-read limit keeps the original checkpoint");
        for (bool* blocked : {&sl.active, &sl.partial, &sl.swapped, &sl.stop}) {
            *blocked = true;
            check(!good(), "a busy, partial, swapped or stopped slot never lends its end");
            *blocked = false;
        }
        sl.x = 7; check(!good(), "a different next pick cannot borrow the shifted draft state"); sl.x = 6;
        held = false; check(!good(), "a lost draft window cannot be borrowed"); held = true;
        sl.ids.back() = 8; check(!good(), "an earlier divergence keeps the checkpoint"); sl.ids.back() = 5;
        sl.imgs.push_back(1); check(!good(), "media stays on checkpoint restore"); sl.imgs.clear();
        sl.pend.push_back(1); check(!good(), "deferred reads stay on checkpoint restore"); sl.pend.clear();
        check(!idle_tail(sl, 0, 5, ids, 4, eligible), "a tie keeps the selected checkpoint");
        ids.resize(5); check(!good(), "the prompt needs a token beyond the committed prefix");
    }
#include "prompt_parts_test_extra.inc"

    std::printf("%s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
