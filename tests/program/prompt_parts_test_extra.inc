// tests/program/prompt_parts_test_extra.inc - trailing test blocks of prompt_parts_test.cpp.

    {
        // another slot's start of a prompt: a decoding slot's turn checkpoint, the cells below it unchanged
        struct FakeSlot {
            bool active = false, cached = false;
            uint64_t adapter = 0;
            std::vector<int32_t> ids, imgs;
            std::vector<FakeCk> checks;
        };
        const std::vector<int32_t> prompt = {1, 2, 3, 4, 5, 6, 7, 8};
        const auto starts = [&](const std::vector<int32_t>& ids, const std::vector<int32_t>& imgs) {
            return imgs.empty() && ids.size() <= prompt.size() && std::equal(ids.begin(), ids.end(), prompt.begin());
        };
        const auto eligible = [&](int, const auto& ids, const auto& imgs) { return starts(ids, imgs); };
        std::vector<FakeSlot> slots(3);
        slots[0].active = true;   // decodes on past its turn checkpoint
        slots[0].ids = {1, 2, 3, 4, 5, 6, 9, 9, 9};
        slots[0].checks = {{{1, 2}, {}}, {{1, 2, 3, 4, 5, 6}, {}}, {{1, 2, 3, 9}, {}}};
        auto s = basalt::program::serve::slot_start(slots, 1, 0, 0, false, eligible);
        check(s.slot == 0 && s.tokens == 6 && s.at == &slots[0].checks[1],
              "a decoding slot's turn checkpoint starts a request in another slot; another branch's does not");
        check(basalt::program::serve::slot_start(slots, 0, 0, 0, false, eligible).slot == -1, "the request's own slot is no source");
        check(basalt::program::serve::slot_start(slots, 1, 1, 0, false, eligible).slot == -1, "another adapter: none");
        check(basalt::program::serve::slot_start(slots, 1, 0, 6, false, eligible).slot == -1, "nothing longer than the start already held");
        check(basalt::program::serve::slot_start(slots, 1, 0, 0, true, eligible).at == &slots[0].checks[1],
              "a decoding slot's live end is never a source");
        const auto reject_deep = [&](int slot, const auto& ids, const auto& imgs) {
            return (slot != 0 || ids.size() < 6) && starts(ids, imgs);
        };
        const auto short_start = basalt::program::serve::slot_start(slots, 1, 0, 0, false, reject_deep);
        check(short_start.slot == 0 && short_start.at == &slots[0].checks[0],
              "a refused checkpoint leaves the slot's shorter eligible checkpoint");
        check(basalt::program::serve::slot_start(slots, 1, 0, 2, false, reject_deep).slot == -1,
              "a refused checkpoint leaves the already held resume point");
        slots[0].active = false;
        check(basalt::program::serve::slot_start(slots, 1, 0, 0, false, eligible).slot == -1, "a slot that neither decodes nor keeps its conversation: none");
        slots[2].cached = true;   // idle, its whole conversation a start of the prompt
        slots[2].ids = {1, 2, 3, 4, 5, 6, 7};
        slots[2].checks = {{{1, 2, 3, 4}, {}}};
        s = basalt::program::serve::slot_start(slots, 1, 0, 0, false, eligible);
        check(s.slot == 2 && s.tokens == 4 && s.at == &slots[2].checks[0], "without live ends an idle slot gives its checkpoint");
        s = basalt::program::serve::slot_start(slots, 1, 0, 0, true, eligible);
        check(s.slot == 2 && s.tokens == 7 && s.at == nullptr, "with live ends an idle slot gives its whole conversation");
        slots[0].active = true;
        slots[2].checks = {{{1, 2, 3, 4, 5, 6}, {}}};
        s = basalt::program::serve::slot_start(slots, 1, 0, 0, false, eligible);
        check(s.slot == 0 && s.at == &slots[0].checks[1], "two slots with the same start: the first one");
        check(basalt::program::serve::slot_start(slots, 1, 0, 0, false, reject_deep).at == &slots[2].checks[0],
              "the second slot wins an equal match refused by the first slot");
        // a request in slot 1 whose only match is in the solo chain (slot 0's conversation): the longest past the floor
        const std::vector<FakeCk> solo = {{{1, 2}, {}}, {{1, 2, 3, 4, 5}, {}}, {{1, 2, 3, 9, 9, 9}, {}}, {{1, 2, 3, 4, 5}, {}}};
        check(basalt::program::serve::chain_start(solo, 0, starts) == &solo[1],
              "the solo chain: its longest checkpoint on the prompt's path, the first of equals");
        check(basalt::program::serve::chain_start(solo, 5, starts) == nullptr, "the solo chain: nothing past a longer start");
        check(basalt::program::serve::chain_start(solo, 2, starts) == &solo[1], "the solo chain past a slot's shorter start");
        // the chain a start comes from, where the restore looks up the source's root: the slot's own chain, or the solo
        // chain when that holds the longest start (slot 0's own chain is not the solo chain)
        using basalt::program::serve::chain_or_slot;
        using basalt::program::serve::slot_root_checkpoint;
        check(s.chain == &slots[0].checks, "a slot's start carries that slot's chain");
        const std::vector<FakeCk> solo_root = {{{1, 2}, {}}, {{1, 2, 3, 4, 5, 6, 7}, {}}};
        const auto t = chain_or_slot(s, 0, solo_root, 0, eligible);
        check(t.slot == 0 && t.tokens == 7 && t.at == &solo_root[1] && t.chain == &solo_root,
              "a longer start in the solo chain: that checkpoint and the solo chain");
        const auto u = chain_or_slot(s, 0, solo, 0, eligible);
        check(u.at == &slots[0].checks[1] && u.chain == &slots[0].checks,
              "a shorter start in the solo chain: the slot's start");
        const auto refused_solo = chain_or_slot(short_start, 0, solo_root, 0, reject_deep);
        check(refused_solo.at == short_start.at && refused_solo.chain == short_start.chain,
              "a refused longer start in the solo chain leaves the eligible slot start");
        const auto below = [](const std::vector<int32_t>& imgs, int64_t pos) {
            std::vector<int32_t> out;
            for (int32_t x : imgs)
                if (x < pos) out.push_back(x);
            return out;
        };
        const auto same = [](const int32_t* a, size_t n_ids, const int32_t* b) { return std::equal(a, a + n_ids, b); };
        const std::vector<int32_t> no_imgs;
        check(slot_root_checkpoint(*t.chain, t.at, t.at->ids, no_imgs, below, same) == 0,
              "from the solo chain: the root comes from the solo chain");
        const std::vector<FakeCk> slot0_own;   // slot 0's own chain while the solo session holds its conversation
        check(slot_root_checkpoint(slot0_own, t.at, t.at->ids, no_imgs, below, same) == slot0_own.size(),
              "slot 0's own chain gives no root for a solo-chain start");
        check(slot_root_checkpoint(*s.chain, s.at, s.at->ids, no_imgs, below, same) == 0,
              "from another slot: the root comes from that slot's chain");
    }
    {
        // #2885: a user turn, then tool calls that send every reply back with its reasoning (exact continuations), then
        // the next user turn, whose history the template renders without those replies' reasoning: it parts from the
        // held ids right after the first reply's header, at the user turn's own turn end.  The slot keeps that turn end
        // (the anchor) through any number of tool calls, and it counts as the session's turn for the slot pick.
        using Ck = basalt::core::ConversationCheckpoint;
        const auto ck = [](int n, Ck::Source source) {
            Ck c;
            c.source = source;
            c.ids.assign((size_t) n, 1);
            return c;
        };
        std::vector<Ck> slot{ck(100, Ck::kRoot), ck(200, Ck::kTurnEnd)};   // the system prompt; the user turn's end
        basalt::program::serve::mark_turn_anchor(slot, 200);
        check(slot[1].anchor && !slot[0].anchor, "the user turn's end is the chain's anchor, the root is not");
        constexpr size_t most = basalt::program::conv_cache::kSlotCheckpoints + 1;   // with an anchor, one more
        for (int t = 1; t <= 6; ++t) {   // tool calls: each request's turn end, the anchor left where it is
            while (slot.size() >= most) slot.erase(slot.begin() + (std::ptrdiff_t) basalt::program::serve::slot_checkpoint_victim(slot));
            slot.push_back(ck(200 + 300 * t, Ck::kTurnEnd));
        }
        check(slot.size() == 4 && slot[0].ids.size() == 100 && slot[1].ids.size() == 200 && slot[1].anchor &&
                  slot[2].ids.size() == 1700 && slot[3].ids.size() == 2000,
              "six tool calls later the slot still holds the root, the anchor and the two latest turn ends");
        check(!basalt::core::conversation_keeps_latest_turn(slot, 200),
              "the latest turn rule alone does not see the next user turn (turn ends past it)");
        check(basalt::core::conversation_keeps_anchor(slot, 200) && basalt::core::conversation_keeps_anchor(slot, 203),
              "the next user turn keeps the anchor, also when it shares a reply header's first tokens past it");
        check(!basalt::core::conversation_keeps_anchor(slot, 100) && !basalt::core::conversation_keeps_anchor(slot, 199),
              "a prompt that parts before the anchor (a shared system prompt) does not keep it");
        std::vector<Ck> chain = std::move(slot), kept;
        const std::vector<int32_t> live(2100, 1);
        const auto same = [](const int32_t* a, size_t n_ids, const int32_t* b) { return std::equal(a, a + n_ids, b); };
        basalt::program::serve::select_slot_checkpoints(chain, live, same, kept);
        check(kept.size() == 4 && kept[1].ids.size() == 200 && kept[1].anchor,
              "an admission keeps the anchor beside the root and the latest turn ends");
        basalt::program::serve::mark_turn_anchor(kept, 2000);
        check(!kept[1].anchor && kept[3].anchor, "the next run of tool calls starts at its own turn end");
        std::vector<Ck> only{ck(100, Ck::kRoot), ck(200, Ck::kTurnEnd)};
        only[1].anchor = true;
        check(basalt::program::serve::slot_checkpoint_victim(only) == 1, "with nothing else left the anchor can go");
    }
    {
        using basalt::program::serve::stride_stops;
        using V = std::vector<int64_t>;
        constexpr int64_t kEvery = 16384;
        check(stride_stops(0, 104310, -1, kEvery, 4) == V({32768, 49152, 65536, 81920}),
              "a long message: its four deepest multiples, none within half a stride of its end");
        check(stride_stops(81920, 104312, -1, kEvery, 4).empty(), "resumed at the deepest: no stop is read again");
        check(stride_stops(65536, 104320, -1, kEvery, 4) == V({81920}),
              "resumed at an earlier one: the stops after it are those of a fresh read");
        check(stride_stops(60000, 104310, -1, kEvery, 4) == V({81920}) && stride_stops(50000, 104310, -1, kEvery, 4) == V({65536, 81920}),
              "a read that starts between multiples keeps their grid, and takes none within half a stride");
        check(stride_stops(0, 104310, 50000, kEvery, 4) == V({16384, 32768, 65536, 81920}), "none beside the root");
        check(stride_stops(0, 16384 + 8191, -1, kEvery, 4).empty() && stride_stops(0, 16384 + 8192, -1, kEvery, 4) == V({16384}),
              "a message shorter than a stride and a half is read whole");
        check(stride_stops(0, 104310, -1, 0, 4).empty() && stride_stops(200, 100, -1, kEvery, 4).empty() &&
                  stride_stops(0, 0, -1, kEvery, 4).empty(), "off, or nothing to read: none");
        check(stride_stops(0, 1000, -1, 1, 2) == V({998, 999}), "a stride of one");
        check(stride_stops(0, 1000, -1, INT64_MAX, 4).empty() && stride_stops(0, INT64_MAX, -1, INT64_MAX, 4).empty(),
              "the largest stride overflows nothing");
    }
    {
        using Ck = basalt::core::ConversationCheckpoint;
        using namespace basalt::program::serve;
        const auto ck = [](int n, Ck::Source source, uint64_t used = 0) {
            Ck c;
            c.source = source;
            c.used = used;
            c.ids.assign((size_t) n, 1);
            return c;
        };
        const auto lens = [](const std::vector<Ck>& v) {
            std::vector<size_t> n;
            for (const Ck& c : v) n.push_back(c.ids.size());
            return n;
        };
        using L = std::vector<size_t>;
        const auto same = [](const int32_t* a, size_t n_ids, const int32_t* b) { return std::equal(a, a + n_ids, b); };
        const auto P = Ck::kPeriodic, T = Ck::kTurnEnd, R = Ck::kRoot;
        std::vector<int64_t> ids(65540, kText);
        ids[65536] = kTurn;
        const auto source_at = [&](int n) {
            return part_checkpoint_source(ids, n, 65536, kTurn, false, n == 32768 || n == 49152);
        };
        std::vector<Ck> sys;
        for (int n : {32768, 49152, 65536, 65539}) sys.push_back(ck(n, source_at(n), sys.size() + 1));
        check(sys[0].source == P && sys[1].source == P && sys[2].source == R && sys[3].source == T,
              "aligned cuts inside a long system leave the full system as the first ordinary checkpoint");
        check(slot_checkpoint_victim(sys) == 3 && pool_stride_victim(std::vector<std::vector<Ck>*>{&sys}) == std::pair<size_t, size_t>{0, 0},
              "turn rotation and pool pressure both preserve the full system root");
        ids[65536] = kText;
        ids[13] = kTurn;
        check(source_at(32768) == T && source_at(49152) == T,
              "a user document keeps its original early edit checkpoints");
        ids.resize(32769);
        ids[13] = kText;
        check(root_boundary(ids, 32769, kTurn, -1, 256) < 0, "a shortened system alone cannot promote an edit cut");
        ids[32768] = kTurn;
        check(root_boundary(ids, 32769, kTurn, -1, 256) == 32768, "a real turn at the edit cut can promote it");

        std::vector<Ck> chain{ck(10, R), ck(20, T), ck(30, T), ck(40, P), ck(50, P), ck(60, P), ck(70, P), ck(80, P), ck(90, T)}, kept;
        check(chain_stride_victim(chain) == 3, "a chain past its strides drops the shallowest");
        select_slot_checkpoints(chain, std::vector<int32_t>(95, 1), same, kept);
        check(lens(kept) == L({10, 30, 50, 60, 70, 80, 90}) && lens(chain) == L({20, 40}),
              "a slot keeps its root and two latest turn ends as without strides, and the four deepest strides");
        check(chain_stride_victim(kept) == kept.size(), "four strides are no more than a chain holds");
        check(slot_checkpoint_victim(kept) == 1, "turn ends rotate past the strides");
        std::vector<Ck> headless{ck(40, P), ck(50, P), ck(90, T), ck(95, T)};
        check(slot_checkpoint_victim(headless) == 3, "no root: the shortest turn end stands for it, not a stride");
        kept.clear();
        std::vector<Ck> cut{ck(10, R), ck(40, P), ck(50, P), ck(90, T)};
        select_slot_checkpoints(cut, std::vector<int32_t>(45, 1), same, kept);
        check(lens(kept) == L({10, 40}), "a stride past the slot's tokens is not kept");

        kept.clear();
        std::vector<Ck> bare{ck(40, P), ck(50, P)};
        select_slot_checkpoints(bare, std::vector<int32_t>(95, 1), same, kept);
        check(lens(kept) == L({40, 50}) && bare.empty(), "strides alone (the turn end still to come) go to the slot too");

        std::vector<Ck> a{ck(10, R, 1), ck(40, P, 5), ck(90, T, 2)}, b{ck(40, P, 4), ck(50, P, 6), ck(90, T, 3)}, none;
        using At = std::pair<size_t, size_t>;
        check(pool_stride_victim(std::vector<std::vector<Ck>*>{&none, &a, &b}) == At{2, 0},
              "a full pool drops the least recently used stride first, before any older turn end");
        std::vector<Ck> turns{ck(10, R, 1), ck(90, T, 2)};
        check(pool_stride_victim(std::vector<std::vector<Ck>*>{&turns, &none}) == At{2, 0}, "no stride left: none");

        const std::vector<basalt::core::ConversationImageKey> no_imgs;
        const auto below = [&](const std::vector<basalt::core::ConversationImageKey>&, int64_t) { return no_imgs; };
        const std::vector<Ck> source{ck(40, P), ck(50, P), ck(90, T)};
        check(slot_root_checkpoint(source, &source[1], source[1].ids, no_imgs, below, same) == source.size(),
              "a conversation resumed in another slot takes no stride for its root");

        kept.clear();
        std::vector<Ck> many{ck(10, R), ck(20, T), ck(30, T), ck(40, T), ck(50, T), ck(60, T)};
        select_slot_checkpoints(many, std::vector<int32_t>(70, 1), same, kept, -1, -1, 5);
        check(lens(kept) == L({10, 30, 40, 50, 60}) && lens(many) == L({20}),
              "slot_limit keeps the root and the latest turn ends up to that limit");
    }
