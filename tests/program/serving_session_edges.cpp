#include "serving_session_fixture.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"

#include "basalt/core/progress.hpp"
#include "../platform/file_lease.hpp"

#include <filesystem>
#include <thread>

using namespace serving_session_test;

namespace {

template <class F>
bool within(int ms, F&& done) {
    for (; ms > 0 && !done(); --ms) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    return done();
}

// A restore from disk that hangs beside a decoding slot. A write lease on the state's file holds the read at its open().
void restore_that_hangs(const std::string& dir, bool stop) {
    const std::vector<int32_t> prompt(8193, 17), prefix(8192, 17);
    uint64_t counted = 0;
    for (const bool sizing : {true, false}) {
        Fixture fixture(false, 0, 2);
        auto& rt = *fixture.runtime;
        auto& store = rt.disk;
        check(store.open(dir, 17, sizing ? 16 << 20 : counted * 3 / 2, fixture.error), "the hanging read's disk tier opens");
        if (sizing) {
            check(store.put(fixture.image(prefix), 16 << 20), "the hanging read's image queues to disk");
            store.flush();
            counted = store.stats().counted;
            continue;
        }
        std::filesystem::path state;
        for (const auto& file : std::filesystem::directory_iterator(dir))
            if (file.path().filename().string().find("-s") != std::string::npos) state = file.path();
        check(!state.empty(), "the image has a state file");
        file_lease::Lease lease(state);
        check(lease.opened(), "the state file opens");
        if (!lease.held()) {
            std::puts("SKIP: no file lease here");
        } else {
            fixture.admit(0, fixture.hold(std::vector<int32_t>(128, 5)), true, stop ? 100000 : 64);
            auto second = fixture.image(std::vector<int32_t>(8192, 23));
            const auto beats = [] { return basalt::core::progress().beats.load(); };
            bool waits = false, kept = false, as_meant = false;
            std::thread other([&] {
                waits = within(10000, [&] { return lease.wanted(); });
                kept = !store.put(std::move(second), 16 << 20);   // room for one image, and that one is being read
                if (stop) {
                    rt.stop_req.store(true);
                    const uint64_t from = beats();
                    as_meant = within(5000, [&] { return beats() > from + 100; });
                } else {
                    as_meant = within(50, [&] {   // the slot ends; then nothing moves
                        const uint64_t from = beats();
                        std::this_thread::sleep_for(std::chrono::milliseconds(100));
                        return beats() == from;
                    });
                }
                lease.release();
            });
            const int64_t from = fixture.admit(1, fixture.hold(prompt), false);
            other.join();
            check(waits, "the read waits for the lease");
            check(kept, "an image being read is not evicted");
            check(as_meant, stop ? "a STOP leaves the decoding slot its windows" : "a read that hangs gives the watchdog no beat");
            if (!stop) check(from == 8192, "the read goes on and restores the image");
            rt.bs[0].stop = true;
            fixture.finish();
        }
    }
    std::error_code error;
    std::filesystem::remove_all(dir, error);
}

using Reads = std::vector<std::pair<int64_t, int>>;

// A lone read's chunks are wider than the boundary at which they can end early. Nobody asks: each is read whole. A request that
// arrives while one runs ends it at that boundary; the read then goes on from there to the state of one that was not cut.
void wide_chunk_gives_way(int slot, int tokens) {
    constexpr int kWide = 16384, kHome = 8192;
    std::vector<int32_t> ids((size_t) tokens);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) (i % 199) + 1;
    const int last = tokens - 1;   // the first window reads the prompt's last token
    const Reads whole = last > kWide ? Reads{{0, kWide}, {kWide, last - kWide}} : Reads{{0, last}};
    const std::string ask = "BYIELD " + std::to_string(slot);
    const auto prepare = [&](Fixture& fixture, bool cuts, const std::string& line) -> Session& {
        Session& s = *fixture.sessions[(size_t) slot];
        s.window_rows_ = 4096;
        s.alone_rows_ = kWide;
        s.cut_rows_ = cuts ? kHome : 0;
        s.leaves_rows = true;
        if (!line.empty())
            s.on_layer = [&fixture, line](int layer) {
                if (layer == 1) fixture.runtime->in_lines.push_back(line);
            };
        return s;
    };
    const auto waits = [](Fixture& fixture, int b) {
        auto& lines = fixture.runtime->in_lines;
        return admission_yield_line(lines, b) != lines.end();
    };

    Fixture lone(true, 0, 2);
    const Session& straight = prepare(lone, true, "");
    check(lone.admit(slot, lone.hold(ids)) == 0 && straight.reads == whole, "with nobody waiting every chunk is as wide as the grid");
    lone.finish();

    Fixture met(true, 0, 2);
    Session& session = prepare(met, true, ask);
    const auto owner = met.hold(ids);
    met.admit(slot, owner);
    const auto& held = met.runtime->bs[(size_t) slot];
    check(session.reads == Reads{{0, kHome}}, "a request that arrives inside the chunk ends it at the boundary");
    check(met.runtime->burst_held == kHome && met.runtime->pp_reached == kHome && met.counts.read_tokens == kHome,
          "the burst and prompt progress count only the completed rows");
    check(held.partial && !held.active && held.ids.size() == (size_t) kHome && session.cells.size() == (size_t) kHome,
          "the slot holds the rows before the boundary, no more");
    check(met.runtime->last_yielded_slot == slot && met.runtime->last_yielded_at == kHome,
          "the engine reports the boundary the read gave way at");
    check(!waits(met, slot), "the parked read has taken its line");
    session.on_layer = {};
    session.reads.clear();
    check(met.admit(slot, owner) == kHome, "the request goes on from the boundary");
    check(session.reads == (last > kWide ? Reads{{kHome, kWide - kHome}, {kWide, last - kWide}} : Reads{{kHome, last - kHome}}),
          "only the rows after the boundary are read, on the same grid");
    met.finish();
    check(session.cells == straight.cells && session.state.hash == straight.state.hash,
          "the cut read and its reply end in the state of a read in one go");

    Fixture aside(true, 0, 2);
    const Session& untouched = prepare(aside, true, "BYIELD " + std::to_string(1 - slot));
    aside.admit(slot, aside.hold(ids));
    check(untouched.reads == whole && aside.runtime->bs[(size_t) slot].active, "a line for another slot does not end the chunk");
    check(waits(aside, 1 - slot), "a chunk that looks for its own line leaves the others queued");
    aside.runtime->in_lines.clear();
    aside.finish();

    Fixture bound(true, 0, 2);
    const Session& uncut = prepare(bound, false, ask);
    bound.admit(slot, bound.hold(ids));
    check(uncut.reads == Reads{whole.front()}, "a model whose chunks run whole reads this one to its end");
    check(bound.runtime->bs[(size_t) slot].partial == (last > kWide), "it gives way there when more follows");
    bound.runtime->in_lines.clear();
    bound.finish();
}
}  // namespace

void serving_session_edges() {
    const std::vector<int32_t> prompt(8193, 17);
    const std::vector<int32_t> prefix(prompt.begin(), prompt.end() - 1);
    {
        Fixture fixture(true);
        auto& rt = *fixture.runtime;
        const auto handle = fixture.hold(prompt);
        rt.in_lines.push_back("BGEN 0 4 #" + std::to_string(handle));
        rt.stop_request();
        check(rt.dispatch() == Flow::next, "an early STOP reaches the request parser");
        check(!rt.bs[0].active && !rt.stop_req.load(), "the stopped admission retires without a running slot");
        fixture.admit(1, handle);
        check(rt.bs[1].active, "a new admission does not inherit the stop");
        fixture.finish();
    }
    {
        Fixture fixture(true);
        auto& rt = *fixture.runtime;
        // A one-token prompt, like a fully reused prefix, skips every prefill chunk.
        rt.in_lines.push_back("SGEN 0 4 17");
        rt.stop_request();
        check(rt.dispatch() == Flow::next, "a stopped one-token prompt returns to dispatch");
        check(fixture.sessions[0]->cells.empty(), "STOP before the first window prevents decoding");
    }
    for (const bool slots : {false, true}) {
        Fixture fixture(false);
        auto saved = fixture.image(prefix);
        const size_t bytes = saved.bytes();
        if (slots) fixture.runtime->conversations->put_slot(std::move(saved), 6);
        else check(fixture.runtime->conversations->put(std::move(saved)), "the initial RAM image parks");
        const auto handle = fixture.hold(prompt);
        for (int slot = 0; slot < 6; ++slot) {
            check(fixture.admit(slot, handle, slot < 5) == 8192, "every receiver restores the deepest parked checkpoint");
            check(fixture.runtime->conversations->bytes() == bytes, "all receivers borrow a single RAM image");
            check(fixture.runtime->conversations->slot_size() == (size_t) slots,
                  "borrowing preserves the image's budget category");
        }
        fixture.finish();
        check(fixture.counts.full_reads == 0 && fixture.counts.host_restores == 6,
              "a RAM-only warm wave performs no complete prompt read");
    }
    {
        Fixture fixture(false);
        check(fixture.runtime->conversations->put(fixture.image(prefix)), "the cancellation image parks");
        const size_t bytes = fixture.runtime->conversations->bytes();
        const auto handle = fixture.hold(prompt);
        fixture.sessions[0]->on_restore = [&] { fixture.runtime->stop_req.store(true); };
        fixture.admit(0, handle);
        check(!fixture.runtime->bs[0].active && fixture.runtime->admit_slot == -1,
              "cancellation during restore leaves no admitted slot");
        check(fixture.runtime->conversations->bytes() == bytes, "cancellation returns its RAM image once");
        fixture.sessions[0]->on_restore = {};
        check(fixture.admit(1, handle) == 8192, "a sibling uses the cancelled receiver's returned image");
        fixture.finish();
        check(fixture.counts.full_reads == 0, "a cancelled restore does not force another full read");
    }
    {
        Fixture fixture(true);
        const auto handle = fixture.hold(prompt);
        fixture.sessions[0]->on_read = [&] { fixture.runtime->stop_req.store(true); };
        fixture.admit(0, handle);
        check(!fixture.runtime->bs[0].active, "a leader cancelled in prefill does not own a running slot");
        fixture.sessions[0]->on_read = {};
        check(fixture.admit(1, handle) == 0, "a cancelled leader without a completed checkpoint admits a new leader");
        check(fixture.admit(2, handle) == 8192, "followers reuse the replacement leader");
        fixture.finish();
        check(fixture.counts.full_reads == 2, "only the cancelled leader and its replacement start at zero");
    }
    for (const auto failure : {Status::Refused, Status::Error}) {
        Fixture fixture(false);
        check(fixture.runtime->conversations->put(fixture.image(prefix)), "the failed-restore image parks");
        const size_t bytes = fixture.runtime->conversations->bytes();
        const auto handle = fixture.hold(prompt);
        fixture.sessions[0]->restore_status = failure;
        check(fixture.admit(0, handle) == 0, "a failed RAM restore safely rereads its receiver");
        check(fixture.runtime->conversations->bytes() == bytes, "a refused or failed RAM restore preserves the valid source");
        check(fixture.admit(1, handle) == 8192, "the next receiver still restores the valid RAM image");
        fixture.finish();
    }
    {
        Fixture fixture(false);
        auto invalid = fixture.image(prefix);
        invalid.live.state_a.resize(invalid.live.state_a.size() - 1);
        check(fixture.runtime->conversations->put(std::move(invalid)), "the obsolete checkpoint image parks");
        check(fixture.admit(0, fixture.hold(prompt)) == 0, "an obsolete checkpoint layout rereads safely");
        check(fixture.runtime->conversations->size() == 0, "an invalid borrowed image is discarded");
        fixture.finish();
    }
    {
        Fixture fixture(false, 1);
        const auto handle = fixture.hold(prompt);
        fixture.admit(0, handle);
        check(fixture.admit(1, handle) == 0, "an undersized RAM tier falls back without an over-budget image");
        check(fixture.runtime->conversations->bytes() <= 1, "active-source capture respects the RAM budget");
        fixture.finish();
    }
    for (const size_t budget : {size_t(0), size_t(1 << 20)}) {
        Fixture fixture(false, budget, 1);
        auto image = fixture.image(prefix);
        if (budget) check(fixture.runtime->conversations->put(std::move(image)), "the solo budgeted image parks");
        else fixture.runtime->conversations->put_slot(std::move(image), 1);
        check(fixture.admit(0, fixture.hold(prompt)) == 8192, "a sole receiver restores its deepest match");
        fixture.finish();
        check(fixture.runtime->conversations->size() == 0, "a sole receiver still consumes its deepest parked image");
    }
    {
        Fixture fixture(true);
        fixture.options.prompt_cache = 6;
        std::vector<int32_t> leader(20000, 9);
        fixture.hold(leader);
        check(fixture.runtime->shared_prompt_cuts(leader).empty(),
              "a lone long prompt keeps its ordinary chunking without an unconditional prefix cut");
        auto single = leader;
        single[8192] = 10;
        fixture.hold(single);
        check(fixture.runtime->shared_prompt_cuts(leader) == std::vector<int64_t>{8192},
              "a concurrent follower adds only the exact shared boundary");
        fixture.options.prompt_cache = 2;
        for (int cut = 2048; cut < 16384; cut += 2048) {
            auto follower = leader;
            follower[(size_t) cut] = 10;
            fixture.hold(follower);
        }
        const auto cuts = fixture.runtime->shared_prompt_cuts(leader);
        check(cuts == std::vector<int64_t>{2048}, "shared anchors leave space for the turn in a two-checkpoint cache");
        fixture.options.prompt_cache = 0;
        check(fixture.runtime->prefix_min() == 0 && fixture.runtime->shared_prompt_cuts(leader).empty(),
              "disabled checkpoints advertise no coalescing");
        Fixture no_copy(false, 0);
        check(no_copy.runtime->prefix_min() == 0 && no_copy.runtime->shared_prompt_cuts(leader).empty(),
              "adapters without direct slot copy or RAM tier advertise no coalescing");
        Fixture ram_copy(false, 16 << 20);
        check(ram_copy.runtime->prefix_min() > 0,
              "enabling the RAM tier advertises coalescing when direct slot copy is absent");
        Fixture gated(true, 16 << 20);
        gated.options.prompt_cache = 6;
        gated.hold(leader);
        gated.hold(single);
        gated.sessions[0]->sharing_prefixes = false;
        check(gated.runtime->slots_copy_checkpoints(),
              "gating mid-prompt prefix sharing keeps ordinary checkpoint copying enabled");
        check(gated.runtime->prefix_min() == 0 && gated.runtime->shared_prompt_cuts(leader).empty(),
              "adapters with shares_prompt_prefixes() == false disable coalescing even with copy and RAM tier enabled");
    }
    {
        Fixture fixture(true);
        constexpr int n = 1 << 20;
        fixture.options.max_context = n + 8;
        std::vector<int32_t> leader(n, 9);
        fixture.hold(leader);
        for (int tail = 2; tail <= 6; ++tail) {
            leader[(size_t) (n - tail)] = 10;
            fixture.hold(leader);
            leader[(size_t) (n - tail)] = 9;
        }
        const auto start = std::chrono::steady_clock::now();
        const auto cuts = fixture.runtime->shared_prompt_cuts(leader);
        const std::chrono::duration<double, std::milli> elapsed = std::chrono::steady_clock::now() - start;
        check(cuts == std::vector<int64_t>{n - 6, n - 5, n - 4, n - 3, n - 2},
              "million-token prompts keep each late divergence and omit the leader's own end");
        std::printf("shared_prompt_cuts: 6 held x %d tokens in %.3f ms\n", n, elapsed.count());
    }
    {
        Fixture fixture(true);
        fixture.options.prompt_cache = 3;
        fixture.options.turn_token = 211;
        fixture.options.system_role_token = 1;
        fixture.options.reply_role_token = 3;
        std::vector<int32_t> chat(8193, 17);
        chat[0] = chat[4096] = chat[8188] = 211;
        chat[1] = 1;
        chat[4097] = 2;
        chat[8189] = 3;
        auto earlier = chat;
        earlier[2048] = 99;
        fixture.hold(earlier);
        check(fixture.admit(0, fixture.hold(chat)) == 0, "the first system prompt is read once");
        fixture.finish();
        for (int turn = 0; turn < 6; ++turn) {
            chat[4098] = 40 + turn;
            check(fixture.admit(0, fixture.hold(chat)) >= 4096,
                  "sharing anchors preserve the semantic system root across unrelated turns");
            fixture.finish();
        }
        chat[4097] = 9;
        check(fixture.admit(0, fixture.hold(chat)) == 4096,
              "the declared system root at 4096 remains intact after unrelated turns and periodic cuts");
        fixture.finish();
        check(fixture.counts.full_reads == 1, "sharing checkpoints do not turn warm system roots into full rereads");
    }
    for (const auto& [slots, prompt_cache] : {std::pair{1, 3}, std::pair{2, 2}}) {
        // A live-slot restore in a pool with room for three states: root 512, the older turn 800, the last user turn
        // 1400 and the new turn 1800.  The older turn leaves; user_at stays beside root and turn_at as a turn checkpoint.
        Fixture fixture(true, 16 << 20, slots);
        auto& rt = *fixture.runtime;
        fixture.options.prompt_cache = prompt_cache;
        fixture.options.prompt_cache_root = 256;
        fixture.options.turn_token = 211;
        fixture.options.reply_role_token = 3;
        fixture.options.system_role_token = 1;
        rt.check_pool = 3;
        rt.check_bytes = sizeof(Session::Head);
        std::vector<int32_t> first(810, 17);
        first[0] = 5;
        first[512] = 211;
        first[513] = 2;
        first[800] = 211;
        first[801] = 3;
        check(fixture.admit(0, fixture.hold(first)) == 0, "the first bounded-pool turn reads from the start");
        fixture.finish();
        check(rt.bs[0].checks.size() == 2 && rt.bs[0].checks[0].ids.size() == 512 &&
                  rt.bs[0].checks[0].source == ConvCheckpoint::kRoot && rt.bs[0].checks[1].ids.size() == 800 &&
                  rt.bs[0].checks[1].source == ConvCheckpoint::kTurnEnd,
              "the first turn keeps only its root and turn end in a three-state pool");
        std::vector<int32_t> second = rt.bs[0].ids;
        const size_t live_size = second.size();
        check(live_size < 1810, "the generated reply is shorter than the next prompt");
        second.resize(1810, 17);
        second[1400] = 211;
        second[1401] = 2;
        second[1800] = 211;
        second[1801] = 3;
        const int64_t reused = fixture.admit(0, fixture.hold(second));
        check(reused == (int64_t) live_size, "the second turn restores the live slot's whole conversation");
        fixture.finish();
        const auto& kept = rt.bs[0].checks;
        check(kept.size() == 3 && kept[0].ids.size() == 512 && kept[0].source == ConvCheckpoint::kRoot &&
                  kept[1].ids.size() == 1400 && kept[1].source == ConvCheckpoint::kTurnEnd &&
                  kept[2].ids.size() == 1800 && kept[2].source == ConvCheckpoint::kTurnEnd,
              "a bounded pool keeps the user-turn checkpoint beside root and turn end");
        std::vector<int32_t> edited = second;
        edited[1700] = 23;
        check(fixture.admit(0, fixture.hold(edited)) == 1400,
              "editing inside the last user turn reuses the retained user-turn checkpoint");
        fixture.finish();
        check(fixture.counts.full_reads == 1, "the live-slot restore and user-turn edit add no full prompt read");
    }
    // Appending just the reply terminator before the next user turn must not split the read there.
    // Reuse the last turn end if close; for a long reply preserve the live state before overwriting it.
    for (const int reply_end : {810, 1100}) {
        Fixture fixture(true, 0, 2);
        auto& rt = *fixture.runtime;
        fixture.options.prompt_cache = 2;
        fixture.options.prompt_cache_root = 256;
        fixture.options.turn_token = 211;
        fixture.options.reply_role_token = 3;
        rt.check_pool = 3;
        fixture.sessions[0]->fold_turn_limit = 64;
        std::vector<int32_t> first(reply_end, 17);
        first[512] = first[800] = 211;
        first[513] = 2;
        first[801] = 3;
        check(fixture.admit(0, fixture.hold(first)) == 0, "start an append-only chat");
        fixture.finish();
        auto second = rt.bs[0].ids;
        const int64_t live = (int64_t) second.size();
        second.insert(second.end(), {17, 17, 211, 2});
        second.resize(1500, 17);
        second.insert(second.end(), {211, 3, 17});
        std::vector<int64_t> stops;
        fixture.sessions[0]->on_read = [&] { stops.push_back(fixture.sessions[0]->state.position); };
        check(fixture.admit(0, fixture.hold(second)) == live, "an append consumes the full live reply");
        fixture.finish();
        fixture.sessions[0]->on_read = {};
        check(stops == std::vector<int64_t>{1500, 1502}, "no additional prefill for the reply terminator");
        second[1400] = 23;
        check(fixture.admit(0, fixture.hold(second)) == (reply_end == 810 ? 800 : live),
              "the edit replays only from the nearby turn end or the saved live reply");
        fixture.finish();
        check(fixture.counts.full_reads == 1, "editing the append does not reread the chat");
        second[700] = 29;
        check(fixture.admit(0, fixture.hold(second)) == 512,
              "editing an older turn still falls back to the preserved system root");
        fixture.finish();
        check(fixture.counts.full_reads == 1, "an older edit also avoids rereading the conversation");
    }
    // A short system prompt below the configured root threshold is not an editable conversation history.
    {
        Fixture fixture(true, 0, 1);
        fixture.options.prompt_cache_root = 256;
        fixture.options.turn_token = 211;
        fixture.options.reply_role_token = 3;
        fixture.options.system_role_token = 1;
        std::vector<int32_t> first(803, 17);
        first[0] = first[105] = first[800] = 211;
        first[1] = 1;
        first[106] = 2;
        first[801] = 3;
        std::vector<int64_t> stops;
        fixture.sessions[0]->on_read = [&] { stops.push_back(fixture.sessions[0]->state.position); };
        check(fixture.admit(0, fixture.hold(first)) == 0, "first user message starts from zero");
        fixture.finish();
        check(stops == std::vector<int64_t>{800, 802}, "do not split a first message at a short system prompt");
    }
    // A new turn and an edit to it must not strand the preceding editable turn when the chain fits.
    {
        Fixture fixture(true, 0, 2);
        fixture.options.prompt_cache = 4;
        fixture.options.prompt_cache_root = 256;
        fixture.options.turn_token = 211;
        fixture.options.reply_role_token = 3;
        fixture.sessions[0]->fold_turn_limit = 64;
        std::vector<int32_t> history(1503, 17);
        history[512] = history[800] = history[1100] = history[1500] = 211;
        history[513] = history[1101] = 2;
        history[801] = history[1501] = 3;
        check(fixture.admit(0, fixture.hold(history)) == 0, "read a conversation with a shared root");
        fixture.finish();
        auto next = fixture.runtime->bs[0].ids;
        const int64_t live = (int64_t) next.size();
        next.insert(next.end(), {17, 17, 211, 2});
        next.resize(1800, 17);
        next.insert(next.end(), {211, 3, 17});
        check(fixture.admit(0, fixture.hold(next)) == live, "append from a live reply with an older user turn");
        fixture.finish();
        next[1700] = 23;
        check(fixture.admit(0, fixture.hold(next)) == 1500, "edit the append from its nearby retained turn");
        fixture.finish();
        history[1400] = 29;
        check(fixture.admit(0, fixture.hold(history)) == 1100, "editing the preceding turn still reuses its prefix");
        fixture.finish();
    }
    // Start with history already present. The next request may be assigned a different slot.
    for (const int slots : {1, 2}) {
        Fixture fixture(true, 0, slots);
        fixture.options.prompt_cache = 3;
        fixture.options.prompt_cache_root = 2048;
        fixture.options.turn_token = 211;
        fixture.options.reply_role_token = 3;
        std::vector<int32_t> history(532, 17);
        history[105] = history[240] = history[518] = history[529] = 211;
        history[106] = history[519] = 2;
        history[241] = history[530] = 3;
        auto prime = history;
        prime.insert(prime.begin() + 521, 20);
        check(fixture.admit(0, fixture.hold(prime)) == 0, "cold history starts from zero");
        fixture.finish();
        check(fixture.admit(slots - 1, fixture.hold(history)) == 518,
              "the receiving slot resumes at the exact last user boundary, excluding the discarded suffix");
        fixture.finish();
    }
    const std::string dir = basalt::platform::temp_dir() + "/basalt-serving-state-" +
                            std::to_string(basalt::platform::process_id());
    const std::string spill_dir = dir + "-spill";
    {
        size_t bytes = 0;
        { Fixture sized(false); bytes = sized.image(prefix).bytes(); }
        Fixture fixture(false, bytes * 3 / 2, 2);   // room for one image beside the few cells of the other tier's figures
        auto& rt = *fixture.runtime;
        check(rt.disk.open(spill_dir, 17, 16 << 20, fixture.error), "the spill test's disk tier opens");
        rt.conversations->set_spill(true);
        check(rt.conversations->put(fixture.image(prefix)), "the borrowed image parks");
        // another conversation takes the borrowed image's room while the restore runs, so its return pushes that one out
        fixture.sessions[0]->on_restore = [&] {
            check(rt.conversations->put(fixture.image(std::vector<int32_t>(8192, 23))), "a second image parks meanwhile");
        };
        check(fixture.admit(0, fixture.hold(prompt)) == 8192, "the receiver restores the borrowed image");
        fixture.sessions[0]->on_restore = {};
        check(rt.conversations->take_spilled().empty(), "no conversation waits unseen between the two tiers");
        rt.disk.flush();
        check(rt.disk.stats().written == 1, "the conversation pushed out by a returning image reaches the disk");
        fixture.finish();
    }
    std::error_code gone;
    std::filesystem::remove_all(std::filesystem::path(reinterpret_cast<const char8_t*>(spill_dir.c_str())), gone);
    {
        Fixture fixture(false, 0);
        auto& store = fixture.runtime->disk;
        check(store.open(dir, 17, 16 << 20, fixture.error), "the serving test disk tier opens");
        check(store.put(fixture.image(prefix), 16 << 20), "the shared prompt image queues to disk");
        store.flush();
        check(store.stats().files == 1, "the shared prompt image reaches disk");
        const auto handle = fixture.hold(prompt);
        for (int slot = 0; slot < 6; ++slot)
            check(fixture.admit(slot, handle, slot < 5) == 8192, "disk-backed receivers all restore the same prompt");
        fixture.finish();
        check(fixture.counts.full_reads == 0 && store.stats().restored == 6,
              "disk restores leave their immutable file available to every receiver");
        check(fixture.runtime->conversations->bytes() == 0, "disk restores add no unbudgeted RAM entry");
        const auto match = store.best(prompt.data(), prompt.size(), {}, 0);
        for (const bool refuse : {true, false}) {
            basalt::core::SavedConversation image;
            std::unique_ptr<basalt::core::ConversationKvRead> reader;
            check(store.load(match, image, fixture.error, &reader) && reader,
                  "the streaming disk image opens with a bounded file reader");
            Session destination(fixture.started.model.get(), fixture.counts, false);
            destination.restore_status = refuse ? Status::Refused : Status::Ok;
            const auto result = destination.restore_cells_read(image.kv, *reader, 8192);
            check(result.ok() != refuse, "streamed restore reports refusal and success accurately");
            if (!refuse) check(destination.running_restored(8192, image.live.state_a.data()).ok(),
                               "streamed cells agree with the saved running state");
            reader.reset();
        }
    }
    {
        // A restore from disk beside a decoding slot: the slot's windows run during the read, before the restore.
        Fixture fixture(false, 0, 2);
        auto& store = fixture.runtime->disk;
        check(store.open(dir + "-beside", 17, 16 << 20, fixture.error), "the beside-read disk tier opens");
        check(store.put(fixture.image(prefix), 16 << 20), "the beside-read image queues to disk");
        store.flush();
        std::vector<int32_t> other(128, 5);
        fixture.admit(0, fixture.hold(other), true, 64);
        const int64_t before = fixture.runtime->bs[0].p;
        int64_t at_restore = -1;
        fixture.sessions[1]->on_restore = [&] { at_restore = fixture.runtime->bs[0].p; };
        check(fixture.admit(1, fixture.hold(prompt), false) == 8192, "the second slot restores from disk");
        check(at_restore > before, "the decoding slot's windows run while the disk tier is read");
        check(fixture.runtime->restore_reserved == 0 && !fixture.runtime->checks_read,
              "the read's holds end with it");
        check(store.landed() > 0, "what the read brought in is counted as it lands");
        const auto keys = fixture.runtime->known_disk_blocks(1, store.identity(), 0, {}, 0, 0, prefix, {}, 8192);
        check(keys.size() == 2, "the concurrent restore retains both complete disk blocks for re-parking");
        fixture.finish();
    }
    {
        std::error_code error;
        std::filesystem::remove_all(std::filesystem::path(reinterpret_cast<const char8_t*>((dir + "-beside").c_str())), error);
        check(!error, "the beside-read directory is removed");
    }
    for (const bool stop : {false, true}) restore_that_hangs(dir + "-hang", stop);
    {
        // Concurrent read_beside pacing: a fresh admission reads chunks beside an active decoding slot,
        // runs decode rounds across both chunks, and leaves shared pacing atomics cleanly reset.
        Fixture fixture(false, 0, 2);
        for (auto* s : fixture.sessions) {
            s->window_rows_ = 2048;
            s->step_tokens_ = 256;
        }
        const std::vector<int32_t> short_prompt(64, 5);
        const std::vector<int32_t> long_prompt(4097, 9);
        check(fixture.admit(0, fixture.hold(short_prompt), false, 32) == 0, "slot 0 starts decoding before slot 1 arrives");
        const int64_t before_produced = fixture.runtime->bs[0].produced;
        check(fixture.admit(1, fixture.hold(long_prompt), false, 4) == 0, "slot 1 reads a multi-chunk prompt beside slot 0");
        check(fixture.sessions[1]->beside_calls.load() == 2, "both 2048-token chunks run through read_beside");
        check(fixture.runtime->bs[0].produced > before_produced, "slot 0 decodes rounds during slot 1's read_beside");
        check(basalt::model::beside_credit().load() == 0 && basalt::model::beside_need().load() == 0 &&
                  !basalt::model::beside_unpaced().load() && !basalt::model::batch_capture_held().load(),
              "read_beside leaves all shared pacing atomics cleanly reset");
        fixture.finish();
    }
    {
        // Unpaced drain when the only decoding slot finishes mid-chunk during read_beside.
        Fixture fixture(false, 0, 2);
        for (auto* s : fixture.sessions) {
            s->window_rows_ = 2048;
            s->step_tokens_ = 256;
        }
        const std::vector<int32_t> short_prompt(64, 6);
        const std::vector<int32_t> long_prompt(4097, 10);
        check(fixture.admit(0, fixture.hold(short_prompt), false, 4) == 0, "short-lived slot 0 starts decoding");
        check(fixture.admit(1, fixture.hold(long_prompt), false, 4) == 0,
              "slot 1 drains unpaced once slot 0 finishes mid-chunk");
        check(fixture.sessions[1]->beside_calls.load() == 1 && !fixture.runtime->bs[0].active,
              "chunk 0 ran beside slot 0 until slot 0 finished and chunk 1 completed unpaced");
        check(basalt::model::beside_credit().load() == 0 && basalt::model::beside_need().load() == 0 &&
                  !basalt::model::beside_unpaced().load() && !basalt::model::batch_capture_held().load(),
              "mid-chunk drain leaves all shared pacing atomics cleanly reset");
        fixture.finish();
    }
    {
        // Resumed turn read beside active decode windows calls beside_begin(pos) on the serving thread before the worker runs.
        Fixture fixture(true, 0, 2);
        for (auto* s : fixture.sessions) {
            s->window_rows_ = 2048;
            s->step_tokens_ = 256;
        }
        const std::vector<int32_t> turn1(64, 11);
        check(fixture.admit(1, fixture.hold(turn1), false, 4) == 0, "slot 1 completes turn 1");
        fixture.finish();
        const std::vector<int32_t> held = fixture.runtime->bs[1].ids;
        check(held.size() > turn1.size(), "slot 1 retains its turn-1 prefix and reply");
        std::vector<int32_t> turn2 = held;
        turn2.insert(turn2.end(), 25, 12);
        const std::vector<int32_t> other(64, 13);
        check(fixture.admit(0, fixture.hold(other), false, 32) == 0, "slot 0 starts decoding before slot 1 resumes");
        const auto serving_tid = std::this_thread::get_id();
        const int64_t reused = fixture.admit(1, fixture.hold(turn2), false, 4);
        check(reused == (int64_t) held.size(), "slot 1 resumes from its held prefix beside slot 0");
        check(fixture.sessions[1]->beside_begin_calls.load() == 1, "beside_begin runs once for the resumed chunk");
        check(fixture.sessions[1]->beside_begin_pos.load() == reused, "beside_begin receives the resumed chunk position");
        check(fixture.sessions[1]->beside_begin_tid == serving_tid, "beside_begin runs on the serving thread");
        check(fixture.sessions[1]->beside_worker_tid != serving_tid, "prefill_chunk runs on the worker thread");
        check(fixture.sessions[1]->beside_settled_before_chunk.load(), "beside_begin completes before the worker reads");
        fixture.finish();
    }
    {
        // A failing beside_begin aborts read_beside before spawning the worker and leaves pacing atomics reset.
        Fixture fixture(false, 0, 2);
        for (auto* s : fixture.sessions) {
            s->window_rows_ = 2048;
            s->step_tokens_ = 256;
        }
        const std::vector<int32_t> short_prompt(64, 14);
        const std::vector<int32_t> long_prompt(4097, 15);
        check(fixture.admit(0, fixture.hold(short_prompt), false, 32) == 0, "slot 0 starts decoding");
        fixture.sessions[1]->on_beside_begin = [](int64_t) { return Result{Status::Error, "beside settle failed"}; };
        const auto h_err = fixture.hold(long_prompt);
        {
            std::lock_guard<std::mutex> lock(fixture.runtime->in_mu);
            fixture.runtime->in_lines.push_back("BGEN 1 4 #" + std::to_string(h_err));
        }
        check(fixture.runtime->dispatch() == Flow::error, "failing beside_begin surfaces Flow::error");
        check(!fixture.runtime->bs[1].active, "slot 1 is not activated when beside_begin fails");
        check(fixture.sessions[1]->beside_begin_calls.load() == 1, "beside_begin was invoked");
        check(fixture.sessions[1]->beside_calls.load() == 0, "worker prefill_chunk did not run after beside_begin failed");
        check(basalt::model::beside_credit().load() == 0 && basalt::model::beside_need().load() == 0 &&
                  !basalt::model::beside_unpaced().load() && !basalt::model::batch_capture_held().load(),
              "failed beside_begin leaves pacing atomics cleanly reset");
        fixture.finish();
    }
    {
        // Short prompts that arrive together are read whole whichever slot the first one takes: slot 0's request draws its
        // first token before it joins the batch, the other slots' first tokens come from their first window.
        const auto beside_reads = [](const std::vector<int>& order, int64_t burst_rows, int windows_after_first) {
            Fixture fixture(false, 0, 6);
            for (auto* s : fixture.sessions) {
                s->window_rows_ = 8192;
                s->between_min_rows_ = 1024;
                s->burst_rows_ = burst_rows;
            }
            for (size_t i = 0; i < order.size(); ++i) {
                const std::vector<int32_t> ids(9110, 20 + (int32_t) i);
                check(fixture.admit(order[i], fixture.hold(ids), false, 64) == 0, "each prompt of the burst is read from its start");
                for (int w = 0; i == 0 && w < windows_after_first; ++w)
                    check(fixture.runtime->next_batch_window(), "the first reply goes on before the others arrive");
            }
            int calls = 0;
            for (auto* s : fixture.sessions) calls += s->beside_calls.load();
            for (int round = 0; fixture.runtime->batch_running() && round < 100; ++round)
                check(fixture.runtime->next_batch_window(), "the replies of the burst go on");
            check(!fixture.runtime->batch_running(), "every reply of the burst ends");
            return calls;
        };
        for (const std::vector<int>& order : {std::vector<int>{0, 1, 2, 3, 4, 5}, {1, 2, 0, 3, 4, 5}, {1, 2, 3, 4, 5, 0}}) {
            check(beside_reads(order, 16384, 0) == 0, "a burst is read whole whichever slot comes first");
            check(beside_reads(order, 0, 0) > 0, "without burst rows the later prompts are read beside the first replies");
            check(beside_reads(order, 16384, 1) > 0, "a reply past its first window is not held for later prompts");
        }
    }
    for (const int slot : {0, 1}) {
        // A read that gave way with rows left short of its stop: its own request goes on from it, also past a cut another
        // held prompt adds before that stop; once that request has gone, a prompt that ends sooner is read from the start.
        for (const bool gone : {false, true}) {
            Fixture fixture(true, 0, 2);
            auto& rt = *fixture.runtime;
            auto* session = fixture.sessions[(size_t) slot];
            session->window_rows_ = 2048;
            session->leaves_rows = true;
            const std::vector<int32_t> long_prompt(20001, 9);
            const auto owner = fixture.hold(long_prompt);
            session->on_read = [&] { rt.in_lines.push_back("BYIELD " + std::to_string(slot)); };
            fixture.admit(slot, owner);
            session->on_read = {};
            check(rt.bs[(size_t) slot].partial && rt.bs[(size_t) slot].ids.size() == 2048, "the read gives way after a chunk");
            std::vector<int32_t> other(long_prompt.begin(), long_prompt.begin() + 6000);
            other.insert(other.end(), 100, 8);
            const auto handle = fixture.hold(other);
            if (gone) {
                rt.prompt_command("PFREE " + std::to_string(owner));
                check(fixture.admit(slot, handle) == 0, "a sooner stop does not go on from the part read");
            } else {
                check(fixture.admit(slot, owner) == 2048, "the request goes on from its part");
            }
            check(rt.bs[(size_t) slot].active, "the prompt is read and decodes");
            fixture.finish();
        }
        // What may go on from the part once its request has gone, by the tokens after it: a stop as far as the read's own, or
        // past it. One token more is decoded with no read before it. An earlier checkpoint stays usable.
        struct Case { int64_t more; bool checkpoint, goes_on; };
        for (const Case c : {Case{1, false, false}, Case{2, false, false}, Case{17953, false, true}, Case{18053, false, true},
                             Case{1, true, false}, Case{500, true, false}}) {
            Fixture fixture(true, 0, 2);
            auto& rt = *fixture.runtime;
            auto* session = fixture.sessions[(size_t) slot];
            session->window_rows_ = 2048;
            session->leaves_rows = true;
            if (c.checkpoint) {
                fixture.admit(slot, fixture.hold(std::vector<int32_t>(1000, 9)));
                fixture.finish();
            }
            const auto owner = fixture.hold(std::vector<int32_t>(20001, 9));
            session->on_read = [&] { rt.in_lines.push_back("BYIELD " + std::to_string(slot)); };
            const int64_t kept = fixture.admit(slot, owner);
            session->on_read = {};
            check((kept > 0) == c.checkpoint, "the long read starts at the checkpoint, when there is one");
            const auto held = rt.bs[(size_t) slot].ids;
            check(rt.bs[(size_t) slot].partial && held.size() == 2048, "the read gives way after a chunk");
            rt.prompt_command("PFREE " + std::to_string(owner));
            std::vector<int32_t> next(held);
            next.insert(next.end(), (size_t) c.more, 100);
            check(fixture.admit(slot, fixture.hold(next)) == (c.goes_on ? (int64_t) held.size() : kept),
                  "only a stop as far as the read's own goes on from the part");
            check(rt.bs[(size_t) slot].active, "the prompt after a part is read and decodes");
            fixture.finish();
        }
    }
    for (const int slot : {0, 1})
        for (const int tokens : {15434, 16383, 16384, 30844}) wide_chunk_gives_way(slot, tokens);
    std::error_code error;
    check(std::filesystem::remove_all(std::filesystem::path(reinterpret_cast<const char8_t*>(dir.c_str())), error) > 0 && !error,
          "all streaming file readers close before the store directory is removed");
}
