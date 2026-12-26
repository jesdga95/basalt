#include "serving_session_fixture.hpp"
#include "program/serve/slot_window.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"

#include <filesystem>

using namespace serving_session_test;

static void shared_launch_skip() {
    Fixture fixture(false, 0, 2);
    auto& rt = *fixture.runtime;
    rt.bpolicy.emplace(8);
    const auto quote = [&](int b) {
        auto& sl = rt.bs[(size_t) b];
        fixture.sessions[(size_t) b]->neural_rows = 4;
        fixture.sessions[(size_t) b]->lookup_rows = 8;
        rt.slot_sampling[(size_t) b].greedy = true;
        sl.active = true;
        sl.produced = 0;
        sl.max_new = 32;
        sl.ids.clear();
        for (int j = 1; j <= 48; ++j) sl.ids.push_back(j);
        for (int j = 1; j < 24; ++j) sl.ids.push_back(j);
        sl.p = (int64_t) sl.ids.size();
        sl.x = 24;
        sl.sfx = std::make_unique<basalt::spec::SuffixDrafter>();
        sl.sfx->append(sl.ids.data(), sl.ids.size());
        sl.sfx->append(sl.x);
        sl.n_dr = sl.n_dr_neural = 1;
        sl.dr[0] = 99;
        SlotWin w;
        w.solo = false;
        w.cost_planned = w.confident = w.from_sfx = true;
        w.T = 4;
        w.win.resize(4);
        w.win[0] = sl.x;
        check(sl.sfx->propose(3, w.win.data() + 1) == 3, "the quoted window has three exact drafts");
        w.match = sl.sfx->last_match();
        w.out = {25, 26, 27, 28};
        w.round0 = Clock::now() - std::chrono::seconds(1);
        return w;
    };
    const auto launches = [&](int b, SlotWin& w) {
        return rt.slot_window_accept(b, w) && w.want > 0 && !w.sfx_skip;
    };
    auto warm = quote(0);
    check(launches(0, warm), "a shared copy does not skip while draft cost is warming up");
    for (int i = 0; i < 32; ++i) rt.dcost.observe(1 + i % 16, 1.0);
    auto copy = quote(0);
    auto sibling = quote(1);
    sibling.out[1] = 90;
    const double cost = rt.bpolicy->cost_ms(4), trust = rt.bpolicy->lookup_rate(copy.match);
    check(rt.slot_window_accept(0, copy) && copy.kept == 4 && !copy.want && copy.sfx_skip == 28 &&
          copy.sfx_skip_k == 3 && rt.bs[0].sbuf[0] == 29 && rt.bs[0].n_dr == 0 && rt.bs[0].n_dr_neural == 0,
          "a verified ordinary-width copy replaces only its own neural launch at the new tail");
    check(launches(1, sibling) && sibling.kept == 2 && rt.bs[1].x == 90,
          "a sibling keeps its own correction and still requests neural drafts");
    check(rt.slot_window_end(0, copy) && !rt.bs[0].n_dr && rt.bpolicy->cost_ms(4) == cost &&
          rt.bpolicy->lookup_rate(copy.match) > trust, "an omitted pass teaches copy acceptance but not solo time");

    auto w = quote(0);
    w.cost_planned = false;
    check(launches(0, w), "fallback rounds keep the neural launch");
    w = quote(0);
    w.from_grammar = true;
    check(launches(0, w), "grammar-modified copies cannot replace a launch");
    w = quote(0);
    w.match = 0;
    check(launches(0, w), "a series is not evidence for a shared launch skip");
    w = quote(0);
    w.from_sfx = false;
    w.T = 1;
    const double plain_cost = rt.bpolicy->cost_ms(1);
    check(launches(0, w), "an anchor alone cannot authorize a skip");
    w.want = 0;   // no draft row survived the shared round cap
    check(rt.slot_window_end(0, w) && rt.bpolicy->cost_ms(1) == plain_cost,
          "a shared anchor with no drafter pass does not teach solo latency");
    w = quote(0);
    w.out.back() = 90;
    check(launches(0, w), "a divergent bonus pick ends the reliable continuation");
    w = quote(0);
    rt.bs[0].max_new = 7;
    check(launches(0, w), "a short output tail cannot cover the next neural window");
    w = quote(0);
    fixture.sessions[0]->lookup_rows = 4;
    check(launches(0, w), "a slot without mapped lookup headroom keeps its neural launch");
    w = quote(0);
    rt.slot_sampling[0].greedy = false;
    rt.slot_sampling[0].temperature = 1.f;
    rt.bpolicy->observe_lookup(4, 0, w.match, true);
    check(launches(0, w), "sampled copies respect their own learned misses");
    w = quote(0);
    rt.lone_round = w.solo = true;
    w.from_sfx = w.cost_planned = false;
    check(rt.slot_window_accept(0, w) && !w.want && w.sfx_skip == 28,
          "lone lookup still replaces a launch without a previous copied window");
}

void serving_session_edges() {
    shared_launch_skip();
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
        invalid.live.state_a.pop_back();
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
    const std::string dir = basalt::platform::temp_dir() + "/basalt-serving-state-" +
                            std::to_string(basalt::platform::process_id());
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
    std::error_code error;
    check(std::filesystem::remove_all(std::filesystem::path(reinterpret_cast<const char8_t*>(dir.c_str())), error) > 0 && !error,
          "all streaming file readers close before the store directory is removed");
}
