#include "serving_session_fixture.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"

#include <filesystem>

using namespace serving_session_test;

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
    std::error_code error;
    check(std::filesystem::remove_all(std::filesystem::path(reinterpret_cast<const char8_t*>(dir.c_str())), error) > 0 && !error,
          "all streaming file readers close before the store directory is removed");
}
