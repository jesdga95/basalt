// nodisk=1 stays with a conversation wherever it moves between slots and the RAM tier, and with no other one: a request
// that only shares its start with it is written to disk as usual.
#include "serving_session_fixture.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"

#include <filesystem>
#include <utility>

using namespace serving_session_test;

namespace {

/// A request in a slot, as Fixture::admit, with `nodisk=1` when asked. SGEN runs it solo in its slot.
int64_t request(Fixture& fixture, const char* verb, int slot, int outputs, bool no_disk, uint64_t handle) {
    {
        std::lock_guard<std::mutex> lock(fixture.runtime->in_mu);
        fixture.runtime->in_lines.push_back(std::string(verb) + " " + std::to_string(slot) + " " + std::to_string(outputs) +
                                            (no_disk ? " nodisk=1" : "") + " #" + std::to_string(handle));
    }
    check(fixture.runtime->dispatch() == Flow::next, "the request returns to dispatch");
    return fixture.runtime->pp_from;
}

/// Asks the read in `slot` to give way, once, after its first chunk.
void yield_once(Fixture& fixture, int slot) {
    fixture.sessions[(size_t) slot]->on_read = [&fixture, slot, asked = false]() mutable {
        if (std::exchange(asked, true)) return;
        std::lock_guard<std::mutex> lock(fixture.runtime->in_mu);
        fixture.runtime->in_lines.push_back("BYIELD " + std::to_string(slot));
    };
}

}  // namespace

void serving_session_nodisk() {
    const std::vector<int32_t> prompt(8193, 17), other(8193, 23);
    const std::string dir = basalt::platform::temp_dir() + "/basalt-serving-nodisk-" +
                            std::to_string(basalt::platform::process_id());
    for (const bool no_disk : {true, false}) {
        Fixture fixture(false, 16 << 20, 2);
        auto& rt = *fixture.runtime;
        check(rt.disk.open(dir, 17, 16 << 20, fixture.error), "the disk tier opens");
        request(fixture, "BGEN", 0, 32, no_disk, fixture.hold(prompt));
        check(rt.bs[0].active && rt.swap_out(0), "the running slot is preempted");
        rt.end_slot(0, "cancel");
        check(rt.conversations->size() == 1, "a cancelled preempted slot leaves its conversation in RAM");
        rt.spill_to_disk(/*at_exit=*/true, SIZE_MAX);
        rt.disk.flush();
        check(rt.disk.stats().written == (no_disk ? 0u : 1u), "a preempted slot's conversation keeps its nodisk flag in RAM");
    }
    for (const int from : {0, 1})
        for (const bool no_disk : {true, false}) {
            Fixture fixture(false, 16 << 20, 2);   // no direct cell copy: a slot's checkpoint goes through the RAM tier
            auto& rt = *fixture.runtime;
            const auto handle = fixture.hold(prompt);
            const size_t to = (size_t) (1 - from);
            request(fixture, "BGEN", from, 4, no_disk, handle);
            check(request(fixture, "BGEN", (int) to, 4, false, handle) == 8192, "a second slot starts at the first one's checkpoint");
            check(rt.conversations->size() == 1, "the shared checkpoint's image stays in RAM");
            check(rt.conversations->take(0).no_disk == no_disk, "a checkpoint's image keeps its slot's nodisk flag");
            check(!rt.bs[to].no_disk, "a request that starts at another conversation's checkpoint does not take its flag");
            fixture.finish();
        }
    // A read that gives way, in a slot whose last conversation had the opposite flag: a batch admission, then a solo request.
    for (const bool solo : {false, true})
        for (const bool no_disk : {true, false}) {
            Fixture fixture(true, 0, 2);
            auto& rt = *fixture.runtime;
            for (auto* session : fixture.sessions) session->window_rows_ = 2048;
            request(fixture, "BGEN", 1, 4, !no_disk, fixture.hold(other));
            fixture.finish();
            check(rt.bs[1].cached && rt.bs[1].no_disk == !no_disk, "the slot's last conversation has the opposite flag");
            fixture.sessions[1]->yieldable = solo;
            if (!solo) yield_once(fixture, 1);
            else {
                std::lock_guard<std::mutex> lock(rt.in_mu);
                rt.in_lines.push_back("SGEN 1 4" + std::string(no_disk ? " nodisk=1" : "") + " #" +
                                      std::to_string(fixture.hold(prompt)));
                rt.in_lines.push_back("BYIELD 1");
            }
            if (solo) check(rt.dispatch() == Flow::next, "the yielded solo request returns to dispatch");
            else request(fixture, "BGEN", 1, 4, no_disk, fixture.hold(prompt));
            check(rt.bs[1].partial && !rt.bs[1].active, "the read gave way and its slot holds the part");
            check(rt.bs[1].no_disk == no_disk, solo ? "a yielded solo read has its own nodisk flag"
                                                    : "a yielded admission has its own nodisk flag");
        }
    // The solo session's chain is lent under slot 0, whose own flag may be an older conversation's.
    for (const bool no_disk : {true, false}) {
        Fixture fixture(true, 0, 2);
        auto& rt = *fixture.runtime;
        request(fixture, "BGEN", 0, 4, !no_disk, fixture.hold(other));
        fixture.finish();
        const auto handle = fixture.hold(prompt);
        request(fixture, "SGEN", 0, 4, no_disk, handle);
        check(rt.live_no_disk == no_disk && !rt.bs[0].cached, "the solo session holds the conversation itself");
        check(request(fixture, "BGEN", 1, 4, false, handle) == 8192, "the slot starts at the solo session's checkpoint");
        check(!rt.bs[1].no_disk, "a branch of the solo session does not take that conversation's flag");
        fixture.finish();
    }
    // A guest's nodisk conversation and one without it that share a long start: the second one reads only its own part, in
    // another slot (copied cells or a RAM image) or from the parked guest, and reaches the disk without a token of the guest.
    for (const int way : {0, 1, 2}) {
        constexpr int64_t kShared = 8192;
        Fixture fixture(way == 0, 16 << 20, 2);
        auto& rt = *fixture.runtime;
        const std::string shared = dir + "-shared-" + std::to_string(way);
        check(rt.disk.open(shared, 17, 16 << 20, fixture.error), "the shared start's disk tier opens");
        std::vector<int32_t> guest(kShared, 37), local(kShared, 37);
        guest.insert(guest.end(), 2049, 41);
        local.insert(local.end(), 2049, 43);
        if (way == 2) {   // the guest is parked in RAM, with the checkpoint at the end of the shared start
            auto parked = fixture.image({guest.begin(), guest.end() - 1});
            parked.checkpoints.insert(parked.checkpoints.begin(), fixture.image({guest.begin(), guest.begin() + kShared}).live);
            parked.no_disk = true;
            check(rt.conversations->put(std::move(parked)), "the guest's conversation parks");
        } else {
            fixture.hold(local);   // a prompt that waits: the guest's read saves the start they share
            request(fixture, "BGEN", 0, 4, true, fixture.hold(guest));
            fixture.finish();
            check(rt.bs[0].no_disk, "the guest's slot has the flag");
        }
        check(request(fixture, "BGEN", 1, 4, false, fixture.hold(local)) == kShared, "the local request starts at the shared checkpoint");
        check(!rt.bs[1].no_disk, "it does not take the guest's flag");
        fixture.finish();
        rt.spill_to_disk(/*at_exit=*/true, SIZE_MAX);
        rt.disk.flush();
        check(rt.disk.stats().written == 1, "the local conversation reaches the disk and the guest's does not");
        check(rt.disk.best(local.data(), local.size(), {}, 0).tokens > kShared, "the file holds the local conversation");
        check(rt.disk.best(guest.data(), guest.size(), {}, 0).tokens <= kShared, "the file holds none of the guest's own tokens");
        std::error_code gone;
        std::filesystem::remove_all(std::filesystem::path(reinterpret_cast<const char8_t*>(shared.c_str())), gone);
    }
    // A nodisk conversation in RAM that a returning image pushes out leaves without a copy on disk.
    for (const bool no_disk : {true, false}) {
        const std::vector<int32_t> prefix(prompt.begin(), prompt.end() - 1);
        size_t bytes = 0;
        { Fixture sized(false); bytes = sized.image(prefix).bytes(); }
        Fixture fixture(false, bytes * 3 / 2, 2);   // room for one image
        auto& rt = *fixture.runtime;
        const std::string spill = dir + (no_disk ? "-spill-nodisk" : "-spill");
        check(rt.disk.open(spill, 17, 16 << 20, fixture.error), "the returning image's disk tier opens");
        rt.conversations->set_spill(true);
        check(rt.conversations->put(fixture.image(prefix)), "the borrowed image parks");
        fixture.sessions[0]->on_restore = [&] {
            auto meanwhile = fixture.image(std::vector<int32_t>(8192, 23));
            meanwhile.no_disk = no_disk;
            check(rt.conversations->put(std::move(meanwhile)), "a second image parks while the first one is out");
        };
        check(fixture.admit(0, fixture.hold(prompt)) == 8192, "the receiver restores the borrowed image");
        fixture.sessions[0]->on_restore = {};
        rt.disk.flush();
        check(rt.disk.stats().written == (no_disk ? 0u : 1u), "a returning image pushes a nodisk conversation out without writing it");
        fixture.finish();
        std::error_code gone;
        std::filesystem::remove_all(std::filesystem::path(reinterpret_cast<const char8_t*>(spill.c_str())), gone);
    }
    // A stored conversation whose earlier checkpoint starts the prompt: a nodisk request neither reads it nor counts on it at
    // admission, where it sets the room the read gets.
    for (const bool no_disk : {true, false}) {
        constexpr int64_t kShared = 4096;
        Fixture fixture(false, 0, 2);   // no direct cell copy: the room is backed before the restore looks for a source
        auto& rt = *fixture.runtime;
        const std::string stored = dir + (no_disk ? "-stored-nodisk" : "-stored");
        check(rt.disk.open(stored, 17, 16 << 20, fixture.error), "the stored conversation's disk tier opens");
        std::vector<int32_t> ids(8192, 29);
        auto saved = fixture.image(ids);
        // an earlier turn's, before the one at the end: the end is offered as the stored conversation itself
        saved.checkpoints.insert(saved.checkpoints.begin(), fixture.image({ids.begin(), ids.begin() + kShared}).live);
        check(rt.disk.put(std::move(saved), 16 << 20), "the stored conversation queues for the disk");
        rt.disk.flush();
        check(rt.disk.stats().written == 1, "the conversation and its checkpoints are on disk");
        request(fixture, "BGEN", 0, 4, true, fixture.hold(other));
        fixture.finish();
        std::vector<int32_t> fork(ids.begin(), ids.begin() + kShared);
        fork.insert(fork.end(), 4097, 31);
        const int64_t from = request(fixture, "BGEN", 1, 4, no_disk, fixture.hold(fork));
        check(from == (no_disk ? 0 : kShared), "only a request without nodisk starts at the stored checkpoint");
        check(fixture.sessions[1]->admitted_read == (int64_t) fork.size() - from,
              "the admission expects to read what the request really reads");
        fixture.finish();
        rt.disk.flush();
        std::error_code gone;
        std::filesystem::remove_all(std::filesystem::path(reinterpret_cast<const char8_t*>(stored.c_str())), gone);
    }
    std::error_code error;
    std::filesystem::remove_all(std::filesystem::path(reinterpret_cast<const char8_t*>(dir.c_str())), error);
    check(!error, "the disk tier's directory is removed");
}
