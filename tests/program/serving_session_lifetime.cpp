#include "serving_session_fixture.hpp"

using namespace serving_session_test;

void serving_session_lifetime() {
    const std::vector<int32_t> prompt(8193, 17);
    for (const bool evicted : {false, true}) {
        Fixture fixture(true);
        const auto handle = fixture.hold(prompt);
        fixture.admit(0, handle);
        fixture.admit(1, fixture.hold(std::vector<int32_t>(8193, 23)));
        fixture.finish();
        auto& source = fixture.runtime->bs[0].checks;
        check(!source.empty(), "a source checkpoint survives the first turn");
        source.reserve(source.size() + 1);
        bool changed = false;
        fixture.sessions[1]->on_save = [&] {
            changed = true;
            if (evicted) source.clear();
            else {
                auto unrelated = source.front();
                unrelated.ids[0] = 31;
                source.insert(source.begin(), std::move(unrelated));
            }
        };
        const int reads = fixture.counts.full_reads;
        const int64_t reused = fixture.admit(1, handle);
        fixture.sessions[1]->on_save = {};
        check(changed, "parking the displaced conversation changes the selected source chain");
        check(reused == (evicted ? 0 : 8192), "a moved checkpoint is re-found and an evicted checkpoint safely misses");
        check(fixture.counts.full_reads == reads + (evicted ? 1 : 0),
              "source-chain changes never mount another checkpoint at the stale extent");
        fixture.finish();
    }
    {
        Fixture fixture(false);
        const auto handle = fixture.hold(prompt);
        fixture.admit(0, handle);
        std::vector<int32_t> longer(prompt.begin(), prompt.end() - 1);
        longer.insert(longer.end(), 8192, 29);
        auto saved = fixture.image(longer);
        const auto& chain = fixture.runtime->bs[0].checks;
        const auto at = std::find_if(chain.begin(), chain.end(), [](const ConvCheckpoint& c) { return c.ids.size() == 8192; });
        check(at != chain.end(), "the live source exposes the shared checkpoint");
        saved.checkpoints.push_back(*at);
        const size_t budget = saved.bytes();
        fixture.runtime->conversations.emplace(budget, 8);
        check(fixture.runtime->conversations->put(std::move(saved)), "a longer host image fits the RAM tier");
        const int captured = fixture.counts.captured;
        for (int slot = 1; slot < 6; ++slot) {
            fixture.sessions[(size_t) slot]->max_restore_positions = 8192;
            check(fixture.admit(slot, handle, slot < 5) == 8192,
                  "a shorter receiver restores only its admitted checkpoint extent");
            check(fixture.counts.captured == captured + 1, "one exact prefix image serves every shorter receiver");
            check(fixture.runtime->conversations->bytes() <= budget, "canonical prefix captures stay within the original budget");
        }
        fixture.finish();
        check(fixture.counts.full_reads == 1, "a longer parked tail cannot force a redundant full read");
    }
}
