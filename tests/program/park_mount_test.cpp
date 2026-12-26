// tests/program/park_mount_test.cpp - a parked image's mount decision (header-only, CPU).
#include "program/serve/park_mount.hpp"

#include <cstdio>

using basalt::program::serve::parked_state_sized;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}
}  // namespace

int run_park_mount_test() {
    using basalt::model::Status;
    check(parked_state_sized(100, Status::Ok, 100), "a matching state size mounts");
    check(parked_state_sized(100, Status::Refused, 0), "an unmeasurable size (the pool refused the probe) is not a mismatch");
    check(!parked_state_sized(100, Status::Ok, 50), "a smaller runtime state is a mismatch");
    check(!parked_state_sized(50, Status::Ok, 100), "a larger runtime state is a mismatch");
    check(!parked_state_sized(100, Status::Ok, 0), "zero bytes measured is a different layout");
    check(parked_state_sized(0, Status::Ok, 0), "two empty states match");
    check(!parked_state_sized(0, Status::Error, 0), "a failed probe is not a refusal");
    for (bool slot : {false, true}) {
        basalt::core::ConversationCache cache(1 << 20, 4);
        std::optional<basalt::core::SavedConversation> incoming(std::in_place);
        incoming->live.ids = {1, 2};
        incoming->from_slot = slot;
        basalt::program::serve::repark_refused(cache, incoming, 4);
        check(!incoming, "a refused image cannot be adopted as a successful restore");
        check((slot ? cache.slot_size() : cache.size()) == 1, "the image returned to its tier");
    }
    basalt::core::ConversationCache disabled(0, 0);
    std::optional<basalt::core::SavedConversation> rejected(std::in_place);
    basalt::program::serve::repark_refused(disabled, rejected, 0);
    check(!rejected && disabled.size() == 0, "a failed re-park also leaves no incoming image");
    return failures ? 1 : 0;
}
