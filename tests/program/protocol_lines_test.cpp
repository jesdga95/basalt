// tests/program/protocol_lines_test.cpp - the protocol lines the server reads for the conversation cache and for a
// prompt that does not fit the context or the KV pool (include/basalt/protocol.hpp): their exact form, one line each.
#include "basalt/protocol.hpp"

#include <cstdio>
#include <string>

static int g_fail = 0;
static void expect(const std::string& got, const std::string& want, int line) {
    if (got != want) {
        std::printf("FAIL line %d:\n  got  %s  want %s", line, got.c_str(), want.c_str());
        ++g_fail;
    }
}
#define EXPECT(got, want) expect((got), (want), __LINE__)

int main() {
    using namespace basalt::protocol;

    // a park reports the RAM tier's figures
    EXPECT(conversation_line(6, 13314398618ull, 0, 3, 0, 0),
           "CONV parked=6 bytes=13314398618 retained=0 evictions=3 dropped=0 refused=0\n");
    EXPECT(conversation_line(0, 0, 0, 0, 0, 942), "CONV parked=0 bytes=0 retained=0 evictions=0 dropped=0 refused=942\n");
    // a tier emptied to the one below still pays for the K/V it retains, and says so beside its evictions' losses
    EXPECT(conversation_line(0, 322122547ull, 322122547ull, 8, 3, 0),
           "CONV parked=0 bytes=322122547 retained=322122547 evictions=8 dropped=3 refused=0\n");
    // the tier's page-locked total rides along once the caller asks for it
    EXPECT(conversation_line(6, 13314398618ull, 0, 3, 0, 0, -1, 0.0, nullptr, 1178),
           "CONV parked=6 bytes=13314398618 retained=0 evictions=3 dropped=0 refused=0 locked_mib=1178\n");
    // the lock's refusals ride along too: asked minus locked, in the same report
    EXPECT(conversation_line(6, 13314398618ull, 0, 3, 0, 0, -1, 0.0, nullptr, 1178, 78),
           "CONV parked=6 bytes=13314398618 retained=0 evictions=3 dropped=0 refused=0 locked_mib=1178 lock_skipped_mib=78\n");
    // the park path's decisions under their own names, refused= staying the total
    basalt::core::ParkFigures park;
    park.refused_short = 2;
    park.not_stored = 1;
    EXPECT(conversation_line(1, 2, 0, 3, 0, 3, -1, 0.0, nullptr, 10, 3, &park),
           "CONV parked=1 bytes=2 retained=0 evictions=3 dropped=0 refused=3 locked_mib=10 lock_skipped_mib=3"
           " refused_no_telemetry=0 refused_guard=0 refused_short=2 not_stored=1 yield_short=0\n");
    // a restore adds the tokens it returned and its ms
    EXPECT(conversation_line(5, 12000000000ull, 0, 1, 0, 2, 187342, 912.34), "CONV parked=5 bytes=12000000000 retained=0 evictions=1 dropped=0 refused=2 restored=187342 restored_ms=912.3\n");
    EXPECT(conversation_line(1, 2, 0, 3, 0, 4, 0, 0.0), "CONV parked=1 bytes=2 retained=0 evictions=3 dropped=0 refused=4 restored=0 restored_ms=0.0\n");

    // a disk tier adds its own figures, under their own names: a disk write or read is not the RAM tier's
    DiskFigures disk;
    disk.files = 7;
    disk.bytes = 3082856832ull;
    disk.counted = 16647847936ull;
    disk.budget = 68719476736ull;
    disk.written = 11;
    disk.written_bytes = 24117248000ull;
    disk.whole_bytes = 26018865152ull;
    disk.read_bytes = 4692988416ull;
    disk.restored = 9;
    disk.evicted = 2;
    disk.dropped = 1;
    disk.streamed = 6;
    disk.streamed_bytes = 17179869184ull;
    disk.kv_in_files = 5;
    disk.refused_volume = 3;
    EXPECT(conversation_line(1, 2, 0, 3, 0, 4, -1, 0.0, &disk),
           "CONV parked=1 bytes=2 retained=0 evictions=3 dropped=0 refused=4"
           " disk_files=7 disk_bytes=3082856832 disk_counted=16647847936 disk_budget=68719476736"
           " disk_written=11 disk_written_bytes=24117248000 disk_whole_bytes=26018865152 disk_read_bytes=4692988416"
           " disk_restored=9 disk_evicted=2 disk_dropped=1 disk_streamed=6 disk_streamed_bytes=17179869184"
           " disk_kv_in_files=5 disk_refused_budget=0 disk_refused_volume=3 disk_refused_queue=0\n");
    // ... and the restore's pair still comes after them
    EXPECT(conversation_line(1, 2, 0, 3, 0, 4, 173984, 99.75, &disk),
           "CONV parked=1 bytes=2 retained=0 evictions=3 dropped=0 refused=4"
           " disk_files=7 disk_bytes=3082856832 disk_counted=16647847936 disk_budget=68719476736"
           " disk_written=11 disk_written_bytes=24117248000 disk_whole_bytes=26018865152 disk_read_bytes=4692988416"
           " disk_restored=9 disk_evicted=2 disk_dropped=1 disk_streamed=6 disk_streamed_bytes=17179869184"
           " disk_kv_in_files=5 disk_refused_budget=0 disk_refused_volume=3 disk_refused_queue=0"
           " restored=173984 restored_ms=99.8\n");

    // the context-overflow ERR: fields for the server, the sentence for people
    EXPECT(context_overflow_line(3000, 500, 3200),
           "ERR context_overflow prompt=3000 max_new=500 context=3200: prompt (3000 tokens) + max_new (500) exceeds the context (3200)\n");
    EXPECT(context_overflow_line(3000, 500, 3200, 2),
           "ERR context_overflow prompt=3000 max_new=500 context=3200 slot=2: prompt (3000 tokens) + max_new (500) exceeds slot 2's context (3200)\n");
    EXPECT(context_no_room_line(4000, 4000),
           "ERR context_no_room prompt=4000 context=4000: prompt (4000 tokens) leaves no room to answer in the context (4000)\n");

    // a prompt the KV pool cannot back: the pool's reason whole, after the sentence the server classifies
    EXPECT(context_kv_room_line(700000, "elastic KV: 700416 cells of KV (+8017 MiB) would take the expert cache below the 452 "
                                        "slots the next prompt chunk needs (9734 now, 112 MiB free above the reserve)"),
           "ERR context_kv_room prompt=700000: prompt (700000 tokens) exceeds the context the KV pool has room for (elastic KV: "
           "700416 cells of KV (+8017 MiB) would take the expert cache below the 452 slots the next prompt chunk needs (9734 "
           "now, 112 MiB free above the reserve))\n");

    if (g_fail == 0) std::printf("protocol lines OK\n");
    return g_fail == 0 ? 0 : 1;
}
