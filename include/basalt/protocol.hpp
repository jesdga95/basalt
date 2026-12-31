// include/basalt/protocol.hpp - the engine's one way to write a protocol line to stdout.
//
// The server reads stdout line by line. A line is built whole and written with one call, so lines from different
// threads never interleave and a line is never split by another. A line made of several pieces (a token list) is
// built into a string first and passed to `emit_text`.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "basalt/core/conversation_memory.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/format_check.hpp"

namespace basalt::protocol {

/// Writes `line` (its newline included) to stdout in one call and flushes.
void emit_text(const std::string& line);

void emit(const char* fmt, ...) BASALT_PRINTF_FORMAT(1, 2);

/// `ERR context_overflow prompt=N max_new=M context=C[ slot=S]: <message>`: the prompt and its answer do not fit the
/// context (a slot's own, when `slot` >= 0). The fields are the facts the server reads; the message is for people.
std::string context_overflow_line(long long prompt, long long max_new, long long context, int slot = -1);

/// `ERR context_no_room prompt=N context=C: <message>`: the prompt leaves no room to answer.
std::string context_no_room_line(long long prompt, long long context);

/// `ERR context_kv_room prompt=N: <message>`: the KV pool cannot back the prompt's cells and nothing runs that could
/// give room back. `why` is the pool's own reason (the model's, e.g. its elastic KV's figures).
std::string context_kv_room_line(long long prompt, const std::string& why);

/// `ERR commit_reserve free_mib=N reserve_mib=M: <message>`: the admission-time system commit headroom is below
/// --commit-reserve-mib.  The line ends with its newline like every other protocol line: the server reads stdout by
/// lines.
inline std::string commit_reserve_line(uint64_t free_bytes, uint64_t reserve_bytes) {
    const std::string free_mib = std::to_string((unsigned long long) (free_bytes >> 20));
    const std::string reserve_mib = std::to_string((unsigned long long) (reserve_bytes >> 20));
    return "ERR commit_reserve free_mib=" + free_mib + " reserve_mib=" + reserve_mib +
           ": the system commit headroom is below the --commit-reserve-mib admission reserve (" + free_mib +
           " MiB free, " + reserve_mib + " MiB reserved); close applications or lower the reserve\n";
}

/// The disk tier's figures for the `CONV` line's `disk_*` tail.  `bytes` is this model's files, `counted` every file the
/// budget holds; `streamed` and `kv_in_files` are the writes and reads that took the streamed path, the only way to tell
/// them from the whole-image ones after the fact; the `refused_*` are the writes the store would not take, by gate.
struct DiskFigures {
    uint64_t files = 0, bytes = 0, counted = 0, budget = 0;
    uint64_t written = 0, written_bytes = 0, whole_bytes = 0, read_bytes = 0, restored = 0;
    uint64_t evicted = 0, dropped = 0;
    uint64_t streamed = 0, streamed_bytes = 0, kv_in_files = 0;
    uint64_t refused_budget = 0, refused_volume = 0, refused_queue = 0;
};

/// `CONV parked=N bytes=N retained=N evictions=N dropped=N refused=N[ locked_mib=N lock_skipped_mib=N][ restored=N
/// restored_ms=X][ disk_*]`:
/// the conversation cache's RAM tier and the parkings RAM admission refused since startup, after a park, a refusal or
/// (with `restored` >= 0, the tokens a request got back and the ms it took) a restore; `bytes` is what the tier's
/// budget is charged, so the `retained` K/V counted in it rides along to say how much of it is not a parked
/// conversation, and `dropped` is the `evictions` destroyed rather than handed to the tier below.  With `disk`, the
/// disk tier's own figures since the start, kept apart from the RAM tier's because a write or a restore that went to
/// disk is not the RAM tier's business.  The lock and the park path add their own when asked for: `locked_mib=`,
/// `lock_skipped_mib=` and `refused_no_telemetry=`, `refused_guard=`, `refused_short=`, `not_stored=`, `yield_short=`.
std::string conversation_line(size_t parked, size_t bytes, size_t retained, size_t evictions, size_t dropped,
                              uint64_t refused, long long restored = -1, double restored_ms = 0,
                              const DiskFigures* disk = nullptr, long long locked_mib = -1,
                              long long lock_skipped_mib = -1, const core::ParkFigures* park = nullptr);

}  // namespace basalt::protocol
