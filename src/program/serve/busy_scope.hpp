// src/program/serve/busy_scope.hpp - arms the serve stall watchdog over a request or heavy idle command.
#pragma once

#include "basalt/core/progress.hpp"

#include <cstring>

namespace basalt::program::serve {

struct BusyScope {
    bool prev;
    explicit BusyScope(const char* where = "request") : prev(basalt::core::progress().busy.load()) {
        basalt::core::progress_beat();
        basalt::core::progress_at(where);
        basalt::core::progress().busy.store(true);
    }
    ~BusyScope() {
        basalt::core::progress().busy.store(prev);
        if (!prev) basalt::core::progress_at("idle");
    }
    BusyScope(const BusyScope&) = delete;
    BusyScope& operator=(const BusyScope&) = delete;
};

/// Puts the watchdog's stage back on the way out: a step that marks its own parts (a batch window between two prompt
/// chunks) leaves the caller's stage as it found it.  Only over a mark of the step's own (`prefix`): a worker that
/// set a newer stage meanwhile keeps it, unless its mark lands between the check and the restore (the stage is one
/// record for all threads and has no lock: the worker's next mark puts that right).  `mine` = the stage at entry is
/// the calling thread's own; a worker's (a window in flight on the second card) would be stale by the exit, so
/// `done` is left in its place.
struct StageScope {
    const char* where;
    int64_t detail, chunk, since_ms;
    const char* prefix;
    const char* done;
    const bool mine;
    StageScope(const char* own_prefix, const char* done_mark, bool own_at_entry)
        : prefix(own_prefix), done(done_mark), mine(own_at_entry) {
        const basalt::core::Progress& p = basalt::core::progress();
        where = p.where.load(), detail = p.detail.load(), chunk = p.chunk.load(), since_ms = p.since_ms.load();
    }
    ~StageScope() {
        if (std::strncmp(basalt::core::progress().where.load(), prefix, std::strlen(prefix)) != 0) return;
        if (!mine) {
            basalt::core::progress_at(done);
            return;
        }
        basalt::core::progress_at(where, detail, chunk);
        basalt::core::progress().since_ms.store(since_ms, std::memory_order_relaxed);
    }
    StageScope(const StageScope&) = delete;
    StageScope& operator=(const StageScope&) = delete;
};

}  // namespace basalt::program::serve
