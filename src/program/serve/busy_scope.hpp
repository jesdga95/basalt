// src/program/serve/busy_scope.hpp - arms the serve stall watchdog over a request or heavy idle command.
#pragma once

#include "basalt/core/progress.hpp"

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

}  // namespace basalt::program::serve
