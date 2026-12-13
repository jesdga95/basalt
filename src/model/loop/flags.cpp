// src/model/loop/flags.cpp - --loop-adapter and --loop-passes.  See include/basalt/model/loop/flags.hpp.
#include "basalt/model/loop/flags.hpp"

#include "basalt/log.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/model/flag_table.hpp"

#include <cstdlib>

namespace basalt::model::loop {

void read_loop_flag(Flag flag, FlagArgs& args, LoopFlags& f, int& code) {
    if (flag == Flag::loop_adapter) {   // the table declares a Custom flag: this reads its own value
        f.adapter = args.next("--loop-adapter");
        return;
    }
    if (flag == Flag::loop_adaptive) {
        f.adaptive = true;
        return;
    }
    if (flag == Flag::loop_cache_1x) {
        f.cache_1x = true;
        return;
    }
    if (flag == Flag::loop_tau_p1 || flag == Flag::loop_tau_p2) {
        const bool first = flag == Flag::loop_tau_p1;
        const char* text = args.next(first ? "--loop-tau-p1" : "--loop-tau-p2");
        char* e = nullptr;
        const float v = std::strtof(text, &e);
        if (e == text || *e != '\0' || !(v > 0.0f) || v > 1.0e6f) {
            basalt::log::error("basalt", "%s: expected a positive finite number, got '%s'",
                               first ? "--loop-tau-p1" : "--loop-tau-p2", text);
            code = 2;
            return;
        }
        (first ? f.tau_p1 : f.tau_p2) = v;
        return;
    }
    if (flag == Flag::loop_cal_dump || flag == Flag::loop_stats) {
        const bool dump = flag == Flag::loop_cal_dump;
        (dump ? f.cal_dump : f.stats_path) = args.next(dump ? "--loop-cal-dump" : "--loop-stats");
        return;
    }
    // --loop-passes: the value is optional, a pass count when one follows (cmake/models.cmake order, as route flags)
    f.passes = 0;
    if (args.peek() != nullptr) {
        char* e = nullptr;
        const long n = std::strtol(args.peek(), &e, 10);
        if (e != args.peek() && *e == '\0') {
            args.take();
            if (n < 1 || n > 64) {
                basalt::log::error("basalt", "--loop-passes: expected a pass count of 1 or more, got '%s'", args.peek());
                code = 2;
                return;
            }
            f.passes = (int) n;
        }
    }
}

bool parse_loop_flag(const std::string& a, FlagArgs& args, LoopFlags& f, int& code) {
    if (a == "--loop-adapter") {
        f.adapter = args.next("--loop-adapter");
        return true;
    }
    if (a == "--loop-adaptive") {
        f.adaptive = true;
        return true;
    }
    if (a == "--loop-cache-1x") {
        f.cache_1x = true;
        return true;
    }
    if (a == "--loop-tau-p1" || a == "--loop-tau-p2") {
        const bool first = a == "--loop-tau-p1";
        const char* v = args.next(first ? "--loop-tau-p1" : "--loop-tau-p2");
        char* e = nullptr;
        const float t = std::strtof(v, &e);
        if (e == v || *e != '\0' || !(t > 0.0f) || t > 1.0e6f) {
            basalt::log::error("basalt", "%s: expected a positive finite number, got '%s'", a.c_str(), v);
            code = 2;
            return true;
        }
        (first ? f.tau_p1 : f.tau_p2) = t;
        return true;
    }
    if (a == "--loop-cal-dump" || a == "--loop-stats") {
        const bool dump = a == "--loop-cal-dump";
        (dump ? f.cal_dump : f.stats_path) = args.next(dump ? "--loop-cal-dump" : "--loop-stats");
        return true;
    }
    if (a != "--loop-passes") return false;
    const char* v = args.next("--loop-passes");
    char* e = nullptr;
    const long n = std::strtol(v, &e, 10);
    if (e == v || *e != '\0' || n < 1 || n > 64) {
        basalt::log::error("basalt", "--loop-passes: expected a pass count of 1 or more, got '%s'", v);
        code = 2;
        return true;
    }
    f.passes = (int) n;
    return true;
}

bool check_loop_flags(const LoopFlags& f, std::string& err) {
    if (!f.given() && f.adaptive_given()) {
        err = "--loop-adaptive and --loop-cache-1x need --loop-adapter";
        return false;
    }
    if (!f.given() && (!f.cal_dump.empty() || !f.stats_path.empty())) {
        err = "--loop-cal-dump and --loop-stats need --loop-adapter";
        return false;
    }
    if (f.passes == 1 && (f.adaptive || f.cache_1x)) {
        err = "--loop-adaptive and --loop-cache-1x need two passes or more";
        return false;
    }
    if (f.passes > 0 && f.adapter.empty()) {
        err = "--loop-passes needs --loop-adapter";
        return false;
    }
    return true;
}

}  // namespace basalt::model::loop
