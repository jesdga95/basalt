// src/model/loop/flags.cpp - --loop-adapter and --loop-passes.  See include/basalt/model/loop/flags.hpp.
#include "basalt/model/loop/flags.hpp"

#include "basalt/log.hpp"
#include "basalt/model/flags.hpp"

#include <cstdlib>

namespace basalt::model::loop {

bool parse_loop_flag(const std::string& a, FlagArgs& args, LoopFlags& f, int& code) {
    if (a == "--loop-adapter") {
        f.adapter = args.next("--loop-adapter");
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
    if (f.passes > 0 && f.adapter.empty()) {
        err = "--loop-passes needs --loop-adapter";
        return false;
    }
    return true;
}

}  // namespace basalt::model::loop
