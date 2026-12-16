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
