// src/program/optimize_main.cpp - `basalt-optimize` launcher: resolves paths and execs Python `tools.optimize`.
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/process.hpp"
#include "basalt/platform/system.hpp"

#include <cerrno>
#include <cstring>
#include <string>
#include <vector>

namespace {

bool is_path_flag(const std::string& a) {
    return a == "--model" || a == "--out" || a == "--resume" || a == "--html" ||
           a == "--config-out" || a == "--instant-config" || a == "--community-dir" ||
           a == "--engine-bin" || a == "--bench-bin" || a == "--device-bin";
}

bool is_value_flag(const std::string& a) {
    return a == "--use-case" || a == "--iterate" || a == "--target-tps" || a == "--target-pp-tps" ||
           a == "--target-ctx" || a == "--min-stream-tps" || a == "--min-tgs" || a == "--parallel" ||
           a == "--max-ctx" || a == "--levels" || a == "--reps" || a == "--max-runs" || a == "--timeout" ||
           a == "--min-kv" || a == "--factor" || a == "--pin";
}

std::string sibling_bin(const std::string& exe, const char* name) {
    std::string ext;
    if (exe.size() >= 4) {
        const std::string tail = exe.substr(exe.size() - 4);
        if (tail == ".exe" || tail == ".EXE") ext = tail;
    }
    const size_t slash = exe.find_last_of("/\\");
    if (slash == std::string::npos) return std::string(name) + ext;
    return exe.substr(0, slash + 1) + name + ext;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string exe = basalt::platform::module_path();
    if (exe.empty()) {
        basalt::log::error("basalt-optimize", "cannot find this binary");
        return 1;
    }
    const std::string src_dir = basalt::platform::install_root();
    if (src_dir.empty()) {
        basalt::log::error("basalt-optimize", "cannot find the directory above this binary");
        return 1;
    }

    std::string python;
    std::vector<std::string> forwarded;
    bool have_model = false;

    auto resolve_arg = [&](const std::string& p) -> std::string {
        std::string real;
        return basalt::platform::absolute_path(p, real) ? real : p;
    };

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--python" && i + 1 < argc) {
            python = resolve_arg(argv[++i]);
            continue;
        }
        const size_t eq = a.find('=');
        if (eq != std::string::npos) {
            const std::string flag = a.substr(0, eq);
            if (flag == "--python") {
                python = resolve_arg(a.substr(eq + 1));
                continue;
            }
            if (is_path_flag(flag)) {
                if (flag == "--model") have_model = true;
                forwarded.push_back(flag + "=" + resolve_arg(a.substr(eq + 1)));
                continue;
            }
        }
        if (is_path_flag(a) && i + 1 < argc) {
            if (a == "--model") have_model = true;
            forwarded.push_back(a);
            forwarded.push_back(resolve_arg(argv[++i]));
            continue;
        }
        if (is_value_flag(a) && i + 1 < argc) {
            forwarded.push_back(a);
            forwarded.push_back(argv[++i]);
            continue;
        }
        if (!have_model && !a.empty() && a[0] != '-') {
            have_model = true;
            forwarded.push_back("--model");
            forwarded.push_back(resolve_arg(a));
            continue;
        }
        forwarded.push_back(a);
    }

    if (python.empty()) python = basalt::platform::python_interpreter(src_dir);
    if (basalt::platform::set_working_dir(src_dir) != 0) {
        basalt::log::error("basalt-optimize", "cannot enter %s", src_dir.c_str());
        return 1;
    }

    std::vector<std::string> args = {
        python,
        "-m",
        "tools.optimize",
        "--engine-bin",
        sibling_bin(exe, "basalt"),
        "--bench-bin",
        sibling_bin(exe, "basalt-bench"),
        "--device-bin",
        sibling_bin(exe, "basalt-device"),
    };
    args.insert(args.end(), forwarded.begin(), forwarded.end());
    basalt::platform::exec_replacing(args);
    basalt::log::error("basalt-optimize", "cannot run %s: %s", python.c_str(), std::strerror(errno));
    return 1;
}
