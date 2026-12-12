// src/program/cli/doctor_run.cpp - `basalt doctor` and the checks `basalt serve` runs first: what the machine is asked
// (the driver, the GPUs, cuBLAS) and the Python half, serve/doctor.py. The judgements are in doctor.cpp.
#include "doctor.hpp"
#include "serve.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/cublas_library.hpp"
#include "basalt/platform/dynlib.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/process.hpp"
#include "basalt/platform/system.hpp"
#include "basalt/program/gpu_select.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <string>
#include <vector>

namespace basalt::program::cli {

namespace {

// The driver's own version ("610.57.04"), from its management library; empty when it does not say.
std::string driver_version_name() {
    const basalt::platform::DynLib lib = basalt::platform::DynLib::open_nvml();
    if (!lib) return {};
    const auto init = lib.sym<int (*)()>("nvmlInit_v2");
    const auto shut = lib.sym<int (*)()>("nvmlShutdown");
    const auto version = lib.sym<int (*)(char*, unsigned)>("nvmlSystemGetDriverVersion");
    if (!init || !version || init() != 0) return {};
    char buf[96] = {0};
    const std::string out = version(buf, sizeof buf) == 0 ? std::string(buf) : std::string();
    if (shut) shut();
    return out;
}

Finding check_cublas() {
    const basalt::platform::CublasLibrary& lib = basalt::platform::cublas_library();
    if (!lib.loaded) return {true, basalt::platform::cublas_missing_line(lib)};
    return {false, "cuBLAS " + std::to_string(lib.major) + "." + std::to_string(lib.minor) + "." +
                       std::to_string(lib.patch) + " (" + (lib.path.empty() ? lib.file : lib.path) + ")"};
}

constexpr int kPythonProblems = 3;   // serve/doctor.py's PROBLEMS

bool says(const std::vector<std::string>& args, const char* word) {
    return std::find(args.begin(), args.end(), word) != args.end();
}

}  // namespace

std::vector<Finding> machine_findings() {
    std::vector<Finding> out;
    int driver = 0;
    if (cudaDriverGetVersion(&driver) != cudaSuccess) driver = 0;
    out.push_back(check_driver(driver, driver_version_name(), CUDART_VERSION / 1000));
    bool known = false;
    std::vector<DoctorCard> cards;
    for (const GpuCard& c : visible_gpus(known)) cards.push_back({c.smi, c.name, c.cc_major, c.cc_minor});
    out.push_back(check_gpus(cards, known, BASALT_CUDA_CC));
    out.push_back(check_cublas());
    return out;
}

bool run_checks(const char* tag, const std::string& exe, const std::string& root, const ServerArgs& sa, bool quiet) {
    std::vector<Finding> found;
    // the server's mock engine needs no GPU, driver or cuBLAS
    if (!says(sa.args, "--mock-engine")) found = machine_findings();
    for (const std::string& p : sa.problems) found.push_back({true, p});
    bool ok = true;
    for (const Finding& f : found) {
        if (f.problem) basalt::log::error(tag, "%s", f.text.c_str());
        else if (!quiet) basalt::log::info(tag, "%s", f.text.c_str());
        ok = ok && !f.problem;
    }
    // The Python half writes its own lines in the same form; 0 is no problem, kPythonProblems is problems it has named,
    // anything else that it did not run to the end.
    std::vector<std::string> py = {sa.python, "-m", "serve.doctor", "--tag", tag};
    if (quiet) py.push_back("--quiet");
    py.insert(py.end(), {"--engine-bin", exe});
    py.insert(py.end(), sa.args.begin(), sa.args.end());
    const int code = basalt::platform::spawn_and_wait(py);
    const std::string fix = "run `uv sync` in " + root + " (uv: https://docs.astral.sh/uv/getting-started/installation/), "
                            "or name an interpreter with --python";
    if (code == -1) {
        basalt::log::error(tag, "%s", ("Python (" + sa.python + ") was not found: " + fix).c_str());
        return false;
    }
    if (code != 0 && code != kPythonProblems) {
        basalt::log::error(tag, "%s", (sa.python + " did not run serve/doctor.py (exit code " + std::to_string(code) +
                                       "): " + fix).c_str());
        return false;
    }
    return ok && code == 0;
}

int doctor_subcommand(int argc, char** argv) {
    ServerArgs sa;
    if (!read_server_args(argc, argv, sa)) return 2;
    const std::string exe = basalt::platform::module_path();
    const std::string root = basalt::platform::install_root();
    if (exe.empty() || root.empty()) {
        basalt::log::error("basalt doctor", "cannot find this binary and the directory above it");
        return 1;
    }
    if (sa.python.empty()) sa.python = basalt::platform::python_interpreter(root);
    // serve/ is imported from the directory above bin/, as `basalt serve` runs it
    if (basalt::platform::set_working_dir(root) != 0) {
        basalt::log::error("basalt doctor", "cannot enter %s", root.c_str());
        return 1;
    }
    const bool ok = run_checks("basalt doctor", exe, root, sa, /*quiet=*/false);
    basalt::log::info("basalt doctor", "%s", ok ? "no problems found" : "a problem above stops `basalt serve`");
    return ok ? 0 : 1;
}

}  // namespace basalt::program::cli
