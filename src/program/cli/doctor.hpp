#pragma once

#include <string>
#include <vector>

namespace basalt::program::cli {

struct ServerArgs;

/// One finding of a check: a problem is an error line with its fix, the rest says what was found.
struct Finding {
    bool problem = false;
    std::string text;
};

/// The driver's CUDA version (cudaDriverGetVersion's 1000 * major + 10 * minor; 0 with no driver) against `need_major`,
/// the CUDA major this build's runtime is. `driver_name` is the driver's own version ("610.57.04"), empty when unknown.
Finding check_driver(int driver_cuda, const std::string& driver_name, int need_major);

/// The cards the process sees (`known` false when they could not be listed), against this build's compute capability.
struct DoctorCard {
    int number = -1;          ///< as nvidia-smi numbers it
    std::string name;
    int cc_major = 0, cc_minor = 0;
};
Finding check_gpus(const std::vector<DoctorCard>& cards, bool known, int build_cc);

/// What the machine-side checks find: the driver, the GPUs, cuBLAS. Device queries only; no context is made.
std::vector<Finding> machine_findings();

/// The checks of `basalt doctor`, as `basalt serve` also runs them: the machine's (unless the server runs its mock
/// engine), the paths `sa` could not resolve, then the Python half (serve/doctor.py) run by `sa.python` in `root`. Each
/// problem is one error line under `tag`; with `quiet` false each passing check says what it found. True when there
/// is no problem.
bool run_checks(const char* tag, const std::string& exe, const std::string& root, const ServerArgs& sa, bool quiet);

/// `basalt doctor [--config FILE | MODEL.basalt] [--python PY] [server args...]`: the checks, every line printed; 1
/// when there is a problem, else 0.
int doctor_subcommand(int argc, char** argv);

/// `basalt config check FILE [--json] [--python PY]`: reads the --config file as the server does and names every setting it
/// would refuse (serve/config_check.py); 0 when the file is fine, 1 when it has errors, 2 when it could not be checked.
int config_subcommand(int argc, char** argv);

}  // namespace basalt::program::cli
