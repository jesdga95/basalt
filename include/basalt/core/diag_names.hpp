// include/basalt/core/diag_names.hpp - the diagnostic switches that carry a name or a path (the others: diag.hpp).
#pragma once

#include "basalt/core/diag.hpp"

#include <map>
#include <string>

namespace basalt::core {

struct DiagNames {
    std::string trace_dir;     ///< --trace-dir DIR: where the dumps go (default: basalt-traces)
    std::string draft_log;     ///< --draft-log FILE: one line per verify window (width, accepted, ms)
    std::map<std::string, double> exp;   ///< --exp NAME=V: short-lived experiment gates, removed when they resolve
    std::string exp_case;   ///< --exp <name>=PATH: path argument for an experiment gate
};

DiagNames& diagnostic_names();

}  // namespace basalt::core
