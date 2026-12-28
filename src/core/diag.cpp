// src/core/diag.cpp - the diagnostic switches that carry a name or a path (diag_names.hpp), and the experiment gates' values.
#include "basalt/core/diag_names.hpp"

namespace basalt::core {

DiagNames& diagnostic_names() {
    static DiagNames d;
    return d;
}

double exp_flag(const char* name, double def) {
    const auto& m = diagnostic_names().exp;
    const auto it = m.find(name);
    return it == m.end() ? def : it->second;
}

}  // namespace basalt::core
