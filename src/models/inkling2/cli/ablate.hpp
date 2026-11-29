// Read an external refusal-direction bank GGUF for Inkling 2.
#pragma once

#include <string>
#include <vector>

namespace basalt::models::inkling2 {

struct Geometry;

/// The host copy of a bank: unit rows laid out [visit][k][width], with the visits that steer it.
struct AblateBank {
    int visits = 0;                ///< P, one bank point per forward visit
    int k = 0;                     ///< directions per steered visit
    int width = 0;                 ///< n_embd
    float scale = 1.0f;
    std::vector<float> dir;        ///< [P][K][width], zero rows at unsteered visits
    std::vector<char> steered;     ///< [P]
    std::string fitted_on;
};

/// The quant labels a bank can name (`--ablate-quant`).
bool ablate_quant_known(const std::string& quant);

/// Parse `fitted_on` (e.g. `GSQ-RCO-IQ3_S`) into its quant suffix (`IQ3_S`).
bool ablate_quant_of_fitted(const std::string& fitted, std::string& quant);

/// Validate `path` against the geometry and the expected quant, normalize its rows and fill `out`.
bool load_ablate(const std::string& path, const std::string& quant, const Geometry& g, AblateBank& out, std::string& err);

}  // namespace basalt::models::inkling2
