// include/basalt/model/route_flags.hpp - the opt-in routing flags of the mixture-of-experts models, which trade accuracy for
// fewer experts that no GPU holds (basalt/kernels/route_lossy.hpp):
//
//   --route-tail-skip [R]   in a decode window an expert no GPU holds is neither copied nor computed when every entry of the
//                           window that names it ranks R or lower by router weight (0-based of the model's k); its entries
//                           get weight 0 and the others keep theirs.  R in 1..k-1; the flag alone = k-1.
//   --route-prior [LAMBDA]  a decode window picks its k experts as if every expert a GPU holds had LAMBDA added to the
//                           score its router takes the top k of (the log probability for a softmax router); the weights stay
//                           the router's own, normalised over the picks as the model normalises them.  LAMBDA in (0, 16];
//                           the flag alone = the model's measured default (its scores' scale differs).
//   --route-tail-skip-share SHARE  in a decode window a token drops its lightest experts no GPU holds while their summed
//                           share of its router weight stays <= SHARE, unless another entry of the window still runs that
//                           expert on the CPU.  SHARE in (0, 1).
//   --route-substitution-gap GAP   in a decode window a token swaps an expert no GPU holds for the held expert with the
//                           highest biased score (s + bias) it did not pick when their biased scores differ by at most
//                           GAP of its summed gate score; the substitute takes at most the missed slot's weight.  GAP in (0, 1).
//
// All are off by default and change the output: each one given is named in the start's lossy warning.  The last two do
// not go with the first two.  The flag table (data/flags.toml) names the models that take them; each resolves them in
// its finish_flags.
#pragma once

#include <optional>
#include <string>

namespace basalt::program {
struct CommonOptions;
}

namespace basalt::model {

class FlagArgs;
enum class Flag : int;   // flag_table.hpp

struct RouteFlags {
    int tail_skip = 0;     ///< R; 0 = off, kTailSkipBare = given without a value (finish_route_flags makes it k-1)
    float prior = 0.0f;    ///< LAMBDA; 0 = off, kPriorBare = given without a value (finish_route_flags gives the model's)
    float tail_skip_share = 0.0f;    ///< --route-tail-skip-share; 0 = off
    float substitution_gap = 0.0f;   ///< --route-substitution-gap; 0 = off
    static constexpr int kTailSkipBare = -1;
    static constexpr float kPriorBare = -1.0f;
    bool has_good_lossy() const { return tail_skip_share > 0.0f || substitution_gap > 0.0f; }
};

/// Reads a routing flag (`flag`) with its value: optional for --route-tail-skip and --route-prior, required for
/// --route-tail-skip-share and --route-substitution-gap.  A missing or out-of-range value is an error line and `code` 2.
void read_route_flag(Flag flag, FlagArgs& args, RouteFlags& r, int& code);
/// Once the model's routed experts per token (`top_k`) are known: the bare R becomes top_k - 1, an R of top_k or more is
/// refused (exit code 2 after the error line, area `area`), as is a flag of the first two with one of the last two, the
/// bare LAMBDA becomes `prior_bare`, and each flag on is added to o.lossy.
std::optional<int> finish_route_flags(program::CommonOptions& o, int top_k, float prior_bare, const char* area);

}  // namespace basalt::model
