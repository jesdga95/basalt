// include/basalt/model/cvec_flags.hpp - the control-vector flags of a model that keeps them in the common options
// (llama.cpp's format and meaning):
//
//   --control-vector FILE                 a vector GGUF at scale 1
//   --control-vector-scaled FILE:S[,...]  vectors and their scales, summed per layer
//   --control-vector-layer-range A B      the layers whose output it follows, inclusive (default 1 .. the last)
//   --cvec-mode add|project               h += s v (default), or h -= s (h . v) v with v the unit direction
//   --cvec-dir per-layer|single:L         each layer's own direction, or layer L's on every layer (project)
//
// The flag table (data/flags.toml) names the models that take them.
#pragma once

#include <string>
#include <utility>
#include <vector>

namespace basalt::model {

class FlagArgs;
struct FlagRow;
struct FlagValue;

struct CvecFlags {
    std::vector<std::pair<std::string, float>> files;   ///< each file and its scale; empty: no vector
    int first = 0, last = 0;                            ///< 0: 1 and the last layer
    bool project = false;                               ///< --cvec-mode project
    int single = -1;                                    ///< --cvec-dir single:L (-1: per-layer)
};

/// Stores `row` when it is one of the flags above (`value` as the table read it, a Custom one's own from `args`); false
/// for any other flag. A bad value is an error line and `code` 2.
bool read_cvec_flag(const FlagRow& row, const FlagValue& value, FlagArgs& args, CvecFlags& c, int& code);

}  // namespace basalt::model
