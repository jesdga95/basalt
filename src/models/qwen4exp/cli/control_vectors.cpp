#include "basalt/models/qwen4exp/shared_names.hpp"
#include "control_vectors.hpp"

#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/kernels/cvec.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/options.hpp"
#include "cvec_tables.hpp"

namespace basalt::models::qwen4exp::cli {

// --control-vector-scaled: the files read into tables (cvec_tables.hpp), uploaded for `cvec_apply`.  `summary` is what
// INFO reports ("0" when nothing is applied).
bool load_control_vectors(const Options& o, const basalt::core::ModelGeometry& g, const std::string& model,
                          std::string& summary, std::string& err) {
    CvecRequest q;
    q.files = o.cvec_files;
    q.first = o.cvec_first;
    q.last = o.cvec_last;
    q.mode = o.cvec_mode;
    q.single = o.cvec_mode == 0 ? o.cvec_single : -1;
    q.n_layers = g.n_layers;
    q.n_embd = g.n_embd;
    q.hc = g.hc;
    q.model = model;
    CvecTables t;
    const bool ok = build_cvec_tables(q, t, err);
    for (const std::string& w : t.warnings) basalt::log::warn("basalt generate", "%s", w.c_str());
    if (!ok) return false;
    const char* mode = o.cvec_mode == 0 ? "project" : "add";
    if (t.steered == 0) {
        // alpha 0 (or a zero direction) everywhere: no kernel, no graph change, the stock model bit for bit
        summary = "0";
        basalt::log::info("basalt generate", "control vector mode = %s: every layer's strength is 0, so none is steered", mode);
        return true;
    }
    const int64_t E = g.n_embd;
    if (!basalt::kernels::cvec_upload(t.dir, t.s, o.cvec_mode, t.first, t.last, E, g.hc, t.width == E * g.hc && g.hc > 1, err))
        return false;
    summary = std::string(mode) + (t.width == E ? "" : ":joint") + ":" + std::to_string(t.first) + "-" + std::to_string(t.last) +
              (q.single >= 0 ? ":single" + std::to_string(q.single) : "");
    // the line llama.cpp's patched build prints, so a log shows the same thing
    basalt::log::info("basalt generate", "control vector mode = %s, dir = %s, layers %d..%d (%d steered)", mode,
                      q.single >= 0 ? "single" : "per-layer", t.first, t.last, t.steered);
    return true;
}

}  // namespace basalt::models::qwen4exp::cli
