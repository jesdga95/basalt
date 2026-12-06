#include "run.hpp"
#include "session_model.hpp"
#include "../cli/gpu.hpp"
#include "../cli/startup.hpp"

#include "basalt/log.hpp"
#include "basalt/core/vram_budget.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/models/builtin.hpp"
#include "basalt/program/gpu_select.hpp"
#include "basalt/program/options.hpp"

#include <memory>
#include <optional>
#include <vector>

namespace basalt::program::generate {

namespace cli = basalt::program::cli;

int run(int argc, char** argv) {
    basalt::models::register_builtin_models();
    std::unique_ptr<basalt::program::CommonOptions> options;
    const basalt::model::ModelAdapter* adapter = nullptr;
    if (const auto code = cli::start(argc, argv, options, adapter)) return *code;
    basalt::program::CommonOptions& common = *options;
    // ---- the GPUs: chosen before any CUDA call, which then sees only them, the main card as device 0
    std::vector<basalt::program::GpuCard> chosen_cards;
    if (const auto code = cli::select_gpus(common, chosen_cards, adapter)) return *code;
    // ---- the VRAM budget's baseline (--vram-budget-mib): on the primary card, before any weight allocation on any run
    // path (the session model's start or a model's own engine start), so own_vram() counts only what the engine itself
    // holds
    if (basalt::core::vram_budget_on()) {
        std::string budget_err;
        const int primary = common.gpus.cards.empty() ? 0 : common.gpus.cards[0].device;
        if (!basalt::core::init_vram_budget(primary, budget_err)) {
            basalt::log::error("basalt", "%s", budget_err.c_str());
            return 1;
        }
        basalt::log::info("basalt", "VRAM budget: %lld MiB for the engine on CUDA%d; the plans spend it minus what "
                             "the engine already holds, beside whatever VRAM other programs use",
                         (long long) common.vram_budget_mib, primary);
    }
    // ---- the RAM budget's acknowledgement (--ram-budget-mib), beside the VRAM one: on every run path, so a model's
    // own engine start prints it too
    if (basalt::platform::ram_budget_on())
        basalt::log::info("basalt", "RAM budget: %lld MiB for the engine; the plans spend it minus what the "
                             "engine already holds, %lld MiB reserved inside it",
                         (long long) common.ram_budget_mib, (long long) common.ram_reserve_mib);
    // ---- where every loader reads from: the sections of the .basalt file
    if (const auto code = cli::prepare_model_process(common)) return *code;
    if (adapter == nullptr) {
        basalt::log::error("basalt generate", "--model FILE.basalt is required");
        return 2;
    }
    if (const std::optional<int> code = adapter->run(common, chosen_cards)) return *code;
    return run_session_model(common, *adapter);
}

}
