#pragma once
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "basalt/model/adapter.hpp"

namespace basalt::models::qwen4exp {
struct Options;
}

namespace basalt::models::qwen4exp {
std::unique_ptr<model::ModelAdapter> make_adapter();
/// The dry run of a start (memory_plan.hpp): load/memory_plan.cpp.
void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p);
std::string auto_ple_mode(const Options& o);
int run_engine(Options& o, std::vector<program::GpuCard>& cards);
bool apply_flag(const model::FlagRow& row, const model::FlagValue& value, model::FlagArgs& args, Options& o, int& code);
std::optional<int> finish_flags(Options& o);
const model::KvFormats& kv_formats();   // the --kv formats, default first
}
