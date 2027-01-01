#pragma once

namespace basalt::program::cli {
/// Metadata-only diagnostic; writes an expert capacity plan to stdout, without CUDA allocation or inference.
int expert_plan_subcommand(int argc, char** argv);
}
