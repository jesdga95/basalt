#include "session_fixture.hpp"

void qwen4_session(const ComputeDevice& gpu, const std::string& directory, const char* path, const char* output) {
    run_session<basalt::models::qwen4exp::VulkanSession>(gpu, directory, path, output);
}
