#pragma once

#include "basalt/core/vulkan_dispatch.hpp"

using basalt::core::check_vk;
using basalt::core::ComputeDevice;
using basalt::core::PushConstants;
using basalt::core::VulkanArena;

struct Shape {
    uint32_t rows, cols, inner;
    float epsilon = 1e-5f;
};
static_assert(sizeof(Shape) == 16);

void parity(const ComputeDevice& gpu, const std::string& directory);
void stq_parity(const ComputeDevice& gpu, const std::string& directory);
void stq_attention_fixture(const ComputeDevice& gpu, const std::string& directory, const char* path);
void attention_parity(const ComputeDevice& gpu, const std::string& directory);
void qwen4_fixture(const ComputeDevice& gpu, const std::string& directory, const char* path);
namespace basalt { class GgufModel; }
void hc_parity(const ComputeDevice& gpu, const std::string& directory, const basalt::GgufModel* model = nullptr);
void gdn_parity(const ComputeDevice& gpu, const std::string& directory, const basalt::GgufModel* model = nullptr);
void qwen4_session(const ComputeDevice& gpu, const std::string& directory, const char* path, const char* output);
void q8_oracle_parity(const ComputeDevice& gpu, const std::string& directory);
void qsa_parity(const ComputeDevice& gpu, const std::string& dir);
void qwen4_ple(const ComputeDevice& gpu, const std::string& directory, const char* path, const char* capture);
void qwen4_block0(const ComputeDevice& gpu, const std::string& directory, const char* path, const char* capture);
void qwen4_head(const ComputeDevice& gpu, const std::string& directory, const char* path, const char* capture);
void qwen4_matched(const ComputeDevice& gpu, const std::string& directory, const char* path, const char* output);
void matched_gdn_parity(const ComputeDevice& gpu, const std::string& directory);
