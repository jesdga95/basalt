add_library(vulkan_storage STATIC src/core/vulkan_storage.cpp src/core/vulkan_dispatch.cpp)
target_include_directories(vulkan_storage PUBLIC include)
target_link_libraries(vulkan_storage PUBLIC Vulkan::Vulkan PRIVATE warnings)

function(andesite_shader name source)
  add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/${name}.spv"
    COMMAND Vulkan::glslc ${ARGN} -Werror --target-env=vulkan1.1 -MD -MF "${name}.d"
            "${CMAKE_CURRENT_SOURCE_DIR}/${source}" -o "${name}.spv"
    DEPENDS "${source}" DEPFILE "${name}.d" VERBATIM)
endfunction()

foreach(kernel IN ITEMS rmsnorm reduce silu swiglu rope gemv gemm q8_project stq_decode stq_transform stq_project)
  andesite_shader(${kernel} src/kernels/vulkan/${kernel}.comp)
  list(APPEND _vulkan_shaders "${CMAKE_CURRENT_BINARY_DIR}/${kernel}.spv")
endforeach()
foreach(kernel IN ITEMS prepare kv_write kv_write_q4 attention)
  andesite_shader(muse_${kernel} src/models/museglimmer/kernels/vulkan/${kernel}.comp -I${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/vulkan)
  list(APPEND _vulkan_shaders "${CMAKE_CURRENT_BINARY_DIR}/muse_${kernel}.spv")
endforeach()
andesite_shader(muse_attention_q4 src/models/museglimmer/kernels/vulkan/attention.comp -DKV_Q4)
list(APPEND _vulkan_shaders "${CMAKE_CURRENT_BINARY_DIR}/muse_attention_q4.spv")
add_library(muse_vulkan STATIC src/models/museglimmer/vulkan_attention.cpp)
target_link_libraries(muse_vulkan PUBLIC vulkan_storage PRIVATE warnings)
foreach(kernel IN ITEMS hc_mix hc_combine hc_low gdn_conv gdn_step qsa_short)
  andesite_shader(${kernel} src/models/qwen4exp/kernels/vulkan/${kernel}.comp -I${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/vulkan)
  list(APPEND _vulkan_shaders "${CMAKE_CURRENT_BINARY_DIR}/${kernel}.spv")
endforeach()
add_library(qwen4_vulkan STATIC src/models/qwen4exp/gguf_moe.cpp src/models/qwen4exp/vulkan_block.cpp
             src/models/qwen4exp/vulkan_session.cpp
             src/models/qwen4exp/vulkan_hc.cpp src/models/qwen4exp/vulkan_gdn.cpp src/models/qwen4exp/kernels/ngram_hash.cpp)
target_link_libraries(qwen4_vulkan PUBLIC vulkan_storage artifact ggml_quants PRIVATE warnings)
add_custom_target(vulkan_kernels ALL DEPENDS ${_vulkan_shaders})

if(BUILD_TESTING)
  andesite_shader(q8_oracle tests/models/qwen4exp/q8_oracle.comp -I${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/vulkan)
  andesite_shader(q8_dot tests/models/qwen4exp/q8_oracle.comp -DPACKED_DOT -I${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/vulkan)
  andesite_shader(q8_tiles tests/models/qwen4exp/q8_oracle.comp -DPACKED_DOT -DQ8_TILES -I${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/vulkan)
  andesite_shader(vector_add tests/core/vector_add.comp)
  add_executable(vulkan_compute_test tests/core/vulkan_compute_test.cpp tests/models/museglimmer/vulkan_attention.cpp
                 tests/models/qwen4exp/vulkan_hc.cpp tests/models/qwen4exp/vulkan_gdn.cpp
                 tests/models/qwen4exp/vulkan_session.cpp tests/models/qwen4exp/vulkan_qsa.cpp
                 tests/models/qwen4exp/vulkan_ple.cpp
                 tests/models/qwen4exp/vulkan_block0.cpp
                 tests/models/qwen4exp/vulkan_head.cpp
                 tests/core/vulkan_parity.cpp tests/core/vulkan_stq.cpp src/kernels/cpu/stq_pair_reference.cpp
                 "${CMAKE_CURRENT_BINARY_DIR}/vector_add.spv" "${CMAKE_CURRENT_BINARY_DIR}/q8_oracle.spv"
                 "${CMAKE_CURRENT_BINARY_DIR}/q8_dot.spv" "${CMAKE_CURRENT_BINARY_DIR}/q8_tiles.spv")
  add_dependencies(vulkan_compute_test vulkan_kernels)
  target_include_directories(vulkan_compute_test PRIVATE tests/core src)
  target_link_libraries(vulkan_compute_test PRIVATE muse_vulkan qwen4_vulkan artifact ggml_quants tokenizer warnings)
  basalt_gpu_test(NAME vulkan_compute_test COMMAND vulkan_compute_test "${CMAKE_CURRENT_BINARY_DIR}/vector_add.spv")
  basalt_gpu_test(NAME vulkan_kernel_parity COMMAND vulkan_compute_test --parity "${CMAKE_CURRENT_BINARY_DIR}")
  basalt_gpu_test(NAME vulkan_stq_parity COMMAND vulkan_compute_test --stq "${CMAKE_CURRENT_BINARY_DIR}")
  basalt_gpu_test(NAME vulkan_attention_parity COMMAND vulkan_compute_test --attention "${CMAKE_CURRENT_BINARY_DIR}")
  set_tests_properties(vulkan_compute_test vulkan_kernel_parity vulkan_stq_parity vulkan_attention_parity PROPERTIES ENVIRONMENT "VK_LAYER_VALIDATE_SYNC=1")
endif()

# This numerical parity fixture targets the x86_64 Haswell CPU reference.
if(BUILD_TESTING AND CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
  andesite_shader(vision_encoder src/vision/amd/encoder.comp)
  target_sources(vulkan_compute_test PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/vision_encoder.spv")
  andesite_shader(matched_gdn_split tests/models/qwen4exp/matched_gdn.comp)
  andesite_shader(matched_gdn_chunk tests/models/qwen4exp/matched_gdn.comp -DGDN_CHUNK)
  andesite_shader(matched_gdn_verify tests/models/qwen4exp/matched_gdn.comp -DGDN_CHUNK -DGDN_VERIFY)
  andesite_shader(moe_dot tests/models/qwen4exp/moe_dot.comp)
  target_sources(vulkan_compute_test PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/moe_dot.spv")
  include(cmake/matched_qwen4.cmake)
  if(ANDESITE_HOT_EXPERTS)
    andesite_shader(moe_hot tests/models/qwen4exp/moe_dot.comp -DRESIDENT)
    andesite_shader(moe_hot_dot tests/models/qwen4exp/moe_dot.comp -DRESIDENT -DPACKED_DOT)
    target_sources(vulkan_compute_test PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/moe_hot.spv"
                                              "${CMAKE_CURRENT_BINARY_DIR}/moe_hot_dot.spv")
  endif()
  andesite_matched_qwen4(vulkan_compute_test tests/models/qwen4exp/matched_gdn.cpp tests/models/qwen4exp/matched_session.cpp)
  target_sources(vulkan_compute_test PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/matched_gdn_split.spv"
                                            "${CMAKE_CURRENT_BINARY_DIR}/matched_gdn_chunk.spv"
                                            "${CMAKE_CURRENT_BINARY_DIR}/matched_gdn_verify.spv")
  basalt_gpu_test(NAME vulkan_matched_gdn COMMAND vulkan_compute_test --matched-gdn "${CMAKE_CURRENT_BINARY_DIR}")
  set_tests_properties(vulkan_matched_gdn PROPERTIES ENVIRONMENT "VK_LAYER_VALIDATE_SYNC=1")
endif()
