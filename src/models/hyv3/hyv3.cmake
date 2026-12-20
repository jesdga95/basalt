# src/models/hyv3/hyv3.cmake - hyv3 model library, its kernels and unit tests.
# Included from cmake/model_libs.cmake under `if(BASALT_MODEL_HYV3)`.

# hyv3 (Tencent Hy-MT3): grouped-query attention with per-head q/k norms and rotary positions, a dense first layer, then
# sigmoid-routed experts with a shared one. The experts are gated (SwiGLU) and live in the shared expert tier; the
# 128-wide attention over the fp16 cache is the model's own kernel.
add_library(model_hyv3 STATIC src/models/hyv3/adapter.cpp src/models/hyv3/pack.cpp src/models/hyv3/model.cpp
                              src/models/hyv3/session.cpp src/models/hyv3/kernels/ops.cu)
target_include_directories(model_hyv3 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src
  PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
target_link_libraries(model_hyv3 PUBLIC model tokenizer core kernels expert_tier ${_gpu_runtime_target} warnings)
if(BUILD_TESTING)
  # the 128-wide attention over an fp16 cache and the expert sum against double CPU references (GPU)
  add_executable(hyv3_ops_parity tests/models/hyv3/ops_parity.cpp)
  target_include_directories(hyv3_ops_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(hyv3_ops_parity PRIVATE model_hyv3 ${_gpu_runtime_target})
  basalt_gpu_test(NAME hyv3_ops_parity COMMAND hyv3_ops_parity)
endif()
