# src/models/nemotronh/nemotronh.cmake - Nemotron-H model library, its kernels and unit tests.
# Included from cmake/model_libs.cmake under `if(BASALT_MODEL_NEMOTRONH)`.

# Nemotron-H (nemotronh): Mamba-2, attention and latent-MoE layers. The experts are not gated (relu^2) and live in the shared
# expert tier; the Mamba-2 scan, its conv and gated norm, and the 128-wide attention are the model's own kernels.
add_library(model_nemotronh STATIC src/models/nemotronh/adapter.cpp src/models/nemotronh/pack.cpp
                                   src/models/nemotronh/model.cpp src/models/nemotronh/session.cpp
                                   src/models/nemotronh/session_head.cpp
                                   src/models/nemotronh/prompt_moe.cpp
                                   src/models/nemotronh/kernels/ops.cu)
target_include_directories(model_nemotronh PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src
  PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
target_link_libraries(model_nemotronh PUBLIC model tokenizer core kernels expert_tier mmq ${_gpu_runtime_target} warnings)
if(BUILD_TESTING)
  # the Mamba-2 conv, scan and gated norm, the attention and the expert sum against double CPU references (GPU)
  add_executable(nemotronh_ops_parity tests/models/nemotronh/ops_parity.cpp)
  target_include_directories(nemotronh_ops_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(nemotronh_ops_parity PRIVATE model_nemotronh ${_gpu_runtime_target})
  basalt_gpu_test(NAME nemotronh_ops_parity COMMAND nemotronh_ops_parity)
  # the kernels' own cost at Super's geometry: us per call and GB/s over the bytes each moves (GPU)
  if(BASALT_BUILD_BENCH)
    add_executable(nemotronh_kernel_bench tests/models/nemotronh/kernels/bench.cpp)
    target_include_directories(nemotronh_kernel_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
    target_link_libraries(nemotronh_kernel_bench PRIVATE model_nemotronh ${_gpu_runtime_target})
    basalt_gpu_test(NAME nemotronh_kernel_bench COMMAND nemotronh_kernel_bench)
  endif()
endif()
