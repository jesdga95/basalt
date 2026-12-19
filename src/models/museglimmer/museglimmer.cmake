# src/models/museglimmer/museglimmer.cmake - the Muse Glimmer model: its kernels, its library and its tests.
add_library(museglimmer_kernels STATIC src/models/museglimmer/kernels/attn.cu src/models/museglimmer/kernels/attn_mma.cu
  src/models/museglimmer/kernels/glue.cu)
target_include_directories(museglimmer_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(museglimmer_kernels PUBLIC ${_gpu_runtime_target})
add_library(model_museglimmer STATIC src/models/museglimmer/adapter.cpp src/models/museglimmer/pack.cpp src/models/museglimmer/model.cpp
  src/models/museglimmer/prompt.cpp src/models/museglimmer/session.cpp src/models/museglimmer/session_decode.cpp
  src/models/museglimmer/session_forward.cpp src/models/museglimmer/session_prompt.cpp src/models/museglimmer/session_state.cpp
  src/models/museglimmer/drafter.cpp src/models/museglimmer/drafter_load.cpp
  src/models/museglimmer/batch_draft.cpp)
target_include_directories(model_museglimmer PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src
  PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
target_link_libraries(model_museglimmer PUBLIC model tokenizer engine_session museglimmer_kernels session_core kernels window_gemm prefill_fp4 cublas_library core
  ${_gpu_runtime_target})
include(src/models/museglimmer/vision/vision.cmake)
include(src/models/museglimmer/split.cmake)

if(BUILD_TESTING)
  # what the adapter answers, and a given pack's metadata (CPU)
  add_executable(museglimmer_adapter_test tests/models/museglimmer/adapter_test.cpp)
  target_include_directories(museglimmer_adapter_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(museglimmer_adapter_test PRIVATE model_museglimmer model_file grammar ${_gpu_runtime_target})
  basalt_cpu_test(NAME museglimmer_adapter COMMAND museglimmer_adapter_test)
  # a pack's greedy tokens and repeat bits (needs the pack in BASALT_MUSEGLIMMER_PACK and a device, else skipped)
  add_executable(museglimmer_forward_test tests/models/museglimmer/forward_test.cpp)
  target_include_directories(museglimmer_forward_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(museglimmer_forward_test PRIVATE model_museglimmer model_file ${_gpu_runtime_target})
  basalt_gpu_test(NAME museglimmer_forward COMMAND museglimmer_forward_test)
  # the drafter's block against a float reference (needs a pack with the drafter and a device, else skipped)
  add_executable(museglimmer_draft_test tests/models/museglimmer/draft_test.cpp)
  target_include_directories(museglimmer_draft_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(museglimmer_draft_test PRIVATE model_museglimmer ${_gpu_runtime_target})
  basalt_gpu_test(NAME museglimmer_draft COMMAND museglimmer_draft_test)
  # the drafter in batch rounds: a batch window's commit and a shared drafting pass against lone twins (pack and device)
  add_executable(museglimmer_batch_draft_test tests/models/museglimmer/batch_draft_test.cpp)
  target_include_directories(museglimmer_batch_draft_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_gpu_include_directories})
  target_link_libraries(museglimmer_batch_draft_test PRIVATE model_museglimmer ${_gpu_runtime_target})
  basalt_gpu_test(NAME museglimmer_batch_draft COMMAND museglimmer_batch_draft_test)
  # the prompt attention against a double reference (needs a device)
  add_executable(museglimmer_attn_parity tests/models/museglimmer/attn_parity.cpp)
  target_link_libraries(museglimmer_attn_parity PRIVATE museglimmer_kernels ${_gpu_runtime_target} warnings)
  basalt_gpu_test(NAME museglimmer_attn_parity COMMAND museglimmer_attn_parity)
  # the glue kernels and the decode attention's merge against plain references: the same bits (GPU, synthetic)
  add_executable(museglimmer_glue_parity tests/models/museglimmer/glue_parity.cu)
  target_link_libraries(museglimmer_glue_parity PRIVATE museglimmer_kernels window_gemm ${_gpu_runtime_target})
  basalt_gpu_test(NAME museglimmer_glue_parity COMMAND museglimmer_glue_parity)
  set_tests_properties(museglimmer_glue_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
endif()
