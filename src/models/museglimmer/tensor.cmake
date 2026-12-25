# src/models/museglimmer/tensor.cmake - Muse Glimmer's two-card tensor parallelism (tensor.hpp: sizing and sharded load;
# tensor_forward.cpp: per-card decode graphs and prompt chunks; kernels/tp_allreduce.cu: fused mapped-memory AllReduce)
# and its multi-GPU parity test. Included by museglimmer.cmake.
target_sources(museglimmer_kernels PRIVATE src/models/museglimmer/kernels/tp_allreduce.cu)
target_sources(model_museglimmer PRIVATE src/models/museglimmer/tensor.cpp src/models/museglimmer/tensor_forward.cpp)
if(BUILD_TESTING)
  add_executable(museglimmer_tensor_parity tests/models/museglimmer/tensor_parity.cu)
  target_link_libraries(museglimmer_tensor_parity PRIVATE museglimmer_kernels kernels window_gemm ${_gpu_runtime_target})
  basalt_gpu_test(NAME museglimmer_tensor_parity COMMAND museglimmer_tensor_parity)
  basalt_gpu_test(NAME museglimmer_tensor_parity_p2p COMMAND museglimmer_tensor_parity --p2p)
  set_tests_properties(museglimmer_tensor_parity museglimmer_tensor_parity_p2p PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
endif()
