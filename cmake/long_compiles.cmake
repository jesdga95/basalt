# cmake/long_compiles.cmake - the libraries whose files take longest to compile, declared before every other library: a
# clean build cannot end before its longest compile does, and Ninja starts the files that are equally far from the end
# in the order they are declared here and in the other modules.
# Included from the top-level CMakeLists.txt at its place in the order.

if(BASALT_MODEL_QWEN4EXP)
# the peer window kernel: one kernel a file, with the experts of every format in it
add_library(model_qwen4exp_peer STATIC
  src/models/qwen4exp/kernels/dec_moe_peer_mix.cu
  src/models/qwen4exp/kernels/dec_moe_peer_exl3.cu
  src/models/qwen4exp/kernels/dec_moe_peer.cu)
target_include_directories(model_qwen4exp_peer PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(model_qwen4exp_peer PUBLIC ${_gpu_runtime_target})
# and on the tensor-core experts: the a-variant architecture, its E2M1 codes convert with cvt.rn.f16x2.e2m1x2
add_library(model_qwen4exp_peer_tiles STATIC src/models/qwen4exp/kernels/dec_moe_peer_tile.cu)
set_target_properties(model_qwen4exp_peer_tiles PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})
target_include_directories(model_qwen4exp_peer_tiles PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(model_qwen4exp_peer_tiles PUBLIC kernels kernels_cpu)
endif()

# the CPU kernels: the AVX2 rows unroll one function a rate (cpu_prefill_libs.cmake has the flags)
add_library(kernels_cpu STATIC src/kernels/cpu/expert.cpp src/kernels/cpu/pool.cpp src/kernels/cpu/pool_groups.cpp
            src/kernels/cpu/pool_native.cpp src/kernels/cpu/iq_planes.cpp src/kernels/cpu/cpu_quota.cpp src/kernels/cpu/expert_layout.cpp
            src/kernels/cpu/q2_avx2.cpp src/kernels/cpu/q2_avx2_vnni.cpp)
