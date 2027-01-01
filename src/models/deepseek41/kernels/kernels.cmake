# DeepSeek-V4.1 kernels: the library and its parity tests. Included from the top-level CMakeLists.txt.
add_library(deepseek41_kernels STATIC
  src/models/deepseek41/kernels/engram.cu
  src/models/deepseek41/kernels/attn_index.cu
  src/models/deepseek41/kernels/engram_hash.cpp)
target_include_directories(deepseek41_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(deepseek41_kernels PUBLIC kernels ${_gpu_runtime_target})
set_target_properties(deepseek41_kernels PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})

foreach(_t router_parity norm_parity hc_parity engram_parity attn_index_parity prefill_index_parity)
  if(BUILD_TESTING AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/src/models/deepseek41/kernels/${_t}.cpp)
    add_executable(ds41_${_t} src/models/deepseek41/kernels/${_t}.cpp)
    target_include_directories(ds41_${_t} PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(ds41_${_t} PRIVATE deepseek41_kernels kernels artifact ${_gpu_runtime_target})
    # the inputs behind the frozen hashes are computed on the host: no FMA contraction, which C++ applies by default
    # whenever the flags carry FMA
    target_compile_options(ds41_${_t} PRIVATE $<$<CXX_COMPILER_ID:GNU,Clang>:-ffp-contract=off>)
    set_target_properties(ds41_${_t} PROPERTIES DISABLE_PRECOMPILE_HEADERS ON)
    basalt_gpu_test(NAME ds41_${_t} COMMAND ds41_${_t})
  endif()
endforeach()
  target_link_libraries(ds41_engram_parity PRIVATE kernels_cpu)
if(BUILD_TESTING)
  add_executable(ds41_engram_hash_test
    src/models/deepseek41/kernels/engram_hash_test.cpp
    src/models/deepseek41/kernels/engram_hash.cpp)
  target_include_directories(ds41_engram_hash_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(ds41_engram_hash_test PRIVATE warnings)
  basalt_cpu_test(NAME ds41_engram_hash_test COMMAND ds41_engram_hash_test)
  add_executable(ds41_cache_rows_parity src/models/deepseek41/kernels/cache_rows_parity.cu)
  target_include_directories(ds41_cache_rows_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(ds41_cache_rows_parity PRIVATE platform ${_gpu_runtime_target})
  basalt_gpu_test(NAME ds41_cache_rows_parity COMMAND ds41_cache_rows_parity)
endif()
include(${CMAKE_CURRENT_SOURCE_DIR}/src/models/deepseek41/kernels/attn.cmake)
