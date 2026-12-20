# Optional host tuning, before the first library so the engine and its dependencies agree.
option(BASALT_ZNVER5 "Tune host scheduling for znver5 without changing the instruction set" OFF)
set(BASALT_PGO OFF CACHE STRING "GCC profile-guided optimization of C and C++ (OFF, GENERATE, USE)")
set_property(CACHE BASALT_PGO PROPERTY STRINGS OFF GENERATE USE)
option(BASALT_BOLT "Keep engine relocations and enable the LLVM BOLT targets" OFF)

if(NOT BASALT_PGO MATCHES "^(OFF|GENERATE|USE)$")
  message(FATAL_ERROR "BASALT_PGO must be OFF, GENERATE or USE")
endif()
if(NOT BASALT_ZNVER5 AND NOT BASALT_PGO AND NOT BASALT_BOLT)
  return()
endif()
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT CMAKE_C_COMPILER_ID STREQUAL "GNU"
   OR NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR (CMAKE_CUDA_HOST_COMPILER_ID AND NOT CMAKE_CUDA_HOST_COMPILER_ID STREQUAL "GNU"))
  message(FATAL_ERROR "The optional host tuning settings require Linux and GCC for C, C++ and the nvcc host compiler")
endif()

if(BASALT_ZNVER5)
  # Only the runtime-dispatched source files get ISA flags, including in a tuned build.
  include(CheckCompilerFlag)
  check_compiler_flag(C "-mtune=znver5" _znver5_c)
  check_compiler_flag(CXX "-mtune=znver5" _znver5_cxx)
  check_compiler_flag(CUDA "-Xcompiler=-mtune=znver5" _znver5_cuda)
  if(NOT _znver5_c OR NOT _znver5_cxx OR NOT _znver5_cuda)
    message(FATAL_ERROR "BASALT_ZNVER5 requires x86-64 host compilers supporting -mtune=znver5")
  endif()
  add_compile_options($<$<COMPILE_LANGUAGE:C,CXX>:-mtune=znver5> $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-mtune=znver5>)
endif()

set(_pgo_dir "${CMAKE_BINARY_DIR}/pgo")
if(BASALT_PGO STREQUAL "GENERATE")
  add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:-fprofile-generate=${_pgo_dir};-fprofile-update=atomic>")
  # Programs linked by the CUDA host driver can also pull instrumented objects from a static library.
  add_link_options($<HOST_LINK:-fprofile-generate>)
elseif(BASALT_PGO STREQUAL "USE")
  file(GLOB _profiles "${_pgo_dir}/*.gcda")
  if(NOT _profiles)
    message(FATAL_ERROR "No GCC profiles in ${_pgo_dir}. Build with BASALT_PGO=GENERATE and run a workload first.")
  endif()
  add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:-fprofile-use=${_pgo_dir};-fprofile-partial-training;-Werror=coverage-mismatch>")
endif()

if(BASALT_BOLT)
  find_program(BASALT_LLVM_BOLT llvm-bolt REQUIRED)
  add_compile_options($<$<COMPILE_LANGUAGE:C,CXX>:-fno-reorder-blocks-and-partition>
                      $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fno-reorder-blocks-and-partition>)
endif()
