# The native AMD worker is a compute-test mode. Keep this benchmark in the
# build tree so it can coexist with the CUDA basalt-bench in bin/.
if(BUILD_TESTING)
  add_executable(basalt-bench src/program/bench_amd.cpp)
  target_link_libraries(basalt-bench PRIVATE platform)
  basalt_embed_manifest(basalt-bench)
endif()
