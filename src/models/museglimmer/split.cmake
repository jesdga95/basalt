# src/models/museglimmer/split.cmake - Muse Glimmer's layer split over several cards (split.hpp: the sizing and the model's
# hooks; split_forward.cpp: the run over the cards) and its CPU test.
# Included by museglimmer.cmake.
target_sources(model_museglimmer PRIVATE src/models/museglimmer/split.cpp src/models/museglimmer/split_forward.cpp
  src/models/museglimmer/split_blas.cpp src/models/museglimmer/split_heads.cpp)
if(BUILD_TESTING)
  add_executable(museglimmer_split_test src/models/museglimmer/split_test.cpp)
  target_link_libraries(museglimmer_split_test PRIVATE model_museglimmer kernels_cpu)
  basalt_cpu_test(NAME museglimmer_split_test COMMAND museglimmer_split_test)
  add_executable(museglimmer_tree_cap_test src/models/museglimmer/tree_cap_test.cpp)
  target_link_libraries(museglimmer_tree_cap_test PRIVATE model_museglimmer kernels_cpu)
  basalt_cpu_test(NAME museglimmer_tree_cap_test COMMAND museglimmer_tree_cap_test)
endif()
