# src/models/museglimmer/split.cmake - Muse Glimmer's layer split over several cards (split.hpp) and its CPU test.
# Included by museglimmer.cmake.
target_sources(model_museglimmer PRIVATE src/models/museglimmer/split.cpp)
if(BUILD_TESTING)
  add_executable(museglimmer_split_test src/models/museglimmer/split_test.cpp)
  target_link_libraries(museglimmer_split_test PRIVATE model_museglimmer)
  basalt_cpu_test(NAME museglimmer_split_test COMMAND museglimmer_split_test)
endif()
