# cmake/doctor.cmake - `basalt doctor` (src/program/cli/doctor*.cpp), the checks `basalt serve` also runs first, and its
# tests. Included after the `basalt` target is made.
target_sources(basalt PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../src/program/cli/doctor.cpp
                              ${CMAKE_CURRENT_LIST_DIR}/../src/program/cli/doctor_run.cpp)
target_link_libraries(basalt PRIVATE cublas_library)

if(BUILD_TESTING)
  # the judgements over a made-up machine: driver versions, card tables
  add_executable(doctor_test ${CMAKE_CURRENT_LIST_DIR}/../tests/program/doctor_test.cpp
                             ${CMAKE_CURRENT_LIST_DIR}/../src/program/cli/doctor.cpp)
  target_include_directories(doctor_test PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../src/program/cli)
  target_link_libraries(doctor_test PRIVATE warnings)
  basalt_cpu_test(NAME doctor_test COMMAND doctor_test)
  # The program itself on a path that names no file: it starts whatever the machine has (no cuBLAS, no driver), and its
  # Python half (the interpreter `basalt serve` would use) names the path with its fix; the exit code is 1.
  basalt_cpu_test(NAME doctor_missing_model_test COMMAND basalt doctor --model ${CMAKE_BINARY_DIR}/no-such.basalt)
  set_tests_properties(doctor_missing_model_test PROPERTIES WILL_FAIL ON)
  basalt_cpu_test(NAME doctor_missing_model_line_test COMMAND basalt doctor --model ${CMAKE_BINARY_DIR}/no-such.basalt)
  set_tests_properties(doctor_missing_model_line_test PROPERTIES PASS_REGULAR_EXPRESSION
    "basalt doctor: error: model: file not found: [^\n]*no-such\\.basalt \\(--model\\): give the path of an existing \\.basalt model file")
endif()
