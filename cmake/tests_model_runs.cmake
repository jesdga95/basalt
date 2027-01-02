# cmake/tests_model_runs.cmake - tests (BUILD_TESTING): real-engine runs on a model pack.
# Included from cmake/tests_runs_kernels.cmake.

find_package(Python3 3.12 COMPONENTS Interpreter QUIET)

if(TARGET glm5next_forward_test AND Python3_Interpreter_FOUND)
  foreach(fmt IN ITEMS nvfp4 exl3)
    basalt_gpu_test(NAME glm5next_forward_${fmt}
                    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/models/glm5next/forward_pack.py
                            $<TARGET_FILE:glm5next_forward_test> ${fmt})
    set_tests_properties(glm5next_forward_${fmt} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
  endforeach()
endif()

# closing the engine's stdin mid-request stops it (runs the real engine on a model pack:
# -DBASALT_STDIN_STOP_MODEL=<pack>, with python3)
if(BASALT_STDIN_STOP_MODEL AND Python3_Interpreter_FOUND)
  basalt_gpu_test(NAME stdin_stop_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/stdin_stop_test.py
                          $<TARGET_FILE:basalt> ${BASALT_STDIN_STOP_MODEL} ${CMAKE_CURRENT_SOURCE_DIR}/data/bench/conv.ids
                          ${BASALT_STDIN_STOP_ARGS})
  set_tests_properties(stdin_stop_test PROPERTIES TIMEOUT 600)
endif()

# --gpu-plan's memory section reads only a pack's header, metadata and small sections: each pack is copied that far into a
# sparse file and planned under read_guard.c, which ends the process on a read of any other byte (real packs:
# -DBASALT_PLAN_SPARSE_MODELS="<pack>;<pack>", with python3; Linux, where LD_PRELOAD reaches the engine's reads)
if(BASALT_PLAN_SPARSE_MODELS AND Python3_Interpreter_FOUND AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
  add_library(read_guard SHARED tests/platform/read_guard.c)
  target_link_libraries(read_guard PRIVATE ${CMAKE_DL_LIBS})
  basalt_gpu_test(NAME gpu_plan_sparse_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/gpu_plan_sparse_test.py
                          $<TARGET_FILE:basalt> $<TARGET_FILE:read_guard> ${BASALT_PLAN_SPARSE_MODELS})
  set_tests_properties(gpu_plan_sparse_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)
endif()

# a conversation's next turn after a sleep gives the tokens it gave before it, its state held by the driver's process
# checkpoint meanwhile (runs the real engine on a model pack: -DBASALT_SLEEP_WAKE_MODEL=<pack>, with python3; on a
# card that holds only a part of the experts, -DBASALT_SLEEP_WAKE_ARGS="--expert-cache;N;--adapt-swaps;0")
if(BASALT_SLEEP_WAKE_MODEL AND Python3_Interpreter_FOUND)
  basalt_gpu_test(NAME sleep_wake_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/sleep_wake_test.py
                          $<TARGET_FILE:basalt> ${BASALT_SLEEP_WAKE_MODEL} ${BASALT_SLEEP_WAKE_ARGS})
  set_tests_properties(sleep_wake_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)
endif()

# the engine enforces a request grammar on what it samples (runs the real engine on a model pack:
# -DBASALT_GRAMMAR_MODEL=<pack>, with python3)
if(BASALT_GRAMMAR_MODEL AND Python3_Interpreter_FOUND)
  basalt_gpu_test(NAME grammar_engine_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/grammar_engine_test.py
                          $<TARGET_FILE:basalt> ${BASALT_GRAMMAR_MODEL} ${BASALT_GRAMMAR_ARGS})
  set_tests_properties(grammar_engine_test PROPERTIES TIMEOUT 900)
endif()

# grammar requests under --batch: each slot held to its own grammar (starts the server on a model pack, same
# -DBASALT_GRAMMAR_MODEL, with python3; -DBASALT_GRAMMAR_BATCH_ARGS=<server args>)
if(BASALT_GRAMMAR_MODEL AND Python3_Interpreter_FOUND)
  basalt_gpu_test(NAME grammar_batch_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/grammar_batch_test.py
                          $<TARGET_FILE:basalt> ${BASALT_GRAMMAR_MODEL} ${BASALT_GRAMMAR_BATCH_ARGS})
  set_tests_properties(grammar_batch_test PROPERTIES TIMEOUT 1500)
endif()

# speculative multi-slot batch identity (`--serve --batch 2..64 --spec 8` vs `--batch 1`, cold + warm replay;
# configure with -DBASALT_BATCH_IDENTITY_MODEL=/path/to/model.basalt and optional -DBASALT_BATCH_IDENTITY_ARGS=...)
if(BASALT_BATCH_IDENTITY_MODEL AND Python3_Interpreter_FOUND)
  basalt_gpu_test(NAME batch_spec_identity_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/batch_spec_identity_test.py
                          $<TARGET_FILE:basalt> ${BASALT_BATCH_IDENTITY_MODEL} ${BASALT_BATCH_IDENTITY_ARGS})
  set_tests_properties(batch_spec_identity_test PROPERTIES TIMEOUT 1500)
endif()

# per-slot logit_bias in solo and shared windows (configure with -DBASALT_SLOT_BIAS_MODEL=/path/to/model.basalt
# and optional -DBASALT_SLOT_BIAS_ARGS=...)
if(BASALT_SLOT_BIAS_MODEL AND Python3_Interpreter_FOUND)
  basalt_gpu_test(NAME slot_logit_bias_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/slot_logit_bias_test.py
                          $<TARGET_FILE:basalt> ${BASALT_SLOT_BIAS_MODEL} ${BASALT_SLOT_BIAS_ARGS})
  set_tests_properties(slot_logit_bias_test PROPERTIES TIMEOUT 600)
endif()

# where batch invariance ends for a model with experts in RAM: a short request alone, then beside a conversation whose cache
# grow evicts card copies (configure with -DBASALT_COPY_EVICTION_MODEL=/path/to/inkling2.basalt and optional
# -DBASALT_COPY_EVICTION_ARGS=...)
if(BASALT_COPY_EVICTION_MODEL AND Python3_Interpreter_FOUND)
  basalt_gpu_test(NAME copy_eviction_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/copy_eviction_test.py
                          $<TARGET_FILE:basalt> ${BASALT_COPY_EVICTION_MODEL} -- ${BASALT_COPY_EVICTION_ARGS})
  set_tests_properties(copy_eviction_test PROPERTIES TIMEOUT 2400 SKIP_RETURN_CODE 77)
endif()

# a batch slot stopped by its client holds what the client saw, so the conversation continues without a re-read (same model
# variable as above)
if(BASALT_BATCH_IDENTITY_MODEL AND Python3_Interpreter_FOUND)
  basalt_gpu_test(NAME batch_stop_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/batch_stop_test.py
                          $<TARGET_FILE:basalt> ${BASALT_BATCH_IDENTITY_MODEL} ${BASALT_BATCH_IDENTITY_ARGS})
  set_tests_properties(batch_stop_test PROPERTIES TIMEOUT 600)
endif()

# a pass that continues a reply takes no turn checkpoint inside it (same model variable as above)
if(BASALT_BATCH_IDENTITY_MODEL AND Python3_Interpreter_FOUND)
  basalt_gpu_test(NAME reply_checkpoint_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/reply_checkpoint_test.py
                          $<TARGET_FILE:basalt> ${BASALT_BATCH_IDENTITY_MODEL} ${BASALT_BATCH_IDENTITY_ARGS})
  set_tests_properties(reply_checkpoint_test PROPERTIES TIMEOUT 600)
endif()

# a conversation restored into a slot that served another continues as it did in place (same model variable as above;
# its args may hold a layer split's --gpu and --gpu-mode)
if(BASALT_BATCH_IDENTITY_MODEL AND Python3_Interpreter_FOUND)
  basalt_gpu_test(NAME conversation_restore_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/conversation_restore_test.py
                          $<TARGET_FILE:basalt> ${BASALT_BATCH_IDENTITY_MODEL} ${BASALT_BATCH_IDENTITY_ARGS})
  set_tests_properties(conversation_restore_test PROPERTIES TIMEOUT 600)
endif()

# disk-spill restart across undersized write queues against the ample-queue restore control
if(BASALT_BATCH_IDENTITY_MODEL AND Python3_Interpreter_FOUND)
  basalt_gpu_test(NAME disk_spill_restore_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/disk_spill_restore_test.py
                          $<TARGET_FILE:basalt> ${BASALT_BATCH_IDENTITY_MODEL} -- ${BASALT_BATCH_IDENTITY_ARGS})
  set_tests_properties(disk_spill_restore_test PROPERTIES TIMEOUT 900 SKIP_RETURN_CODE 77)
endif()

# images on a layer split: the in-engine encoder lends the main card's expert-cache slots and gives them back, and the
# picture's rows go through the split prompt path (two cards; a pack with --vision dynamic, e.g. Qwen4-35B-A3B)
if(BASALT_BATCH_IDENTITY_MODEL AND Python3_Interpreter_FOUND)
  basalt_gpu_test(NAME split_vision_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/split_vision_test.py
                          $<TARGET_FILE:basalt> ${BASALT_BATCH_IDENTITY_MODEL} -- ${BASALT_BATCH_IDENTITY_ARGS})
  set_tests_properties(split_vision_test PROPERTIES TIMEOUT 1200 SKIP_RETURN_CODE 77)
endif()

# a sampled window queues its head sampling after the host serves its rings: with the stream's queue nearly full, a
# launch before that blocked in the driver while the window waited for the host (#1806). The test's fill (FILL=1019) is
# tuned to the ~1021-entry queue measured on Windows; BASALT_WINDOW_FILL sets another driver's
if(BASALT_BATCH_IDENTITY_MODEL AND Python3_Interpreter_FOUND)
  basalt_gpu_test(NAME window_fill_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/window_fill_test.py
                          $<TARGET_FILE:basalt> ${BASALT_BATCH_IDENTITY_MODEL} -- ${BASALT_BATCH_IDENTITY_ARGS})
  set_tests_properties(window_fill_test PROPERTIES TIMEOUT 600 SKIP_RETURN_CODE 77)
endif()

# a seeded reply continued in a new run (solo, batch slot, a pass after a thinking budget) draws what one run draws
if(BASALT_BATCH_IDENTITY_MODEL AND Python3_Interpreter_FOUND)
  basalt_gpu_test(NAME reply_seed_test
                  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/program/reply_seed_test.py
                          $<TARGET_FILE:basalt> ${BASALT_BATCH_IDENTITY_MODEL} ${BASALT_BATCH_IDENTITY_ARGS})
  set_tests_properties(reply_seed_test PROPERTIES TIMEOUT 600)
endif()
