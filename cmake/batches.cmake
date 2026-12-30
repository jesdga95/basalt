# cmake/batches.cmake - C++ sources compiled together. A class split over several files (session_*.cpp, load/, serve/) has
# the same headers in each, and most of a file's compile is those headers: one compile reads them once for all its files.
#
# A batch is a pattern; a new file that matches joins it, and one that matches none is compiled alone. Batches hold what
# belongs together, so few names of unrelated files meet: tools/check_batches.py finds the ones that do. Kernels stay
# alone (their files have instruction-set flags), and so do .cu files, whose modules load one by one.
#
# GCC only, and off with a compiler launcher, like the precompiled header: ccache then works on single files, an edit
# recompiles one, and CI's builds with ccache show that every file still compiles alone. The CI job without ccache compiles
# the batches. Included after every target, before cmake/precompiled_header.cmake.
if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_LAUNCHER OR CMAKE_CXX_COMPILER MATCHES "ccache" OR BASALT_PGO)
  return()
endif()

# basalt_batches(TARGET PATTERN...): a pattern ends within a file name ("/session" is session*.cpp). Its files are one
# compile; a file belongs to the first pattern it matches.
function(basalt_batches target)
  if(NOT TARGET ${target})
    return()
  endif()
  get_target_property(sources ${target} SOURCES)
  list(FILTER sources INCLUDE REGEX "\\.cpp$")
  set(n 0)
  foreach(pattern IN LISTS ARGN)
    math(EXPR n "${n} + 1")
    set(batch ${sources})
    list(FILTER batch INCLUDE REGEX "(${pattern})[^/]*\\.cpp$")
    if(batch)
      set_source_files_properties(${batch} PROPERTIES UNITY_GROUP "batch${n}")
      list(REMOVE_ITEM sources ${batch})
    endif()
  endforeach()
  set_target_properties(${target} PROPERTIES UNITY_BUILD ON UNITY_BUILD_MODE GROUP)
endfunction()

basalt_batches(model_qwen4exp_engine
  "/decode/(layer|layout|kv_arena|expert_dispatch)|qwen4exp/adapters"
  "/decode/(session|native_)|/conversation/"
  "/decode/verify/(batch_|capture|commit|cpu_warm|diagnostics|execution)"
  "/decode/verify/record"
  "/decode/verify/"
  "/decode/mtp/(helpers|lifecycle|tensors|load|head|forward|graphs)"
  "/decode/mtp/"
  "/decode/dflash2"
  "/decode/dmtp")
basalt_batches(model_qwen4exp
  "/load/(engine_|sessions|model|sources)"
  "/load/(memory_plan|cache_|resident_|layer_plan|late_bytes)"
  "/load/(peers|split|prompt_split|dispatch|decode|prefill)"
  "/load/"
  "/serve/(kv|loan|memory|tier)"
  "/serve/(prompt|slot)"
  "/serve/"
  "/(measure|cli)/")
basalt_batches(model_qwen4exp_prefill
  "/prefill/(expert|cpu_experts)"
  "/prefill/(peer|combine|routing|shared_expert|handoff|ple|inputs|staging|stream|ahead)"
  "/prefill/")
basalt_batches(serve_shared
  "/serve/request"
  "/serve/session_(request|engine|pool)"
  "/serve/session_"
  "/serve/")
basalt_batches(grammar
  "/grammar/schema_(tool|free)|/grammar/schema\\."
  "/grammar/(schema_convert|json_schema)")
basalt_batches(model_mistral5
  "/session_(tp2|mtp|batch)"
  "/session"
  "/prompt"
  "/(model|memory_plan|places|pack)"
  "experts|/peer_direct")
basalt_batches(model_museglimmer
  "/session"
  "/split"
  "/(model|placement|places|pack)"
  "/(drafter|batch_draft|prompt)")

# models whose decode loop was not timed as a batch: the files that load them
foreach(target model_hy4flash model_deepseek41 model_inkling2 model_ernie55 model_gemma4 model_glm5next model_xing41)
  basalt_batches(${target} "/(model|memory_plan|pack|places|spill)")
endforeach()
