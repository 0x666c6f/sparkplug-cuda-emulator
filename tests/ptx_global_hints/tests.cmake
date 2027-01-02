fixture_tests(NAMES inline_ptx_global_hints_spellings inline_ptx_global_hints_normal
  inline_ptx_global_hints_mutant inline_ptx_global_hints_translator_fault)
foreach(part spellings normal mutant translator_fault)
  add_test(NAME inline_ptx_global_hints_${part} COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_global_hints/check.py"
    "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>" "${part}")
  set_tests_properties(inline_ptx_global_hints_${part} PROPERTIES TIMEOUT 1200)
endforeach()
