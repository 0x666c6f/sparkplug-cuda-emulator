fixture_tests(NAMES inline_ptx_cop_hints)
add_test(NAME inline_ptx_cop_hints COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_cop_hints/check.py"
  "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
set_tests_properties(inline_ptx_cop_hints PROPERTIES TIMEOUT 900)
