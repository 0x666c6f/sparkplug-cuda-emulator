fixture_tests(NAMES inline_ptx_cvt_half_sat)
add_test(NAME inline_ptx_cvt_half_sat COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_cvt_half_sat/check.py"
  "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
set_tests_properties(inline_ptx_cvt_half_sat PROPERTIES TIMEOUT 300)
