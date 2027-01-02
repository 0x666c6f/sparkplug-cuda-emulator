fixture_tests(NAMES inline_ptx_wait_liveness)
add_test(NAME inline_ptx_wait_liveness COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_wait_liveness/check.py"
  "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
set_tests_properties(inline_ptx_wait_liveness PROPERTIES TIMEOUT 240)
