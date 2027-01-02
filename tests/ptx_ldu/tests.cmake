fixture_tests(NAMES inline_ptx_ldu inline_ptx_ldu_installed)
add_test(NAME inline_ptx_ldu COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_ldu/check.py"
  build "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
add_test(NAME inline_ptx_ldu_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_ldu/check.py"
  installed "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" "${CMAKE_CXX_COMPILER}")
set_tests_properties(inline_ptx_ldu inline_ptx_ldu_installed PROPERTIES TIMEOUT 600)
set_tests_properties(inline_ptx_ldu_installed PROPERTIES RUN_SERIAL TRUE)
