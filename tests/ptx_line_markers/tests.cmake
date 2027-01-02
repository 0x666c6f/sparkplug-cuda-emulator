fixture_tests(NAMES inline_ptx_line_markers_line inline_ptx_line_markers_file)
add_test(NAME inline_ptx_line_markers_line COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_line_markers/check.py" line
  "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
add_test(NAME inline_ptx_line_markers_file COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_line_markers/check.py" file
  "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
set_tests_properties(inline_ptx_line_markers_line inline_ptx_line_markers_file PROPERTIES TIMEOUT 120)
