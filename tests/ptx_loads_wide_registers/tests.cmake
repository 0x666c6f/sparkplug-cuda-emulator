fixture_tests(NAMES inline_ptx_loads_wide_registers inline_ptx_loads_wide_registers_installed)
add_test(NAME inline_ptx_loads_wide_registers COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_loads_wide_registers/check.py"
  build "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
add_test(NAME inline_ptx_loads_wide_registers_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_loads_wide_registers/check.py"
  installed "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" "${CMAKE_CXX_COMPILER}")
set_tests_properties(inline_ptx_loads_wide_registers inline_ptx_loads_wide_registers_installed PROPERTIES TIMEOUT 600)
set_tests_properties(inline_ptx_loads_wide_registers_installed PROPERTIES RUN_SERIAL TRUE)
