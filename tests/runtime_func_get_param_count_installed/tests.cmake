fixture_tests(NAMES runtime_func_get_param_count_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME runtime_func_get_param_count_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_func_get_param_count_installed/installed.sh"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(runtime_func_get_param_count_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)
