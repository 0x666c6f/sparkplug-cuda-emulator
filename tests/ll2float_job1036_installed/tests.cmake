fixture_tests(NAMES ll2float_job1036_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME ll2float_job1036_installed COMMAND bash
  "${CMAKE_CURRENT_LIST_DIR}/run.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(ll2float_job1036_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)
