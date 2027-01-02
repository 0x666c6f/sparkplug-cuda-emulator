fixture_tests(NAMES uint2float_job1077_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME uint2float_job1077_installed COMMAND bash
  "${CMAKE_CURRENT_LIST_DIR}/run.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(uint2float_job1077_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)
