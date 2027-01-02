fixture_tests(NAMES float2uint_job1058_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME float2uint_job1058_installed COMMAND bash
  "${CMAKE_CURRENT_LIST_DIR}/run.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(float2uint_job1058_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)
