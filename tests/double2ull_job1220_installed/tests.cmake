fixture_tests(NAMES double2ull_job1220_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME double2ull_job1220_installed COMMAND bash
  "${CMAKE_CURRENT_LIST_DIR}/run.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(double2ull_job1220_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)
