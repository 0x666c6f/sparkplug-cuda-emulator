fixture_tests(NAMES double2ll_job1172_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME double2ll_job1172_installed COMMAND bash
  "${CMAKE_CURRENT_LIST_DIR}/run.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(double2ll_job1172_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)
