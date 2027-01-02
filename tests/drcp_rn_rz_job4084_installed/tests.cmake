fixture_tests(NAMES drcp_rn_rz_job4084_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME drcp_rn_rz_job4084_installed COMMAND bash
  "${CMAKE_CURRENT_LIST_DIR}/run.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(drcp_rn_rz_job4084_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)
