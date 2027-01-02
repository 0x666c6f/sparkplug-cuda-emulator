fixture_tests(NAMES double2ull_min_subnormal_modes_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME double2ull_min_subnormal_modes_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_LIST_DIR}/installed.py" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(double2ull_min_subnormal_modes_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)
