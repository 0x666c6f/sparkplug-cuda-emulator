fixture_tests(NAMES fp64_rounding_environment_installed)
add_test(NAME fp64_rounding_environment_installed
  COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp64_rounding_environment/check.py"
    "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" "${CMAKE_CXX_COMPILER}")
set_tests_properties(fp64_rounding_environment_installed PROPERTIES TIMEOUT 120)
