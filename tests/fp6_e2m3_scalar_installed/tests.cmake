fixture_tests(NAMES fp6_e2m3_scalar_installed)
add_test(NAME fp6_e2m3_scalar_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp6_e2m3_scalar_installed/check.py" "${CMAKE_CXX_COMPILER}"
  "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
set_tests_properties(fp6_e2m3_scalar_installed PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)
