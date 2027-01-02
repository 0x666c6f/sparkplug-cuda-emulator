fixture_tests(NAMES fp4x2_packed_installed)
add_test(NAME fp4x2_packed_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp4x2_packed_installed/check.py" "${CMAKE_CXX_COMPILER}"
  "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
set_tests_properties(fp4x2_packed_installed PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)
