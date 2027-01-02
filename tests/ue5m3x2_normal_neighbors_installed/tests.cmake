fixture_tests(NAMES ue5m3x2_normal_neighbors_installed)
add_test(NAME ue5m3x2_normal_neighbors_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/ue5m3x2_normal_neighbors_installed/check.py" "${CMAKE_CXX_COMPILER}"
  "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
set_tests_properties(ue5m3x2_normal_neighbors_installed PROPERTIES TIMEOUT 180)
