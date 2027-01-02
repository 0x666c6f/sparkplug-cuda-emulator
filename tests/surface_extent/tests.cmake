fixture_tests(NAMES surface_extent_width_installed surface_extent_height_installed surface_extent_depth_installed)
add_test(NAME surface_extent_width_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_extent/check.py" width "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
add_test(NAME surface_extent_height_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_extent/check.py" height "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
add_test(NAME surface_extent_depth_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_extent/check.py" depth "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(surface_extent_width_installed surface_extent_height_installed surface_extent_depth_installed PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)
