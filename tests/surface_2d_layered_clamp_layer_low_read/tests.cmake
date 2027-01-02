fixture_tests(NAMES surface_2d_layered_clamp_layer_low_read_installed)
add_test(NAME surface_2d_layered_clamp_layer_low_read_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_2d_layered_clamp_layer_low_read/check.py"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(surface_2d_layered_clamp_layer_low_read_installed PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)
