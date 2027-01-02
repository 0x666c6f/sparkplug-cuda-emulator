fixture_tests(NAMES surface_1d_layered_clamp_layer_high_read_installed)
add_test(NAME surface_1d_layered_clamp_layer_high_read_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_1d_layered_clamp_layer_high_read/check.py"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(surface_1d_layered_clamp_layer_high_read_installed PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)
