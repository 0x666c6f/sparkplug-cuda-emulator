fixture_tests(NAMES surface_1d_layered_clamp_layer_high_write_installed)
add_test(NAME surface_1d_layered_clamp_layer_high_write_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_1d_layered_clamp_layer_high_write/check.py"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(surface_1d_layered_clamp_layer_high_write_installed PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)
