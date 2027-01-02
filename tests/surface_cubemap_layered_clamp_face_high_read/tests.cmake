fixture_tests(NAMES surface_cubemap_layered_clamp_face_high_read_installed)
add_test(NAME surface_cubemap_layered_clamp_face_high_read_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_cubemap_layered_clamp_face_high_read/check.py"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(surface_cubemap_layered_clamp_face_high_read_installed PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)
