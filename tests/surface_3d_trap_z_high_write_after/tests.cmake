fixture_tests(NAMES surface_3d_trap_z_high_write_after_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME surface_3d_trap_z_high_write_after_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_3d_trap_z_high_write_after/check.py" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(surface_3d_trap_z_high_write_after_installed PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)
