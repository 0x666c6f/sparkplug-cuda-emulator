fixture_tests(NAMES surface_3d_trap_x_low_write_after_installed surface_3d_trap_x_high_write_after_installed surface_3d_trap_y_low_write_after_installed surface_3d_trap_y_high_write_after_installed surface_3d_trap_z_low_write_after_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME surface_3d_trap_x_low_write_after_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_3d_trap_write_after/check.py" x_low "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
add_test(NAME surface_3d_trap_x_high_write_after_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_3d_trap_write_after/check.py" x_high "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
add_test(NAME surface_3d_trap_y_low_write_after_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_3d_trap_write_after/check.py" y_low "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
add_test(NAME surface_3d_trap_y_high_write_after_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_3d_trap_write_after/check.py" y_high "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
add_test(NAME surface_3d_trap_z_low_write_after_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/surface_3d_trap_write_after/check.py" z_low "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(surface_3d_trap_x_low_write_after_installed surface_3d_trap_x_high_write_after_installed surface_3d_trap_y_low_write_after_installed surface_3d_trap_y_high_write_after_installed surface_3d_trap_z_low_write_after_installed PROPERTIES TIMEOUT 120 RUN_SERIAL TRUE)
