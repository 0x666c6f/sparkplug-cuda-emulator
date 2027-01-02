fixture_tests(NAMES named_barrier_partial_reuse_installed)
add_test(NAME named_barrier_partial_reuse_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/named_barrier_installed/check.py"
  "${test_compiler}" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>"
  "${CMAKE_INSTALL_INCLUDEDIR}" "${CMAKE_INSTALL_LIBDIR}" "$<TARGET_FILE_NAME:cuda_emulator_sim>")
set_tests_properties(named_barrier_partial_reuse_installed PROPERTIES TIMEOUT 240)
