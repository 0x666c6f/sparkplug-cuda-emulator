fixture_tests(NAMES driver_synchronous_copy_capture_installed)
add_test(NAME driver_synchronous_copy_capture_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/driver_synchronous_copy_capture/check.py"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" "${CMAKE_CXX_COMPILER}")
set_tests_properties(driver_synchronous_copy_capture_installed PROPERTIES TIMEOUT 120)
