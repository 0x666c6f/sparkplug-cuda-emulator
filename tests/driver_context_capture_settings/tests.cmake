fixture_tests(NAMES driver_context_capture_settings_installed)
add_test(NAME driver_context_capture_settings_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/driver_context_capture_settings/check.py"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" "${CMAKE_CXX_COMPILER}")
set_tests_properties(driver_context_capture_settings_installed PROPERTIES TIMEOUT 120)
