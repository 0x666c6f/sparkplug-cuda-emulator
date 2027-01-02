fixture_tests(NAMES driver_default_stream_capture_installed)
add_test(NAME driver_default_stream_capture_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/driver_default_stream_capture/check.py"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" "${CMAKE_CXX_COMPILER}")
set_tests_properties(driver_default_stream_capture_installed PROPERTIES TIMEOUT 120)
