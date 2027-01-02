fixture_tests(NAMES driver_batch_recording_installed)
add_test(NAME driver_batch_recording_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/driver_batch_recording/check.py"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" "${CMAKE_CXX_COMPILER}")
set_tests_properties(driver_batch_recording_installed PROPERTIES TIMEOUT 120)
