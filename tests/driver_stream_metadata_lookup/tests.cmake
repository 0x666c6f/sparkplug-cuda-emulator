fixture_tests(NAMES driver_stream_metadata_lookup_installed)
add_test(NAME driver_stream_metadata_lookup_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/driver_stream_metadata_lookup/check.py"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" "${CMAKE_CXX_COMPILER}")
set_tests_properties(driver_stream_metadata_lookup_installed PROPERTIES TIMEOUT 120)
