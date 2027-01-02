fixture_tests(NAMES driver_context_create_lookup_installed)
add_test(NAME driver_context_create_lookup_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/driver_context_create_lookup/check.py"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" "${CMAKE_CXX_COMPILER}")
set_tests_properties(driver_context_create_lookup_installed PROPERTIES TIMEOUT 120)
