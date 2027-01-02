fixture_tests(NAMES driver_module_unload_installed)
add_test(NAME driver_module_unload_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/driver_module_unload/check.py"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" "${CMAKE_CXX_COMPILER}")
set_tests_properties(driver_module_unload_installed PROPERTIES TIMEOUT 120)
