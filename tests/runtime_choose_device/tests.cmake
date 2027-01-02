fixture_tests(NAMES runtime_choose_device_installed)
add_test(NAME runtime_choose_device_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_choose_device/check.py"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" "${CMAKE_CXX_COMPILER}")
set_tests_properties(runtime_choose_device_installed PROPERTIES TIMEOUT 120)
