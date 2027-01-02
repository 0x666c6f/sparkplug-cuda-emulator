# The device-side launch of cuda_device_runtime_api.h against GB10 gate 2345: one test for each part of gb10.txt.
fixture_tests(NAMES device_launch_refusals_installed device_parameter_buffer_installed device_last_error_isolation_installed
  NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME device_launch_refusals_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/device_launch_installed/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" refusals)
add_test(NAME device_parameter_buffer_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/device_launch_installed/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" buffer)
add_test(NAME device_last_error_isolation_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/device_launch_installed/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" isolation)
set_tests_properties(device_launch_refusals_installed device_parameter_buffer_installed device_last_error_isolation_installed
  PROPERTIES LABELS standalone_fixture TIMEOUT 90)
