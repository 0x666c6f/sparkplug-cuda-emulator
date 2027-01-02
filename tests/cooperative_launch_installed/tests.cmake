# cudaLaunchCooperativeKernel on the installed runtime against GB10 gate 2359: one test for each part of gb10.txt.
fixture_tests(NAMES cooperative_launch_grid_sync_installed cooperative_launch_too_large_installed cooperative_launch_invalid_config_installed
  cooperative_launch_refusals_installed cooperative_launch_last_error_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME cooperative_launch_grid_sync_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cooperative_launch_installed/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" sync)
add_test(NAME cooperative_launch_too_large_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cooperative_launch_installed/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" large)
add_test(NAME cooperative_launch_invalid_config_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cooperative_launch_installed/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" config)
add_test(NAME cooperative_launch_refusals_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cooperative_launch_installed/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" refused)
add_test(NAME cooperative_launch_last_error_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cooperative_launch_installed/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" errors)
set_tests_properties(cooperative_launch_grid_sync_installed cooperative_launch_too_large_installed cooperative_launch_invalid_config_installed
  cooperative_launch_refusals_installed cooperative_launch_last_error_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)
