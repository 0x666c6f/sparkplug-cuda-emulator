fixture_tests(NAMES event_elapsed_disabled_timing_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME event_elapsed_disabled_timing_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/event_elapsed_disabled_timing_installed/installed.sh"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(event_elapsed_disabled_timing_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)
