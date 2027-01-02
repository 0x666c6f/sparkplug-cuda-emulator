fixture_tests(NAMES installed_stream_wait_event_flags NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME installed_stream_wait_event_flags COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/stream_wait_event_flags_installed/installed.sh"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(installed_stream_wait_event_flags PROPERTIES LABELS standalone_fixture TIMEOUT 90)
