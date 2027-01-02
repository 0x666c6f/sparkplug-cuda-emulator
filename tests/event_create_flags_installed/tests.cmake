fixture_tests(NAMES installed_event_create_flags NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME installed_event_create_flags COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/event_create_flags_installed/installed.sh"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(installed_event_create_flags PROPERTIES LABELS standalone_fixture TIMEOUT 90)
