fixture_tests(NAMES installed_stream_priority_refusal NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME installed_stream_priority_refusal COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/stream_priority_refusal_installed/installed.sh"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(installed_stream_priority_refusal PROPERTIES LABELS standalone_fixture TIMEOUT 90)
