# Host-side error text and last-error order on the installed runtime against GB10 gate 2395: one test for each part of gb10.txt.
fixture_tests(NAMES host_error_name_installed host_error_string_installed host_error_undeclared_installed last_error_latest_failure_installed
  last_error_success_keeps_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME host_error_name_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/host_error_text_installed/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" names)
add_test(NAME host_error_string_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/host_error_text_installed/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" strings)
add_test(NAME host_error_undeclared_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/host_error_text_installed/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" undeclared)
add_test(NAME last_error_latest_failure_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/host_error_text_installed/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" latest)
add_test(NAME last_error_success_keeps_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/host_error_text_installed/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" kept)
set_tests_properties(host_error_name_installed host_error_string_installed host_error_undeclared_installed last_error_latest_failure_installed
  last_error_success_keeps_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)
