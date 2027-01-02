# Runtime memory edge cases, part 3, on the installed runtime against GB10 gates 2734 and 2742 (gb10.txt): one test for each part of the record.
fixture_tests(NAMES runtime_memory_calls_in_callback_installed runtime_memory_calls_beside_capture_installed runtime_pinned_memory_misuse_installed runtime_pointer_attributes_after_reset_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME runtime_memory_calls_in_callback_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_memory_edges3_installed/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" callback)
add_test(NAME runtime_memory_calls_beside_capture_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_memory_edges3_installed/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" capture)
add_test(NAME runtime_pinned_memory_misuse_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_memory_edges3_installed/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" host)
add_test(NAME runtime_pointer_attributes_after_reset_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_memory_edges3_installed/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" reset)
set_tests_properties(runtime_memory_calls_in_callback_installed runtime_memory_calls_beside_capture_installed runtime_pinned_memory_misuse_installed runtime_pointer_attributes_after_reset_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)
