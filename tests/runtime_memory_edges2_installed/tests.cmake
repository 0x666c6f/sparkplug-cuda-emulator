# Runtime memory edge cases, part 2, on the installed runtime against GB10 gate 2608 (gb10.txt): one test for each part of the record.
fixture_tests(NAMES runtime_malloc_pitch_large_installed runtime_memcpy2d_memory_kinds_installed runtime_memcpy3d_memory_kinds_installed runtime_memset_memory_kinds_installed runtime_pointer_attributes_more_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME runtime_malloc_pitch_large_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_memory_edges2_installed/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" pitch)
add_test(NAME runtime_memcpy2d_memory_kinds_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_memory_edges2_installed/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" copy2d)
add_test(NAME runtime_memcpy3d_memory_kinds_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_memory_edges2_installed/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" copy3d)
add_test(NAME runtime_memset_memory_kinds_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_memory_edges2_installed/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" set)
add_test(NAME runtime_pointer_attributes_more_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_memory_edges2_installed/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" attributes)
set_tests_properties(runtime_malloc_pitch_large_installed runtime_memcpy2d_memory_kinds_installed runtime_memcpy3d_memory_kinds_installed runtime_memset_memory_kinds_installed runtime_pointer_attributes_more_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)
