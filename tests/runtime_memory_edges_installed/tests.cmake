# Runtime memory edge cases on the installed runtime against GB10 gates 2516 to 2521 (gb10.txt): one test for each part of the record.
fixture_tests(NAMES runtime_malloc_pitch_edges_installed runtime_memcpy2d_edges_installed runtime_memset2d_edges_installed runtime_memset3d_edges_installed runtime_memcpy3d_edges_installed runtime_mem_get_info_installed runtime_pointer_attributes_kinds_installed runtime_host_alloc_flags_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME runtime_malloc_pitch_edges_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_memory_edges_installed/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" pitch)
add_test(NAME runtime_memcpy2d_edges_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_memory_edges_installed/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" copy2d)
add_test(NAME runtime_memset2d_edges_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_memory_edges_installed/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" set2d)
add_test(NAME runtime_memset3d_edges_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_memory_edges_installed/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" set3d)
add_test(NAME runtime_memcpy3d_edges_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_memory_edges_installed/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" copy3d)
add_test(NAME runtime_mem_get_info_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_memory_edges_installed/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" info)
add_test(NAME runtime_pointer_attributes_kinds_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_memory_edges_installed/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" attributes)
add_test(NAME runtime_host_alloc_flags_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_memory_edges_installed/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" host)
set_tests_properties(runtime_malloc_pitch_edges_installed runtime_memcpy2d_edges_installed runtime_memset2d_edges_installed runtime_memset3d_edges_installed runtime_memcpy3d_edges_installed runtime_mem_get_info_installed runtime_pointer_attributes_kinds_installed runtime_host_alloc_flags_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)
