# The installed runtime's cudaGetLastError, cudaPeekAtLastError, cudaDeviceGetAttribute and cudaGetDeviceProperties by CUDA's names, from C and C++.
fixture_tests(NAMES runtime_device_queries_installed runtime_query_symbols_installed runtime_device_prop_layout_installed
  runtime_device_query_errors_installed runtime_last_error_exported_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME runtime_device_queries_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_query_exports_installed/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" probe)
add_test(NAME runtime_query_symbols_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_query_exports_installed/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" symbols)
add_test(NAME runtime_device_prop_layout_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_query_exports_installed/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" layout)
add_test(NAME runtime_device_query_errors_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_query_exports_installed/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" errors)
add_test(NAME runtime_last_error_exported_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_query_exports_installed/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" last)
set_tests_properties(runtime_device_queries_installed runtime_query_symbols_installed runtime_device_prop_layout_installed
  runtime_device_query_errors_installed runtime_last_error_exported_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)
