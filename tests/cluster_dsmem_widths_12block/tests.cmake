fixture_tests(NAMES cluster_dsmem_widths_12block cluster_dsmem_widths_12block_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_executable(cluster_dsmem_widths_12block tests/cluster_dsmem_widths_12block/check.cpp)
target_link_libraries(cluster_dsmem_widths_12block PRIVATE cuda_emulator::cuda_emulator)
add_test(NAME cluster_dsmem_widths_12block COMMAND cluster_dsmem_widths_12block)
add_test(NAME cluster_dsmem_widths_12block_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_widths_12block/installed.py"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(cluster_dsmem_widths_12block cluster_dsmem_widths_12block_installed
  PROPERTIES LABELS standalone_fixture TIMEOUT 90)
