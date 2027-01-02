fixture_tests(NAMES cluster_dsmem_atomics_12block cluster_dsmem_atomics_12block_control cluster_dsmem_atomics_12block_installed
  NEEDS CUDA_EMULATOR_FIXTURES)
add_executable(cluster_dsmem_atomics_12block tests/cluster_dsmem_atomics_12block/check.cpp)
target_link_libraries(cluster_dsmem_atomics_12block PRIVATE cuda_emulator::cuda_emulator)
add_test(NAME cluster_dsmem_atomics_12block COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_atomics_12block/check.py" "$<TARGET_FILE:cluster_dsmem_atomics_12block>")
add_test(NAME cluster_dsmem_atomics_12block_control COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_atomics_12block/check.py" --control "$<TARGET_FILE:cluster_dsmem_atomics_12block>")
add_test(NAME cluster_dsmem_atomics_12block_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_atomics_12block/check.py" --installed "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(cluster_dsmem_atomics_12block cluster_dsmem_atomics_12block_control cluster_dsmem_atomics_12block_installed
  PROPERTIES LABELS standalone_fixture TIMEOUT 300)
set_tests_properties(cluster_dsmem_atomics_12block_installed PROPERTIES RUN_SERIAL TRUE)
