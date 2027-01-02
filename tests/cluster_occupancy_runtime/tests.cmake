fixture_tests(NAMES cluster_occupancy_runtime cluster_occupancy_runtime_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_executable(cluster_occupancy_runtime tests/cluster_occupancy_runtime/check.cpp)
target_link_libraries(cluster_occupancy_runtime PRIVATE cuda_emulator::cuda_emulator)
add_test(NAME cluster_occupancy_runtime COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_occupancy_runtime/replay.py" "$<TARGET_FILE:cluster_occupancy_runtime>")
add_test(NAME cluster_occupancy_runtime_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_occupancy_runtime/replay.py" --installed "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(cluster_occupancy_runtime cluster_occupancy_runtime_installed
  PROPERTIES LABELS standalone_fixture TIMEOUT 120)
