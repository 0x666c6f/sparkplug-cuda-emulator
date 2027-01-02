fixture_tests(NAMES cluster_occupancy_statuses cluster_occupancy_statuses_control cluster_occupancy_statuses_installed
  NEEDS CUDA_EMULATOR_FIXTURES)
add_executable(cluster_occupancy_statuses tests/cluster_occupancy_statuses/check.cpp)
target_link_libraries(cluster_occupancy_statuses PRIVATE cuda_emulator::cuda_emulator)
add_test(NAME cluster_occupancy_statuses COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_occupancy_statuses/check.py" "$<TARGET_FILE:cluster_occupancy_statuses>")
add_test(NAME cluster_occupancy_statuses_control COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_occupancy_statuses/check.py" --control "$<TARGET_FILE:cluster_occupancy_statuses>")
add_test(NAME cluster_occupancy_statuses_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_occupancy_statuses/check.py" --installed "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(cluster_occupancy_statuses cluster_occupancy_statuses_control cluster_occupancy_statuses_installed
  PROPERTIES LABELS standalone_fixture TIMEOUT 300)
set_tests_properties(cluster_occupancy_statuses_installed PROPERTIES RUN_SERIAL TRUE)
