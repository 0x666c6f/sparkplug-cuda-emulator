fixture_tests(NAMES cluster_driver_preferred_dim cluster_driver_preferred_dim_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_executable(cluster_driver_preferred_dim tests/cluster_driver_preferred_dim/probe.cpp)
target_link_libraries(cluster_driver_preferred_dim PRIVATE cuda_emulator::cuda_emulator)
add_test(NAME cluster_driver_preferred_dim COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_driver_preferred_dim/replay.py" "$<TARGET_FILE:cluster_driver_preferred_dim>")
add_test(NAME cluster_driver_preferred_dim_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_driver_preferred_dim/replay.py" --installed "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(cluster_driver_preferred_dim cluster_driver_preferred_dim_installed
  PROPERTIES LABELS standalone_fixture TIMEOUT 120)
