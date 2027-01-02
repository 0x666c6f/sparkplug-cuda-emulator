fixture_tests(NAMES driver_cluster_policy_portable driver_cluster_policy_portable_control driver_cluster_policy_portable_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_executable(driver_cluster_policy_portable_probe tests/driver_cluster_policy_portable/probe.cpp)
target_link_libraries(driver_cluster_policy_portable_probe PRIVATE cuda_emulator::cuda_emulator)
add_test(NAME driver_cluster_policy_portable COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/driver_cluster_policy_portable/check.py" "$<TARGET_FILE:driver_cluster_policy_portable_probe>")
add_test(NAME driver_cluster_policy_portable_control COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/driver_cluster_policy_portable/check.py" --control "$<TARGET_FILE:driver_cluster_policy_portable_probe>")
add_test(NAME driver_cluster_policy_portable_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/driver_cluster_policy_portable/check.py" --installed "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(driver_cluster_policy_portable driver_cluster_policy_portable_control driver_cluster_policy_portable_installed
  PROPERTIES LABELS standalone_fixture TIMEOUT 300)
set_tests_properties(driver_cluster_policy_portable_installed PROPERTIES RUN_SERIAL TRUE)
