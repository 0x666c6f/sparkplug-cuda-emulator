fixture_tests(NAMES cluster_schedule_orders_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME cluster_schedule_orders_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_schedule_orders_installed/check.py" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(cluster_schedule_orders_installed PROPERTIES LABELS standalone_fixture TIMEOUT 1800 RUN_SERIAL TRUE)
