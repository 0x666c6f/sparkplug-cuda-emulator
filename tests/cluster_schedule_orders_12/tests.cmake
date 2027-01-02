# cluster_driver_preferred_dim (cuLaunchKernelEx and the cluster occupancy queries with the preferred cluster dimension)
# under 6 block and warp orders of the emulator, against GB10 gate 2485 (orders.py). The control reuses
# cluster_schedule_orders_09's ticket kernel.
fixture_tests(NAMES cluster_schedule_orders_12_driver_preferred_dim cluster_schedule_orders_12_control cluster_schedule_orders_12_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME cluster_schedule_orders_12_driver_preferred_dim COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_schedule_orders_12/orders.py" "$<TARGET_FILE:cluster_driver_preferred_dim>")
add_test(NAME cluster_schedule_orders_12_control COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_schedule_orders_12/orders.py" --control "$<TARGET_FILE:cluster_schedule_orders_09_tickets>")
add_test(NAME cluster_schedule_orders_12_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_schedule_orders_12/orders.py" --installed "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(cluster_schedule_orders_12_driver_preferred_dim cluster_schedule_orders_12_control cluster_schedule_orders_12_installed
  PROPERTIES LABELS standalone_fixture TIMEOUT 600)
set_tests_properties(cluster_schedule_orders_12_installed PROPERTIES RUN_SERIAL TRUE)
