# cluster_dims_basic_launch (cudaLaunchKernel of __cluster_dims__ kernels, DSMEM peer reads after the cluster barrier)
# under 6 block and warp orders of the emulator, against GB10 gate 2453 (orders.py). The control reuses
# cluster_schedule_orders_09's ticket kernel.
fixture_tests(NAMES cluster_schedule_orders_11_2x1x1 cluster_schedule_orders_11_2x2x1 cluster_schedule_orders_11_2x2x2 cluster_schedule_orders_11_8x1x1 cluster_schedule_orders_11_3x4x1 cluster_schedule_orders_11_3x4x1_portable cluster_schedule_orders_11_2x1x1_grid_3 cluster_schedule_orders_11_2x2x1_grid_4x3 cluster_schedule_orders_11_control cluster_schedule_orders_11_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME cluster_schedule_orders_11_2x1x1 COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_schedule_orders_11/orders.py" "$<TARGET_FILE:cluster_dims_basic_launch>" 2x1x1)
add_test(NAME cluster_schedule_orders_11_2x2x1 COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_schedule_orders_11/orders.py" "$<TARGET_FILE:cluster_dims_basic_launch>" 2x2x1)
add_test(NAME cluster_schedule_orders_11_2x2x2 COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_schedule_orders_11/orders.py" "$<TARGET_FILE:cluster_dims_basic_launch>" 2x2x2)
add_test(NAME cluster_schedule_orders_11_8x1x1 COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_schedule_orders_11/orders.py" "$<TARGET_FILE:cluster_dims_basic_launch>" 8x1x1)
add_test(NAME cluster_schedule_orders_11_3x4x1 COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_schedule_orders_11/orders.py" "$<TARGET_FILE:cluster_dims_basic_launch>" 3x4x1)
add_test(NAME cluster_schedule_orders_11_3x4x1_portable COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_schedule_orders_11/orders.py" "$<TARGET_FILE:cluster_dims_basic_launch>" 3x4x1-portable)
add_test(NAME cluster_schedule_orders_11_2x1x1_grid_3 COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_schedule_orders_11/orders.py" "$<TARGET_FILE:cluster_dims_basic_launch>" 2x1x1-grid-3)
add_test(NAME cluster_schedule_orders_11_2x2x1_grid_4x3 COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_schedule_orders_11/orders.py" "$<TARGET_FILE:cluster_dims_basic_launch>" 2x2x1-grid-4x3)
add_test(NAME cluster_schedule_orders_11_control COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_schedule_orders_11/orders.py" --control "$<TARGET_FILE:cluster_schedule_orders_09_tickets>")
add_test(NAME cluster_schedule_orders_11_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_schedule_orders_11/orders.py" --installed "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(cluster_schedule_orders_11_2x1x1 cluster_schedule_orders_11_2x2x1 cluster_schedule_orders_11_2x2x2 cluster_schedule_orders_11_8x1x1 cluster_schedule_orders_11_3x4x1 cluster_schedule_orders_11_3x4x1_portable cluster_schedule_orders_11_2x1x1_grid_3 cluster_schedule_orders_11_2x2x1_grid_4x3 cluster_schedule_orders_11_control cluster_schedule_orders_11_installed
  PROPERTIES LABELS standalone_fixture TIMEOUT 600)
set_tests_properties(cluster_schedule_orders_11_installed PROPERTIES RUN_SERIAL TRUE)
