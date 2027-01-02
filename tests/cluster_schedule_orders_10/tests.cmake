# dsmem_ptx_engine (plain ld, st, atom and red of .shared::cluster) under 6 block and warp orders of the emulator, held to
# both outputs of its GB10 gate (orders.py). The control reuses cluster_schedule_orders_09's ticket kernel.
fixture_tests(NAMES cluster_schedule_orders_10_dsmem_ptx_engine cluster_schedule_orders_10_dsmem_ptx_engine_wrong_rank cluster_schedule_orders_10_control cluster_schedule_orders_10_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME cluster_schedule_orders_10_dsmem_ptx_engine COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_schedule_orders_10/orders.py" "$<TARGET_FILE:dsmem_ptx_engine>")
add_test(NAME cluster_schedule_orders_10_dsmem_ptx_engine_wrong_rank COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_schedule_orders_10/orders.py" "$<TARGET_FILE:dsmem_ptx_engine>" --wrong-rank)
add_test(NAME cluster_schedule_orders_10_control COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_schedule_orders_10/orders.py" --control "$<TARGET_FILE:cluster_schedule_orders_09_tickets>")
add_test(NAME cluster_schedule_orders_10_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_schedule_orders_10/orders.py" --installed "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(cluster_schedule_orders_10_dsmem_ptx_engine cluster_schedule_orders_10_dsmem_ptx_engine_wrong_rank cluster_schedule_orders_10_control cluster_schedule_orders_10_installed
  PROPERTIES LABELS standalone_fixture TIMEOUT 600)
set_tests_properties(cluster_schedule_orders_10_installed PROPERTIES RUN_SERIAL TRUE)
