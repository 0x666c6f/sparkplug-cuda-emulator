# The emulator's cluster arrival order under its 6 block and warp orders, against its recorded enumeration and the structure
# of GB10 gate 2585 (check.py), with a wrong-order control. Uses cluster_schedule_orders_09's ticket kernel.
fixture_tests(NAMES cluster_ticket_orders cluster_ticket_orders_wrong_order NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME cluster_ticket_orders COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_ticket_orders/check.py" "$<TARGET_FILE:cluster_schedule_orders_09_tickets>")
add_test(NAME cluster_ticket_orders_wrong_order COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_ticket_orders/check.py" --wrong-order "$<TARGET_FILE:cluster_schedule_orders_09_tickets>")
set_tests_properties(cluster_ticket_orders cluster_ticket_orders_wrong_order PROPERTIES LABELS standalone_fixture TIMEOUT 120)
