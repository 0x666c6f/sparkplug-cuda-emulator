fixture_tests(NAMES probe_argument_order)
add_test(NAME probe_argument_order COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/probe_argument_order/check.py")
set_tests_properties(probe_argument_order PROPERTIES TIMEOUT 60)
