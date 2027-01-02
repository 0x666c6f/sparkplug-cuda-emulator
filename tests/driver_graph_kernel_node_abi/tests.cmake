fixture_tests(NAMES driver_graph_kernel_node_abi)
add_test(NAME driver_graph_kernel_node_abi COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/driver_graph_kernel_node_abi/check.py"
  "${CMAKE_CXX_COMPILER}" "${CMAKE_CURRENT_SOURCE_DIR}/emu/include")
set_tests_properties(driver_graph_kernel_node_abi PROPERTIES TIMEOUT 60)
