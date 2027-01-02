# The two cluster occupancy queries by their C declarations, from a C caller of a relocated install, against GB10 gate 2367.
fixture_tests(NAMES cluster_occupancy_c_api_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME cluster_occupancy_c_api_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_occupancy_c_api_installed/installed.py" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(cluster_occupancy_c_api_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180)
