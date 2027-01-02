# The installed occupancy queries against GB10 gates 2330 and 2300: one test for each part of the records.
fixture_tests(NAMES occupancy_available_dynamic_smem_installed occupancy_active_flags_installed occupancy_refusals_installed
  NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME occupancy_available_dynamic_smem_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/occupancy_queries_installed/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" available)
add_test(NAME occupancy_active_flags_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/occupancy_queries_installed/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" flags)
add_test(NAME occupancy_refusals_installed COMMAND bash
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/occupancy_queries_installed/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" refusals)
set_tests_properties(occupancy_available_dynamic_smem_installed occupancy_active_flags_installed occupancy_refusals_installed
  PROPERTIES LABELS standalone_fixture TIMEOUT 90)
