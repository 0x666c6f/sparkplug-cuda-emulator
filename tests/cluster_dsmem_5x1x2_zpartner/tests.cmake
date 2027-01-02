fixture_tests(NAMES cluster_dsmem_5x1x2_zpartner cluster_dsmem_5x1x2_zpartner_gb10 cluster_dsmem_5x1x2_zpartner_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_executable(cluster_dsmem_5x1x2_zpartner tests/cluster_dsmem_5x1x2_zpartner/check.cpp)
target_link_libraries(cluster_dsmem_5x1x2_zpartner PRIVATE cuda_emulator::cuda_emulator)
add_test(NAME cluster_dsmem_5x1x2_zpartner COMMAND cluster_dsmem_5x1x2_zpartner)
add_test(NAME cluster_dsmem_5x1x2_zpartner_gb10 COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_5x1x2_zpartner/gb10.py"
  "$<TARGET_FILE:cluster_dsmem_5x1x2_zpartner>"
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_5x1x2_zpartner/gb10.txt")
add_test(NAME cluster_dsmem_5x1x2_zpartner_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_dsmem_5x1x2_zpartner/installed.py"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(cluster_dsmem_5x1x2_zpartner cluster_dsmem_5x1x2_zpartner_gb10 cluster_dsmem_5x1x2_zpartner_installed
  PROPERTIES LABELS standalone_fixture TIMEOUT 300)
