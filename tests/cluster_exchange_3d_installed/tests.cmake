fixture_tests(NAMES cluster_exchange_3d_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME cluster_exchange_3d_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_exchange_3d_installed/installed.py"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(cluster_exchange_3d_installed PROPERTIES LABELS standalone_fixture TIMEOUT 300)
