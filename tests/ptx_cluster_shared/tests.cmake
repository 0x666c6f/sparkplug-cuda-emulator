fixture_tests(NAMES inline_ptx_cluster_shared inline_ptx_cluster_shared_installed)
add_test(NAME inline_ptx_cluster_shared COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_cluster_shared/check.py"
  build "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
add_test(NAME inline_ptx_cluster_shared_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_cluster_shared/check.py"
  installed "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" "${CMAKE_CXX_COMPILER}")
set_tests_properties(inline_ptx_cluster_shared inline_ptx_cluster_shared_installed PROPERTIES TIMEOUT 900)
set_tests_properties(inline_ptx_cluster_shared_installed PROPERTIES RUN_SERIAL TRUE)
