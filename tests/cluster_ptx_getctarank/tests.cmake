fixture_tests(NAMES cluster_ptx_getctarank cluster_ptx_getctarank_controls NEEDS CUDA_EMULATOR_LIBCUDACXX)
add_test(NAME cluster_ptx_getctarank COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_ptx_getctarank/check.py" replay
  "${CMAKE_CXX_COMPILER}" 2 $<TARGET_FILE:cuda_emulator_sim> "${CUDA_EMULATOR_LIBCUDACXX}")
add_test(NAME cluster_ptx_getctarank_controls COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_ptx_getctarank/check.py" controls
  "${CMAKE_CXX_COMPILER}" 2 $<TARGET_FILE:cuda_emulator_sim> "${CUDA_EMULATOR_LIBCUDACXX}")
set_tests_properties(cluster_ptx_getctarank cluster_ptx_getctarank_controls PROPERTIES LABELS standalone_fixture TIMEOUT 300)
