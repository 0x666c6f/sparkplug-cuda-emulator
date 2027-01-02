fixture_tests(NAMES cluster_ptx_getctarank_installed cluster_ptx_getctarank_installed_controls NEEDS CUDA_EMULATOR_LIBCUDACXX)
add_test(NAME cluster_ptx_getctarank_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_ptx_getctarank_installed/check.py"
  replay "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" "${CMAKE_CXX_COMPILER}" "${CMAKE_INSTALL_LIBDIR}" "${CUDA_EMULATOR_LIBCUDACXX}")
add_test(NAME cluster_ptx_getctarank_installed_controls COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_ptx_getctarank_installed/check.py"
  controls "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" "${CMAKE_CXX_COMPILER}" "${CMAKE_INSTALL_LIBDIR}" "${CUDA_EMULATOR_LIBCUDACXX}")
set_tests_properties(cluster_ptx_getctarank_installed cluster_ptx_getctarank_installed_controls
  PROPERTIES LABELS standalone_fixture TIMEOUT 600 RUN_SERIAL TRUE)
