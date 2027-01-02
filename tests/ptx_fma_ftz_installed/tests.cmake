fixture_tests(NAMES ptx_fma_ftz_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME ptx_fma_ftz_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_LIST_DIR}/check.py" "${CMAKE_CURRENT_BINARY_DIR}"
  "$<CONFIG>" "${CMAKE_CXX_COMPILER}" "${CMAKE_INSTALL_LIBDIR}")
set_tests_properties(ptx_fma_ftz_installed PROPERTIES LABELS standalone_fixture TIMEOUT 120)
