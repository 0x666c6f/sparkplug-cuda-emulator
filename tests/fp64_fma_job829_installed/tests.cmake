fixture_tests(NAMES fp64_fma_job829_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME fp64_fma_job829_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_LIST_DIR}/installed.py" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(fp64_fma_job829_installed PROPERTIES LABELS standalone_fixture TIMEOUT 120)
