fixture_tests(NAMES float2ll_job1852_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME float2ll_job1852_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_LIST_DIR}/installed.py" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(float2ll_job1852_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)
