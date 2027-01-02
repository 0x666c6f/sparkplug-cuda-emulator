fixture_tests(NAMES float2ull_job1596_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME float2ull_job1596_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_LIST_DIR}/installed.py" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(float2ull_job1596_installed PROPERTIES LABELS standalone_fixture TIMEOUT 90)
