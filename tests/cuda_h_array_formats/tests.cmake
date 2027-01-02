fixture_tests(NAMES cuda_h_array_formats_installed)
add_test(NAME cuda_h_array_formats_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/cuda_h_array_formats/check.py"
  "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>" "${CMAKE_CXX_COMPILER}")
set_tests_properties(cuda_h_array_formats_installed PROPERTIES TIMEOUT 180)
