fixture_tests(NAMES libcudacxx_half_math_rounding libcudacxx_half_math_rounding_installed NEEDS CUDA_EMULATOR_LIBCUDACXX)
# libcu++ math of __half and __nv_bfloat16 against GB10, one group of functions per test; it builds its own programs with g++, four at a time.
add_test(NAME libcudacxx_half_math_rounding COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_half_math/check.py" rounding
  "${CMAKE_CXX_COMPILER}" "${CUDA_EMULATOR_LIBCUDACXX}" "$<TARGET_FILE:cuda_emulator_sim>")
add_test(NAME libcudacxx_half_math_rounding_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_half_math/check.py" rounding
  "${CMAKE_CXX_COMPILER}" "${CUDA_EMULATOR_LIBCUDACXX}" "${CMAKE_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(libcudacxx_half_math_rounding libcudacxx_half_math_rounding_installed PROPERTIES TIMEOUT 300 PROCESSORS 4)
