fixture_tests(NAMES libcudacxx_small_float_cmath libcudacxx_small_float_cmath_installed NEEDS CUDA_EMULATOR_LIBCUDACXX)
# libcu++ bit_cast, fabs, abs and copysign of the FP8, FP6 and FP4 classes against GB10; it builds its own programs with g++, four at a time.
add_test(NAME libcudacxx_small_float_cmath COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_small_float_cmath/check.py"
  "${CMAKE_CXX_COMPILER}" "${CUDA_EMULATOR_LIBCUDACXX}")
add_test(NAME libcudacxx_small_float_cmath_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_small_float_cmath/check.py"
  "${CMAKE_CXX_COMPILER}" "${CUDA_EMULATOR_LIBCUDACXX}" "${CMAKE_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(libcudacxx_small_float_cmath libcudacxx_small_float_cmath_installed PROPERTIES TIMEOUT 300 PROCESSORS 4)
