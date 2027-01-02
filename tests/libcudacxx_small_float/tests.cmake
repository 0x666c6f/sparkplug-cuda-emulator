fixture_tests(NAMES libcudacxx_small_float libcudacxx_small_float_installed NEEDS CUDA_EMULATOR_LIBCUDACXX)
# libcu++ limits and classification of the FP8, FP6 and FP4 classes against GB10; it builds its own programs with g++, four at a time.
add_test(NAME libcudacxx_small_float COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_small_float/check.py"
  "${CMAKE_CXX_COMPILER}" "${CUDA_EMULATOR_LIBCUDACXX}")
add_test(NAME libcudacxx_small_float_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_small_float/check.py"
  "${CMAKE_CXX_COMPILER}" "${CUDA_EMULATOR_LIBCUDACXX}" "${CMAKE_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(libcudacxx_small_float libcudacxx_small_float_installed PROPERTIES TIMEOUT 300 PROCESSORS 4)
