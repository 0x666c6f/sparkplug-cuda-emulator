# Needs libcu++ in CUDA_EMULATOR_LIBCUDACXX: a toolkit's include/cccl, or, with CUDA_EMULATOR_FIXTURES, the archive in tests/cccl_headers, as in hosted CI.
fixture_tests(NAMES libcudacxx_mixed_compare libcudacxx_mixed_compare_installed NEEDS CUDA_EMULATOR_LIBCUDACXX)
add_test(NAME libcudacxx_mixed_compare COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_mixed_compare/check.py" "${CUDA_EMULATOR_LIBCUDACXX}")
add_test(NAME libcudacxx_mixed_compare_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_mixed_compare/check.py" "${CUDA_EMULATOR_LIBCUDACXX}" "${CMAKE_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(libcudacxx_mixed_compare libcudacxx_mixed_compare_installed PROPERTIES TIMEOUT 180 PROCESSORS 4)
