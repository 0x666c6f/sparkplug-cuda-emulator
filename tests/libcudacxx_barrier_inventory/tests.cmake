# Needs libcu++ in CUDA_EMULATOR_LIBCUDACXX: a toolkit's include/cccl, or, with CUDA_EMULATOR_FIXTURES, the archive in tests/cccl_headers, as in hosted CI.
fixture_tests(NAMES libcudacxx_barrier_inventory NEEDS CUDA_EMULATOR_LIBCUDACXX)
add_test(NAME libcudacxx_barrier_inventory COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_barrier_inventory/check.py" "${CMAKE_CXX_COMPILER}" "${CUDA_EMULATOR_LIBCUDACXX}")
set_tests_properties(libcudacxx_barrier_inventory PROPERTIES TIMEOUT 300 PROCESSORS 2)
