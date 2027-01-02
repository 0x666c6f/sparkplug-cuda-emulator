# Needs libcu++ in CUDA_EMULATOR_LIBCUDACXX: a toolkit's include/cccl, or, with CUDA_EMULATOR_FIXTURES, the archive in tests/cccl_headers, as in hosted CI.
fixture_tests(NAMES thrust_random_ranlux48_replay thrust_random_ranlux48_faults thrust_random_ranlux48_installed NEEDS CUDA_EMULATOR_LIBCUDACXX)
set(thrust_random_ranlux48_check python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_replay.py")
add_test(NAME thrust_random_ranlux48_replay COMMAND ${thrust_random_ranlux48_check} replay "${CMAKE_CURRENT_SOURCE_DIR}/tests/thrust_random_ranlux48" ranlux48.cu "${CMAKE_CXX_COMPILER}" 1 "$<TARGET_FILE:cuda_emulator_sim>" "${CUDA_EMULATOR_LIBCUDACXX}")
add_test(NAME thrust_random_ranlux48_faults COMMAND ${thrust_random_ranlux48_check} faults "${CMAKE_CURRENT_SOURCE_DIR}/tests/thrust_random_ranlux48" ranlux48.cu "${CMAKE_CXX_COMPILER}" 1 "$<TARGET_FILE:cuda_emulator_sim>" "${CUDA_EMULATOR_LIBCUDACXX}" FAULT_USED_BLOCK)
add_test(NAME thrust_random_ranlux48_installed COMMAND ${thrust_random_ranlux48_check} installed "${CMAKE_CURRENT_SOURCE_DIR}/tests/thrust_random_ranlux48" ranlux48.cu "${CMAKE_CXX_COMPILER}" 1 "${CMAKE_BINARY_DIR}" "$<CONFIG>" "${CUDA_EMULATOR_LIBCUDACXX}")
set_tests_properties(thrust_random_ranlux48_replay thrust_random_ranlux48_faults thrust_random_ranlux48_installed PROPERTIES TIMEOUT 300 PROCESSORS 2)
