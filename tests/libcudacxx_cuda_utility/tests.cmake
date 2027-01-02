# Needs libcu++ in CUDA_EMULATOR_LIBCUDACXX: a toolkit's include/cccl, or, with CUDA_EMULATOR_FIXTURES, the archive in tests/cccl_headers, as in hosted CI.
fixture_tests(NAMES libcudacxx_cuda_utility_replay libcudacxx_cuda_utility_faults libcudacxx_cuda_utility_installed NEEDS CUDA_EMULATOR_LIBCUDACXX)
set(libcudacxx_cuda_utility_check python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_replay.py")
add_test(NAME libcudacxx_cuda_utility_replay COMMAND ${libcudacxx_cuda_utility_check} replay "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_cuda_utility" utility.cu "${CMAKE_CXX_COMPILER}" 1 "$<TARGET_FILE:cuda_emulator_sim>" "${CUDA_EMULATOR_LIBCUDACXX}")
add_test(NAME libcudacxx_cuda_utility_faults COMMAND ${libcudacxx_cuda_utility_check} faults "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_cuda_utility" utility.cu "${CMAKE_CXX_COMPILER}" 1 "$<TARGET_FILE:cuda_emulator_sim>" "${CUDA_EMULATOR_LIBCUDACXX}" FAULT_OPEN)
add_test(NAME libcudacxx_cuda_utility_installed COMMAND ${libcudacxx_cuda_utility_check} installed "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_cuda_utility" utility.cu "${CMAKE_CXX_COMPILER}" 1 "${CMAKE_BINARY_DIR}" "$<CONFIG>" "${CUDA_EMULATOR_LIBCUDACXX}")
set_tests_properties(libcudacxx_cuda_utility_replay libcudacxx_cuda_utility_faults libcudacxx_cuda_utility_installed PROPERTIES TIMEOUT 300 PROCESSORS 2)
