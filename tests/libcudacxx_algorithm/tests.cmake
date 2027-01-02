# Needs libcu++ in CUDA_EMULATOR_LIBCUDACXX: a toolkit's include/cccl, or, with CUDA_EMULATOR_FIXTURES, the archive in tests/cccl_headers, as in hosted CI.
fixture_tests(NAMES libcudacxx_algorithm_replay libcudacxx_algorithm_faults libcudacxx_algorithm_installed NEEDS CUDA_EMULATOR_LIBCUDACXX)
set(libcudacxx_algorithm_check python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_replay.py")
add_test(NAME libcudacxx_algorithm_replay COMMAND ${libcudacxx_algorithm_check} replay "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_algorithm" algorithm.cu "${CMAKE_CXX_COMPILER}" 1 "$<TARGET_FILE:cuda_emulator_sim>" "${CUDA_EMULATOR_LIBCUDACXX}")
add_test(NAME libcudacxx_algorithm_faults COMMAND ${libcudacxx_algorithm_check} faults "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_algorithm" algorithm.cu "${CMAKE_CXX_COMPILER}" 1 "$<TARGET_FILE:cuda_emulator_sim>" "${CUDA_EMULATOR_LIBCUDACXX}" FAULT_UPPER)
add_test(NAME libcudacxx_algorithm_installed COMMAND ${libcudacxx_algorithm_check} installed "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_algorithm" algorithm.cu "${CMAKE_CXX_COMPILER}" 1 "${CMAKE_BINARY_DIR}" "$<CONFIG>" "${CUDA_EMULATOR_LIBCUDACXX}")
set_tests_properties(libcudacxx_algorithm_replay libcudacxx_algorithm_faults libcudacxx_algorithm_installed PROPERTIES TIMEOUT 300 PROCESSORS 2)
