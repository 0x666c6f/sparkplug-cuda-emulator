# Needs libcu++ in CUDA_EMULATOR_LIBCUDACXX: a toolkit's include/cccl, or, with CUDA_EMULATOR_FIXTURES, the archive in tests/cccl_headers, as in hosted CI.
fixture_tests(NAMES libcudacxx_partial_sum_replay libcudacxx_partial_sum_faults libcudacxx_partial_sum_installed NEEDS CUDA_EMULATOR_LIBCUDACXX)
set(libcudacxx_partial_sum_check python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_replay.py")
add_test(NAME libcudacxx_partial_sum_replay COMMAND ${libcudacxx_partial_sum_check} replay "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_partial_sum" partial.cu "${CMAKE_CXX_COMPILER}" 1 "$<TARGET_FILE:cuda_emulator_sim>" "${CUDA_EMULATOR_LIBCUDACXX}")
add_test(NAME libcudacxx_partial_sum_faults COMMAND ${libcudacxx_partial_sum_check} faults "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_partial_sum" partial.cu "${CMAKE_CXX_COMPILER}" 1 "$<TARGET_FILE:cuda_emulator_sim>" "${CUDA_EMULATOR_LIBCUDACXX}" FAULT_EXCLUSIVE FAULT_PREVIOUS)
add_test(NAME libcudacxx_partial_sum_installed COMMAND ${libcudacxx_partial_sum_check} installed "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_partial_sum" partial.cu "${CMAKE_CXX_COMPILER}" 1 "${CMAKE_BINARY_DIR}" "$<CONFIG>" "${CUDA_EMULATOR_LIBCUDACXX}")
set_tests_properties(libcudacxx_partial_sum_replay libcudacxx_partial_sum_faults libcudacxx_partial_sum_installed PROPERTIES TIMEOUT 300 PROCESSORS 2)
