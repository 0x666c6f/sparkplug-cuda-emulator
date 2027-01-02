# Needs libcu++ in CUDA_EMULATOR_LIBCUDACXX: a toolkit's include/cccl, or, with CUDA_EMULATOR_FIXTURES, the archive in tests/cccl_headers, as in hosted CI.
fixture_tests(NAMES libcudacxx_latch_replay libcudacxx_latch_faults libcudacxx_latch_installed NEEDS CUDA_EMULATOR_LIBCUDACXX)
set(libcudacxx_latch_check python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_replay.py")
add_test(NAME libcudacxx_latch_replay COMMAND ${libcudacxx_latch_check} replay "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_latch" latch.cu "${CMAKE_CXX_COMPILER}" 1 "$<TARGET_FILE:cuda_emulator_sim>" "${CUDA_EMULATOR_LIBCUDACXX}")
add_test(NAME libcudacxx_latch_faults COMMAND ${libcudacxx_latch_check} faults "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_latch" latch.cu "${CMAKE_CXX_COMPILER}" 1 "$<TARGET_FILE:cuda_emulator_sim>" "${CUDA_EMULATOR_LIBCUDACXX}" FAULT_ONE_STEP)
add_test(NAME libcudacxx_latch_installed COMMAND ${libcudacxx_latch_check} installed "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_latch" latch.cu "${CMAKE_CXX_COMPILER}" 1 "${CMAKE_BINARY_DIR}" "$<CONFIG>" "${CUDA_EMULATOR_LIBCUDACXX}")
set_tests_properties(libcudacxx_latch_replay libcudacxx_latch_faults libcudacxx_latch_installed PROPERTIES TIMEOUT 300 PROCESSORS 2)
