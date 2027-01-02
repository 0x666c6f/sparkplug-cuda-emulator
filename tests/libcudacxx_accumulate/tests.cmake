# Needs libcu++ in CUDA_EMULATOR_LIBCUDACXX: a toolkit's include/cccl, or, with CUDA_EMULATOR_FIXTURES, the archive in tests/cccl_headers, as in hosted CI.
fixture_tests(NAMES libcudacxx_accumulate_replay libcudacxx_accumulate_faults libcudacxx_accumulate_installed NEEDS CUDA_EMULATOR_LIBCUDACXX)
set(libcudacxx_accumulate_check python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_replay.py")
add_test(NAME libcudacxx_accumulate_replay COMMAND ${libcudacxx_accumulate_check} replay "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_accumulate" accumulate.cu "${CMAKE_CXX_COMPILER}" 1 "$<TARGET_FILE:cuda_emulator_sim>" "${CUDA_EMULATOR_LIBCUDACXX}")
add_test(NAME libcudacxx_accumulate_faults COMMAND ${libcudacxx_accumulate_check} faults "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_accumulate" accumulate.cu "${CMAKE_CXX_COMPILER}" 1 "$<TARGET_FILE:cuda_emulator_sim>" "${CUDA_EMULATOR_LIBCUDACXX}" FAULT_INIT FAULT_OPERATION)
add_test(NAME libcudacxx_accumulate_installed COMMAND ${libcudacxx_accumulate_check} installed "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_accumulate" accumulate.cu "${CMAKE_CXX_COMPILER}" 1 "${CMAKE_BINARY_DIR}" "$<CONFIG>" "${CUDA_EMULATOR_LIBCUDACXX}")
set_tests_properties(libcudacxx_accumulate_replay libcudacxx_accumulate_faults libcudacxx_accumulate_installed PROPERTIES TIMEOUT 300 PROCESSORS 2)
