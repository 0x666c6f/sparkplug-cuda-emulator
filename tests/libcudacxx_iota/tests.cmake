# Needs libcu++ in CUDA_EMULATOR_LIBCUDACXX: a toolkit's include/cccl, or, with CUDA_EMULATOR_FIXTURES, the archive in tests/cccl_headers, as in hosted CI.
fixture_tests(NAMES libcudacxx_iota_replay libcudacxx_iota_faults libcudacxx_iota_installed NEEDS CUDA_EMULATOR_LIBCUDACXX)
set(libcudacxx_iota_check python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_replay.py")
add_test(NAME libcudacxx_iota_replay COMMAND ${libcudacxx_iota_check} replay "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_iota" iota.cu "${CMAKE_CXX_COMPILER}" 1 "$<TARGET_FILE:cuda_emulator_sim>" "${CUDA_EMULATOR_LIBCUDACXX}")
add_test(NAME libcudacxx_iota_faults COMMAND ${libcudacxx_iota_check} faults "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_iota" iota.cu "${CMAKE_CXX_COMPILER}" 1 "$<TARGET_FILE:cuda_emulator_sim>" "${CUDA_EMULATOR_LIBCUDACXX}" FAULT_FIRST FAULT_STEP)
add_test(NAME libcudacxx_iota_installed COMMAND ${libcudacxx_iota_check} installed "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_iota" iota.cu "${CMAKE_CXX_COMPILER}" 1 "${CMAKE_BINARY_DIR}" "$<CONFIG>" "${CUDA_EMULATOR_LIBCUDACXX}")
set_tests_properties(libcudacxx_iota_replay libcudacxx_iota_faults libcudacxx_iota_installed PROPERTIES TIMEOUT 300 PROCESSORS 2)
