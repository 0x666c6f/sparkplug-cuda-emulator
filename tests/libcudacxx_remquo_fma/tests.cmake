# Needs libcu++ in CUDA_EMULATOR_LIBCUDACXX: a toolkit's include/cccl, or, with CUDA_EMULATOR_FIXTURES, the archive in tests/cccl_headers, as in hosted CI.
fixture_tests(NAMES libcudacxx_remquo_fma_replay libcudacxx_remquo_fma_faults libcudacxx_remquo_fma_installed NEEDS CUDA_EMULATOR_LIBCUDACXX)
set(libcudacxx_remquo_fma_check python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_replay.py")
add_test(NAME libcudacxx_remquo_fma_replay COMMAND ${libcudacxx_remquo_fma_check} replay "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_remquo_fma" remquo_fma.cu "${CMAKE_CXX_COMPILER}" 1 "$<TARGET_FILE:cuda_emulator_sim>" "${CUDA_EMULATOR_LIBCUDACXX}")
add_test(NAME libcudacxx_remquo_fma_faults COMMAND ${libcudacxx_remquo_fma_check} faults "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_remquo_fma" remquo_fma.cu "${CMAKE_CXX_COMPILER}" 1 "$<TARGET_FILE:cuda_emulator_sim>" "${CUDA_EMULATOR_LIBCUDACXX}" FAULT_PRODUCT)
add_test(NAME libcudacxx_remquo_fma_installed COMMAND ${libcudacxx_remquo_fma_check} installed "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_remquo_fma" remquo_fma.cu "${CMAKE_CXX_COMPILER}" 1 "${CMAKE_BINARY_DIR}" "$<CONFIG>" "${CUDA_EMULATOR_LIBCUDACXX}")
set_tests_properties(libcudacxx_remquo_fma_replay libcudacxx_remquo_fma_faults libcudacxx_remquo_fma_installed PROPERTIES TIMEOUT 300 PROCESSORS 2)
