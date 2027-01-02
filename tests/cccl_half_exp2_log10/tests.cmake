# Needs libcu++ in CUDA_EMULATOR_LIBCUDACXX: a toolkit's include/cccl, or, with CUDA_EMULATOR_FIXTURES, the archive in tests/cccl_headers, as in hosted CI.
fixture_tests(NAMES cccl_half_exp2_log10_replay cccl_half_exp2_log10_faults cccl_half_exp2_log10_installed NEEDS CUDA_EMULATOR_LIBCUDACXX)
set(cccl_half_exp2_log10_check python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_replay.py")
add_test(NAME cccl_half_exp2_log10_replay COMMAND ${cccl_half_exp2_log10_check} replay "${CMAKE_CURRENT_SOURCE_DIR}/tests/cccl_half_exp2_log10" half_exp2_log10.cu "${CMAKE_CXX_COMPILER}" 1 "$<TARGET_FILE:cuda_emulator_sim>" "${CUDA_EMULATOR_LIBCUDACXX}")
add_test(NAME cccl_half_exp2_log10_faults COMMAND ${cccl_half_exp2_log10_check} faults "${CMAKE_CURRENT_SOURCE_DIR}/tests/cccl_half_exp2_log10" half_exp2_log10.cu "${CMAKE_CXX_COMPILER}" 1 "$<TARGET_FILE:cuda_emulator_sim>" "${CUDA_EMULATOR_LIBCUDACXX}" FAULT_HOST_BRANCH)
add_test(NAME cccl_half_exp2_log10_installed COMMAND ${cccl_half_exp2_log10_check} installed "${CMAKE_CURRENT_SOURCE_DIR}/tests/cccl_half_exp2_log10" half_exp2_log10.cu "${CMAKE_CXX_COMPILER}" 1 "${CMAKE_BINARY_DIR}" "$<CONFIG>" "${CUDA_EMULATOR_LIBCUDACXX}")
set_tests_properties(cccl_half_exp2_log10_replay cccl_half_exp2_log10_faults cccl_half_exp2_log10_installed PROPERTIES TIMEOUT 300 PROCESSORS 2)
