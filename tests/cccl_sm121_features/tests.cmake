# Needs libcu++ in CUDA_EMULATOR_LIBCUDACXX: a toolkit's include/cccl, or, with CUDA_EMULATOR_FIXTURES, the archive in tests/cccl_headers, as in hosted CI.
fixture_tests(NAMES cccl_sm121_features_replay cccl_sm121_features_faults cccl_sm121_features_installed NEEDS CUDA_EMULATOR_LIBCUDACXX)
set(cccl_sm121_features_check python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_replay.py")
add_test(NAME cccl_sm121_features_replay COMMAND ${cccl_sm121_features_check} replay "${CMAKE_CURRENT_SOURCE_DIR}/tests/cccl_sm121_features" sm121_features.cu "${CMAKE_CXX_COMPILER}" 1 "$<TARGET_FILE:cuda_emulator_sim>" "${CUDA_EMULATOR_LIBCUDACXX}")
add_test(NAME cccl_sm121_features_faults COMMAND ${cccl_sm121_features_check} faults "${CMAKE_CURRENT_SOURCE_DIR}/tests/cccl_sm121_features" sm121_features.cu "${CMAKE_CXX_COMPILER}" 1 "$<TARGET_FILE:cuda_emulator_sim>" "${CUDA_EMULATOR_LIBCUDACXX}" CUDA_EMU_FAULT_NO_SM121_FEATURES)
add_test(NAME cccl_sm121_features_installed COMMAND ${cccl_sm121_features_check} installed "${CMAKE_CURRENT_SOURCE_DIR}/tests/cccl_sm121_features" sm121_features.cu "${CMAKE_CXX_COMPILER}" 1 "${CMAKE_BINARY_DIR}" "$<CONFIG>" "${CUDA_EMULATOR_LIBCUDACXX}")
set_tests_properties(cccl_sm121_features_replay cccl_sm121_features_faults cccl_sm121_features_installed PROPERTIES TIMEOUT 300 PROCESSORS 2)
