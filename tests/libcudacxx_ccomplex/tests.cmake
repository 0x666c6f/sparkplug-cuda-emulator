# Needs libcu++ in CUDA_EMULATOR_LIBCUDACXX: a toolkit's include/cccl, or, with CUDA_EMULATOR_FIXTURES, the archive in tests/cccl_headers, as in hosted CI.
fixture_tests(NAMES libcudacxx_ccomplex_replay libcudacxx_ccomplex_faults libcudacxx_ccomplex_installed NEEDS CUDA_EMULATOR_LIBCUDACXX)
set(libcudacxx_ccomplex_check python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_replay.py")
add_test(NAME libcudacxx_ccomplex_replay COMMAND ${libcudacxx_ccomplex_check} replay "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_ccomplex" ccomplex.cu "${CMAKE_CXX_COMPILER}" 1 "$<TARGET_FILE:cuda_emulator_sim>" "${CUDA_EMULATOR_LIBCUDACXX}")
add_test(NAME libcudacxx_ccomplex_faults COMMAND ${libcudacxx_ccomplex_check} faults "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_ccomplex" ccomplex.cu "${CMAKE_CXX_COMPILER}" 1 "$<TARGET_FILE:cuda_emulator_sim>" "${CUDA_EMULATOR_LIBCUDACXX}" FAULT_CONJ)
add_test(NAME libcudacxx_ccomplex_installed COMMAND ${libcudacxx_ccomplex_check} installed "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_ccomplex" ccomplex.cu "${CMAKE_CXX_COMPILER}" 1 "${CMAKE_BINARY_DIR}" "$<CONFIG>" "${CUDA_EMULATOR_LIBCUDACXX}")
set_tests_properties(libcudacxx_ccomplex_replay libcudacxx_ccomplex_faults libcudacxx_ccomplex_installed PROPERTIES TIMEOUT 300 PROCESSORS 2)
