# Needs libcu++ in CUDA_EMULATOR_LIBCUDACXX: a toolkit's include/cccl, or, with CUDA_EMULATOR_FIXTURES, the archive in tests/cccl_headers, as in hosted CI.
fixture_tests(NAMES libcudacxx_cassert_replay libcudacxx_cassert_faults libcudacxx_cassert_installed NEEDS CUDA_EMULATOR_LIBCUDACXX)
set(libcudacxx_cassert_check python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_replay.py")
add_test(NAME libcudacxx_cassert_replay COMMAND ${libcudacxx_cassert_check} replay "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_cassert" cassert.cu "${CMAKE_CXX_COMPILER}" 1 "$<TARGET_FILE:cuda_emulator_sim>" "${CUDA_EMULATOR_LIBCUDACXX}")
add_test(NAME libcudacxx_cassert_faults COMMAND ${libcudacxx_cassert_check} faults "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_cassert" cassert.cu "${CMAKE_CXX_COMPILER}" 1 "$<TARGET_FILE:cuda_emulator_sim>" "${CUDA_EMULATOR_LIBCUDACXX}" NDEBUG)
add_test(NAME libcudacxx_cassert_installed COMMAND ${libcudacxx_cassert_check} installed "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_cassert" cassert.cu "${CMAKE_CXX_COMPILER}" 1 "${CMAKE_BINARY_DIR}" "$<CONFIG>" "${CUDA_EMULATOR_LIBCUDACXX}")
set_tests_properties(libcudacxx_cassert_replay libcudacxx_cassert_faults libcudacxx_cassert_installed PROPERTIES TIMEOUT 300 PROCESSORS 2)
