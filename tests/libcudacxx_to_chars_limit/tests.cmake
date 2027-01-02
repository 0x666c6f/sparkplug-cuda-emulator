# Needs libcu++ in CUDA_EMULATOR_LIBCUDACXX: a toolkit's include/cccl, or, with CUDA_EMULATOR_FIXTURES, the archive in tests/cccl_headers, as in hosted CI. There is no stand-in for it here: the library's own code is what is tested.
fixture_tests(NAMES libcudacxx_to_chars_limit_replay libcudacxx_to_chars_limit_faults libcudacxx_to_chars_limit_installed NEEDS CUDA_EMULATOR_LIBCUDACXX)
set(libcudacxx_to_chars_limit_check python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_to_chars_limit/check.py")
add_test(NAME libcudacxx_to_chars_limit_replay COMMAND ${libcudacxx_to_chars_limit_check} replay "${CMAKE_CXX_COMPILER}" 1 "$<TARGET_FILE:cuda_emulator_sim>" "${CUDA_EMULATOR_LIBCUDACXX}")
add_test(NAME libcudacxx_to_chars_limit_faults COMMAND ${libcudacxx_to_chars_limit_check} faults "${CMAKE_CXX_COMPILER}" 1 "$<TARGET_FILE:cuda_emulator_sim>" "${CUDA_EMULATOR_LIBCUDACXX}")
add_test(NAME libcudacxx_to_chars_limit_installed COMMAND ${libcudacxx_to_chars_limit_check} installed "${CMAKE_CXX_COMPILER}" 1 "${CMAKE_BINARY_DIR}" "$<CONFIG>" "${CUDA_EMULATOR_LIBCUDACXX}")
set_tests_properties(libcudacxx_to_chars_limit_replay libcudacxx_to_chars_limit_faults libcudacxx_to_chars_limit_installed PROPERTIES TIMEOUT 300 PROCESSORS 2)
