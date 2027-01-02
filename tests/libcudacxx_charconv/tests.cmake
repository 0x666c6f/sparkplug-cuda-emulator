# Needs libcu++ in CUDA_EMULATOR_LIBCUDACXX: a toolkit's include/cccl, or, with CUDA_EMULATOR_FIXTURES, the archive in tests/cccl_headers, as in hosted CI.
fixture_tests(NAMES libcudacxx_charconv_replay libcudacxx_charconv_faults libcudacxx_charconv_installed NEEDS CUDA_EMULATOR_LIBCUDACXX)
set(libcudacxx_charconv_check python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_replay.py")
add_test(NAME libcudacxx_charconv_replay COMMAND ${libcudacxx_charconv_check} replay "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_charconv" charconv.cu "${CMAKE_CXX_COMPILER}" 1 "$<TARGET_FILE:cuda_emulator_sim>" "${CUDA_EMULATOR_LIBCUDACXX}")
add_test(NAME libcudacxx_charconv_faults COMMAND ${libcudacxx_charconv_check} faults "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_charconv" charconv.cu "${CMAKE_CXX_COMPILER}" 1 "$<TARGET_FILE:cuda_emulator_sim>" "${CUDA_EMULATOR_LIBCUDACXX}" FAULT_TOUCH)
add_test(NAME libcudacxx_charconv_installed COMMAND ${libcudacxx_charconv_check} installed "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_charconv" charconv.cu "${CMAKE_CXX_COMPILER}" 1 "${CMAKE_BINARY_DIR}" "$<CONFIG>" "${CUDA_EMULATOR_LIBCUDACXX}")
set_tests_properties(libcudacxx_charconv_replay libcudacxx_charconv_faults libcudacxx_charconv_installed PROPERTIES TIMEOUT 300 PROCESSORS 2)
