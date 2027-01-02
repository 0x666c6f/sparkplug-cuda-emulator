# Needs libcu++ in CUDA_EMULATOR_LIBCUDACXX: a toolkit's include/cccl, or, with CUDA_EMULATOR_FIXTURES, the archive in tests/cccl_headers, as in hosted CI.
fixture_tests(NAMES libcudacxx_gcd_lcm_replay libcudacxx_gcd_lcm_faults libcudacxx_gcd_lcm_installed NEEDS CUDA_EMULATOR_LIBCUDACXX)
set(libcudacxx_gcd_lcm_check python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_replay.py")
add_test(NAME libcudacxx_gcd_lcm_replay COMMAND ${libcudacxx_gcd_lcm_check} replay "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_gcd_lcm" gcdlcm.cu "${CMAKE_CXX_COMPILER}" 1 "$<TARGET_FILE:cuda_emulator_sim>" "${CUDA_EMULATOR_LIBCUDACXX}")
add_test(NAME libcudacxx_gcd_lcm_faults COMMAND ${libcudacxx_gcd_lcm_check} faults "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_gcd_lcm" gcdlcm.cu "${CMAKE_CXX_COMPILER}" 1 "$<TARGET_FILE:cuda_emulator_sim>" "${CUDA_EMULATOR_LIBCUDACXX}" FAULT_SIGN)
add_test(NAME libcudacxx_gcd_lcm_installed COMMAND ${libcudacxx_gcd_lcm_check} installed "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_gcd_lcm" gcdlcm.cu "${CMAKE_CXX_COMPILER}" 1 "${CMAKE_BINARY_DIR}" "$<CONFIG>" "${CUDA_EMULATOR_LIBCUDACXX}")
set_tests_properties(libcudacxx_gcd_lcm_replay libcudacxx_gcd_lcm_faults libcudacxx_gcd_lcm_installed PROPERTIES TIMEOUT 300 PROCESSORS 2)
