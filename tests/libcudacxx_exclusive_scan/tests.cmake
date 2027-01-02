# Needs libcu++ in CUDA_EMULATOR_LIBCUDACXX: a toolkit's include/cccl, or, with CUDA_EMULATOR_FIXTURES, the archive in tests/cccl_headers, as in hosted CI.
fixture_tests(NAMES libcudacxx_exclusive_scan_replay libcudacxx_exclusive_scan_faults libcudacxx_exclusive_scan_installed NEEDS CUDA_EMULATOR_LIBCUDACXX)
set(libcudacxx_exclusive_scan_check python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_replay.py")
add_test(NAME libcudacxx_exclusive_scan_replay COMMAND ${libcudacxx_exclusive_scan_check} replay "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_exclusive_scan" scan.cu "${CMAKE_CXX_COMPILER}" 1 "$<TARGET_FILE:cuda_emulator_sim>" "${CUDA_EMULATOR_LIBCUDACXX}")
add_test(NAME libcudacxx_exclusive_scan_faults COMMAND ${libcudacxx_exclusive_scan_check} faults "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_exclusive_scan" scan.cu "${CMAKE_CXX_COMPILER}" 1 "$<TARGET_FILE:cuda_emulator_sim>" "${CUDA_EMULATOR_LIBCUDACXX}" FAULT_INCLUSIVE FAULT_INIT FAULT_STALE)
add_test(NAME libcudacxx_exclusive_scan_installed COMMAND ${libcudacxx_exclusive_scan_check} installed "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_exclusive_scan" scan.cu "${CMAKE_CXX_COMPILER}" 1 "${CMAKE_BINARY_DIR}" "$<CONFIG>" "${CUDA_EMULATOR_LIBCUDACXX}")
set_tests_properties(libcudacxx_exclusive_scan_replay libcudacxx_exclusive_scan_faults libcudacxx_exclusive_scan_installed PROPERTIES TIMEOUT 300 PROCESSORS 2)
