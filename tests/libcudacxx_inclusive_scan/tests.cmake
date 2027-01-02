# Needs libcu++ in CUDA_EMULATOR_LIBCUDACXX: a toolkit's include/cccl, or, with CUDA_EMULATOR_FIXTURES, the archive in tests/cccl_headers, as in hosted CI.
fixture_tests(NAMES libcudacxx_inclusive_scan_replay libcudacxx_inclusive_scan_faults libcudacxx_inclusive_scan_installed NEEDS CUDA_EMULATOR_LIBCUDACXX)
set(libcudacxx_inclusive_scan_check python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_replay.py")
add_test(NAME libcudacxx_inclusive_scan_replay COMMAND ${libcudacxx_inclusive_scan_check} replay "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_inclusive_scan" scan.cu "${CMAKE_CXX_COMPILER}" 1 "$<TARGET_FILE:cuda_emulator_sim>" "${CUDA_EMULATOR_LIBCUDACXX}")
add_test(NAME libcudacxx_inclusive_scan_faults COMMAND ${libcudacxx_inclusive_scan_check} faults "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_inclusive_scan" scan.cu "${CMAKE_CXX_COMPILER}" 1 "$<TARGET_FILE:cuda_emulator_sim>" "${CUDA_EMULATOR_LIBCUDACXX}" FAULT_INIT FAULT_NARROW)
add_test(NAME libcudacxx_inclusive_scan_installed COMMAND ${libcudacxx_inclusive_scan_check} installed "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_inclusive_scan" scan.cu "${CMAKE_CXX_COMPILER}" 1 "${CMAKE_BINARY_DIR}" "$<CONFIG>" "${CUDA_EMULATOR_LIBCUDACXX}")
set_tests_properties(libcudacxx_inclusive_scan_replay libcudacxx_inclusive_scan_faults libcudacxx_inclusive_scan_installed PROPERTIES TIMEOUT 300 PROCESSORS 2)
