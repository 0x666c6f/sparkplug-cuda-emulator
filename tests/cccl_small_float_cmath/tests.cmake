# Needs libcu++ in CUDA_EMULATOR_LIBCUDACXX: a toolkit's include/cccl, or, with CUDA_EMULATOR_FIXTURES, the archive in tests/cccl_headers, as in hosted CI.
fixture_tests(NAMES cccl_small_float_cmath_replay cccl_small_float_cmath_faults cccl_small_float_cmath_installed NEEDS CUDA_EMULATOR_LIBCUDACXX)
set(cccl_small_float_cmath_check python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_replay.py")
add_test(NAME cccl_small_float_cmath_replay COMMAND ${cccl_small_float_cmath_check} replay "${CMAKE_CURRENT_SOURCE_DIR}/tests/cccl_small_float_cmath" small_float_cmath.cu "${CMAKE_CXX_COMPILER}" 1 "$<TARGET_FILE:cuda_emulator_sim>" "${CUDA_EMULATOR_LIBCUDACXX}")
add_test(NAME cccl_small_float_cmath_faults COMMAND ${cccl_small_float_cmath_check} faults "${CMAKE_CURRENT_SOURCE_DIR}/tests/cccl_small_float_cmath" small_float_cmath.cu "${CMAKE_CXX_COMPILER}" 1 "$<TARGET_FILE:cuda_emulator_sim>" "${CUDA_EMULATOR_LIBCUDACXX}" FAULT_NOSIGN)
add_test(NAME cccl_small_float_cmath_installed COMMAND ${cccl_small_float_cmath_check} installed "${CMAKE_CURRENT_SOURCE_DIR}/tests/cccl_small_float_cmath" small_float_cmath.cu "${CMAKE_CXX_COMPILER}" 1 "${CMAKE_BINARY_DIR}" "$<CONFIG>" "${CUDA_EMULATOR_LIBCUDACXX}")
set_tests_properties(cccl_small_float_cmath_replay cccl_small_float_cmath_faults cccl_small_float_cmath_installed PROPERTIES TIMEOUT 300 PROCESSORS 2)
