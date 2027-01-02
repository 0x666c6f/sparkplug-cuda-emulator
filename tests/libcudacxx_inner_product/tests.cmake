# Needs libcu++ in CUDA_EMULATOR_LIBCUDACXX: a toolkit's include/cccl, or, with CUDA_EMULATOR_FIXTURES, the archive in tests/cccl_headers, as in hosted CI.
fixture_tests(NAMES libcudacxx_inner_product_replay libcudacxx_inner_product_faults libcudacxx_inner_product_installed NEEDS CUDA_EMULATOR_LIBCUDACXX)
set(libcudacxx_inner_product_check python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_replay.py")
add_test(NAME libcudacxx_inner_product_replay COMMAND ${libcudacxx_inner_product_check} replay "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_inner_product" product.cu "${CMAKE_CXX_COMPILER}" 1 "$<TARGET_FILE:cuda_emulator_sim>" "${CUDA_EMULATOR_LIBCUDACXX}")
add_test(NAME libcudacxx_inner_product_faults COMMAND ${libcudacxx_inner_product_check} faults "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_inner_product" product.cu "${CMAKE_CXX_COMPILER}" 1 "$<TARGET_FILE:cuda_emulator_sim>" "${CUDA_EMULATOR_LIBCUDACXX}" FAULT_CHANGE FAULT_INIT FAULT_REDUCE)
add_test(NAME libcudacxx_inner_product_installed COMMAND ${libcudacxx_inner_product_check} installed "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_inner_product" product.cu "${CMAKE_CXX_COMPILER}" 1 "${CMAKE_BINARY_DIR}" "$<CONFIG>" "${CUDA_EMULATOR_LIBCUDACXX}")
set_tests_properties(libcudacxx_inner_product_replay libcudacxx_inner_product_faults libcudacxx_inner_product_installed PROPERTIES TIMEOUT 300 PROCESSORS 2)
