# SPDX-License-Identifier: Apache-2.0
set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/fixture.cu" PROPERTIES LANGUAGE CXX COMPILE_FLAGS "-x c++")
add_executable(cg_sparse_unsigned_ref_xor_update "${CMAKE_CURRENT_LIST_DIR}/fixture.cu")
target_link_libraries(cg_sparse_unsigned_ref_xor_update PRIVATE cuda_emulator::cuda_emulator)
target_compile_definitions(cg_sparse_unsigned_ref_xor_update PRIVATE CCCL_DISABLE_FP16_SUPPORT)
target_include_directories(cg_sparse_unsigned_ref_xor_update SYSTEM PRIVATE "${CUDA_EMULATOR_LIBCUDACXX}")
add_test(NAME cg_sparse_unsigned_ref_xor_update_gb10 COMMAND python3 -IB
  "${CMAKE_CURRENT_LIST_DIR}/check.py" "$<TARGET_FILE:cg_sparse_unsigned_ref_xor_update>"
  "${CMAKE_CURRENT_LIST_DIR}/gb10.bin"
  "${CMAKE_CURRENT_LIST_DIR}/gb10-control.bin")
set_tests_properties(cg_sparse_unsigned_ref_xor_update_gb10 PROPERTIES TIMEOUT 90)
