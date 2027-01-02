# SPDX-License-Identifier: Apache-2.0
set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/fixture.cu" PROPERTIES LANGUAGE CXX COMPILE_FLAGS "-x c++")
add_executable(cg_scan_update_forms "${CMAKE_CURRENT_LIST_DIR}/fixture.cu")
target_link_libraries(cg_scan_update_forms PRIVATE cuda_emulator::cuda_emulator)
target_compile_definitions(cg_scan_update_forms PRIVATE CCCL_DISABLE_FP16_SUPPORT)
target_include_directories(cg_scan_update_forms SYSTEM PRIVATE "${CUDA_EMULATOR_LIBCUDACXX}")
add_test(NAME cg_scan_update_forms_gb10 COMMAND python3 -IB
  "${CMAKE_CURRENT_LIST_DIR}/check.py" "$<TARGET_FILE:cg_scan_update_forms>"
  "${CMAKE_CURRENT_LIST_DIR}/gb10.bin")
set_tests_properties(cg_scan_update_forms_gb10 PROPERTIES TIMEOUT 90)
