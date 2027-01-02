# SPDX-License-Identifier: Apache-2.0
set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/fixture.cu" PROPERTIES LANGUAGE CXX COMPILE_FLAGS "-x c++")
add_executable(cg_bf16_scan "${CMAKE_CURRENT_LIST_DIR}/fixture.cu")
target_link_libraries(cg_bf16_scan PRIVATE cuda_emulator::cuda_emulator)
add_test(NAME cg_bf16_scan_gb10 COMMAND python3 -IB
  "${CMAKE_CURRENT_LIST_DIR}/check.py" "$<TARGET_FILE:cg_bf16_scan>")
set_tests_properties(cg_bf16_scan_gb10 PROPERTIES TIMEOUT 90)
