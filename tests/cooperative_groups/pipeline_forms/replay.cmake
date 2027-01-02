# SPDX-License-Identifier: Apache-2.0
set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/fixture.cu" PROPERTIES LANGUAGE CXX COMPILE_FLAGS "-x c++")
add_executable(cg_pipeline_forms "${CMAKE_CURRENT_LIST_DIR}/fixture.cu")
target_link_libraries(cg_pipeline_forms PRIVATE cuda_emulator::cuda_emulator)
add_test(NAME cg_pipeline_forms_gb10 COMMAND python3 -IB
  "${CMAKE_CURRENT_LIST_DIR}/check.py" "$<TARGET_FILE:cg_pipeline_forms>"
  "${CMAKE_CURRENT_LIST_DIR}/gb10.bin")
set_tests_properties(cg_pipeline_forms_gb10 PROPERTIES TIMEOUT 90)
