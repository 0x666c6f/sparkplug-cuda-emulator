# SPDX-License-Identifier: Apache-2.0
set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/fixture.cu" PROPERTIES LANGUAGE CXX COMPILE_FLAGS "-x c++")
add_executable(cg_grid_cluster_queries "${CMAKE_CURRENT_LIST_DIR}/fixture.cu")
target_compile_definitions(cg_grid_cluster_queries PRIVATE CUDA_EMU_ENABLE_CLUSTER)
target_link_libraries(cg_grid_cluster_queries PRIVATE cuda_emulator::cuda_emulator)
add_test(NAME cg_grid_cluster_queries_gb10 COMMAND python3 -IB
  "${CMAKE_CURRENT_LIST_DIR}/check.py" "$<TARGET_FILE:cg_grid_cluster_queries>"
  "${CMAKE_CURRENT_LIST_DIR}/gb10.bin")
set_tests_properties(cg_grid_cluster_queries_gb10 PROPERTIES TIMEOUT 90)
