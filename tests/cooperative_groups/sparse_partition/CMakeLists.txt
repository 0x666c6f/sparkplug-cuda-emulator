# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.16)
project(installed_cg_sparse_partition LANGUAGES CXX)

find_package(cuda_emulator 0.2 CONFIG REQUIRED)
include(CTest)
if(BUILD_TESTING)
  add_executable(cg_sparse_partition fixture.cpp)
  target_link_libraries(cg_sparse_partition PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME cg_sparse_partition COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/check.py" "$<TARGET_FILE:cg_sparse_partition>")
  set_tests_properties(cg_sparse_partition PROPERTIES TIMEOUT 90)
endif()
