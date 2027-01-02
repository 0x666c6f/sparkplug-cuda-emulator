# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.16)
project(installed_cg_multiwarp_tiles LANGUAGES CXX)

find_package(cuda_emulator 0.2 CONFIG REQUIRED)
include(CTest)
if(BUILD_TESTING)
  add_executable(cg_multiwarp_tiles metadata.cpp)
  target_link_libraries(cg_multiwarp_tiles PRIVATE cuda_emulator::cuda_emulator)
  add_test(NAME cg_multiwarp_tile_metadata COMMAND python3 -IB
    "${CMAKE_CURRENT_SOURCE_DIR}/check.py" "$<TARGET_FILE:cg_multiwarp_tiles>")
  set_tests_properties(cg_multiwarp_tile_metadata PROPERTIES TIMEOUT 90)
endif()
