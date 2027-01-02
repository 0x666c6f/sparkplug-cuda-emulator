# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.16)
project(runtime_shared_mem_config LANGUAGES CXX)
find_package(cuda_emulator CONFIG REQUIRED)
enable_testing()

add_executable(shared_mem_legacy readback.cpp)
target_link_libraries(shared_mem_legacy PRIVATE cuda_emulator::cuda_emulator)
add_executable(shared_mem_per_thread readback.cpp)
target_compile_definitions(shared_mem_per_thread PRIVATE CUDA_API_PER_THREAD_DEFAULT_STREAM=1)
target_link_libraries(shared_mem_per_thread PRIVATE cuda_emulator::cuda_emulator)

add_test(NAME runtime_shared_mem_config_legacy_installed
  COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/check.py" "$<TARGET_FILE:shared_mem_legacy>")
add_test(NAME runtime_shared_mem_config_per_thread_installed
  COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/check.py" "$<TARGET_FILE:shared_mem_per_thread>")
