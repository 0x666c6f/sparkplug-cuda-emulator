cmake_minimum_required(VERSION 3.16)
project(hw_emu_runner LANGUAGES CXX)

find_package(cuda_emulator 0.2 REQUIRED)
add_executable(emu_runner emu_runner.cpp)
target_include_directories(emu_runner PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../examples/quickstart")
target_link_libraries(emu_runner PRIVATE cuda_emulator::cuda_emulator)
