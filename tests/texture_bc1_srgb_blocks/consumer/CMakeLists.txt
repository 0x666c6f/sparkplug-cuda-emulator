cmake_minimum_required(VERSION 3.18)
project(texture_bc1_srgb_blocks_installed LANGUAGES CXX)

find_package(cuda_emulator REQUIRED)

add_executable(bc1_srgb_blocks_replay ../replay.cpp)
target_compile_features(bc1_srgb_blocks_replay PRIVATE cxx_std_17)
target_link_libraries(bc1_srgb_blocks_replay PRIVATE cuda_emulator::cuda_emulator)
