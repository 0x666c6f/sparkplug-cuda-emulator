cmake_minimum_required(VERSION 3.18)
project(texture_level_channel_installed LANGUAGES CXX)

find_package(cuda_emulator REQUIRED)

add_executable(level_channel_replay ../replay.cpp)
target_compile_features(level_channel_replay PRIVATE cxx_std_17)
target_link_libraries(level_channel_replay PRIVATE cuda_emulator::cuda_emulator)
