cmake_minimum_required(VERSION 3.18)
project(texture_level_channels_installed LANGUAGES CXX)

find_package(cuda_emulator REQUIRED)

add_executable(level_channels_replay ../replay.cpp)
target_compile_features(level_channels_replay PRIVATE cxx_std_17)
target_link_libraries(level_channels_replay PRIVATE cuda_emulator::cuda_emulator)
