cmake_minimum_required(VERSION 3.18)
project(texture_desc_mipmap_installed LANGUAGES CXX)

find_package(cuda_emulator REQUIRED)

add_executable(desc_mipmap_replay ../replay.cpp)
target_compile_features(desc_mipmap_replay PRIVATE cxx_std_17)
target_link_libraries(desc_mipmap_replay PRIVATE cuda_emulator::cuda_emulator)
