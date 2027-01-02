cmake_minimum_required(VERSION 3.18)
project(texture_kind_unorm_installed LANGUAGES CXX)

find_package(cuda_emulator REQUIRED)

add_executable(kind_unorm_replay ../replay.cpp)
target_compile_features(kind_unorm_replay PRIVATE cxx_std_17)
target_link_libraries(kind_unorm_replay PRIVATE cuda_emulator::cuda_emulator)
