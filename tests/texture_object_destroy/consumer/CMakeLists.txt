cmake_minimum_required(VERSION 3.18)
project(texture_object_destroy_installed LANGUAGES CXX)

find_package(cuda_emulator REQUIRED)

add_executable(object_destroy_replay ../replay.cpp)
target_compile_features(object_destroy_replay PRIVATE cxx_std_17)
target_link_libraries(object_destroy_replay PRIVATE cuda_emulator::cuda_emulator)
