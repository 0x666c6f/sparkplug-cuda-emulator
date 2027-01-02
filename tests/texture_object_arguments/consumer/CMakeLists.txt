cmake_minimum_required(VERSION 3.18)
project(texture_object_arguments_installed LANGUAGES CXX)

find_package(cuda_emulator REQUIRED)

add_executable(object_arguments_replay ../replay.cpp)
target_compile_features(object_arguments_replay PRIVATE cxx_std_17)
target_link_libraries(object_arguments_replay PRIVATE cuda_emulator::cuda_emulator)
