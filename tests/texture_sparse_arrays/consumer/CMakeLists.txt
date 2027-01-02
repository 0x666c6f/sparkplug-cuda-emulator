cmake_minimum_required(VERSION 3.18)
project(texture_sparse_arrays_installed LANGUAGES CXX)

find_package(cuda_emulator REQUIRED)

add_executable(sparse_arrays_replay ../replay.cpp)
target_compile_features(sparse_arrays_replay PRIVATE cxx_std_17)
target_link_libraries(sparse_arrays_replay PRIVATE cuda_emulator::cuda_emulator)
