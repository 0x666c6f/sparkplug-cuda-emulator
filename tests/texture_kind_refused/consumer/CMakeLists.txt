cmake_minimum_required(VERSION 3.18)
project(texture_kind_refused_installed LANGUAGES CXX)

find_package(cuda_emulator REQUIRED)

add_executable(kind_refused_replay ../replay.cpp)
target_compile_features(kind_refused_replay PRIVATE cxx_std_17)
target_link_libraries(kind_refused_replay PRIVATE cuda_emulator::cuda_emulator)
