cmake_minimum_required(VERSION 3.18)
project(texture_tex2dlayered_modes_installed LANGUAGES CXX)

find_package(cuda_emulator REQUIRED)

add_executable(tex2dlayered_modes_replay ../replay.cpp)
target_compile_features(tex2dlayered_modes_replay PRIVATE cxx_std_17)
target_link_libraries(tex2dlayered_modes_replay PRIVATE cuda_emulator::cuda_emulator)
