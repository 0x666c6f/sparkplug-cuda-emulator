cmake_minimum_required(VERSION 3.18)
project(texture_tex2dgather_resident_installed LANGUAGES CXX)

find_package(cuda_emulator REQUIRED)

add_executable(tex2dgather_resident_replay ../replay.cpp)
target_compile_features(tex2dgather_resident_replay PRIVATE cxx_std_17)
target_link_libraries(tex2dgather_resident_replay PRIVATE cuda_emulator::cuda_emulator)
