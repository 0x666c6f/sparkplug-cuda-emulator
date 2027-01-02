cmake_minimum_required(VERSION 3.18)
project(texture_resource_give_back_installed LANGUAGES CXX)

find_package(cuda_emulator REQUIRED)

add_executable(resource_give_back_replay ../replay.cpp)
target_compile_features(resource_give_back_replay PRIVATE cxx_std_17)
target_link_libraries(resource_give_back_replay PRIVATE cuda_emulator::cuda_emulator)
