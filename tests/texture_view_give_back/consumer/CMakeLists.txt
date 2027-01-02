cmake_minimum_required(VERSION 3.18)
project(texture_view_give_back_installed LANGUAGES CXX)

find_package(cuda_emulator REQUIRED)

add_executable(view_give_back_replay ../replay.cpp)
target_compile_features(view_give_back_replay PRIVATE cxx_std_17)
target_link_libraries(view_give_back_replay PRIVATE cuda_emulator::cuda_emulator)
