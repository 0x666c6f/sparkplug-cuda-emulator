# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.16)
project(shuffle_source_refusal LANGUAGES CXX)

find_package(cuda_emulator 0.2 CONFIG REQUIRED)

add_executable(shuffle_source main.cpp)
target_compile_features(shuffle_source PRIVATE cxx_std_17)
target_link_libraries(shuffle_source PRIVATE cuda_emulator::cuda_emulator)

add_executable(ballot_sparse_conversion ballot_main.cpp ballot_int.cpp ballot_default.cpp)
target_compile_features(ballot_sparse_conversion PRIVATE cxx_std_17)
target_link_libraries(ballot_sparse_conversion PRIVATE cuda_emulator::cuda_emulator)
