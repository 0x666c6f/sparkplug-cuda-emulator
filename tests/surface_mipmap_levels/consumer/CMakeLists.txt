cmake_minimum_required(VERSION 3.16)
project(surface_mipmap_levels_consumer LANGUAGES CXX)

find_package(cuda_emulator REQUIRED CONFIG PATHS "${CMAKE_PREFIX_PATH}" NO_DEFAULT_PATH)
add_executable(surface_mipmap_levels_consumer consumer.cpp)
target_link_libraries(surface_mipmap_levels_consumer PRIVATE cuda_emulator::cuda_emulator)
target_compile_features(surface_mipmap_levels_consumer PRIVATE cxx_std_17)
