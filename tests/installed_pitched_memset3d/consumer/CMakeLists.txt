cmake_minimum_required(VERSION 3.16)
project(installed_pitched_memset3d_consumer LANGUAGES CXX)

find_package(cuda_emulator 0.2 CONFIG REQUIRED
  PATHS "${CMAKE_PREFIX_PATH}" NO_DEFAULT_PATH
  NO_CMAKE_ENVIRONMENT_PATH NO_SYSTEM_ENVIRONMENT_PATH NO_CMAKE_SYSTEM_PATH
  NO_CMAKE_PACKAGE_REGISTRY NO_CMAKE_SYSTEM_PACKAGE_REGISTRY)
add_executable(consumer main.cpp)
target_link_libraries(consumer PRIVATE cuda_emulator::cuda_emulator)
target_compile_features(consumer PRIVATE cxx_std_17)
target_compile_options(consumer PRIVATE -Wall -Wextra -Werror -pedantic)
