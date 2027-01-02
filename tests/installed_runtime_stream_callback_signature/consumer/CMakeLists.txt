cmake_minimum_required(VERSION 3.20)
project(installed_runtime_stream_callback_signature LANGUAGES CXX)

# Use only the relocated package, never a source-tree or system package.
find_package(cuda_emulator 0.2 CONFIG REQUIRED
  NO_CMAKE_ENVIRONMENT_PATH NO_SYSTEM_ENVIRONMENT_PATH NO_CMAKE_SYSTEM_PATH
  NO_CMAKE_PACKAGE_REGISTRY NO_CMAKE_SYSTEM_PACKAGE_REGISTRY)

# An object library deliberately has no link step and no Runtime calls.
add_library(signature OBJECT signature.cpp)
target_link_libraries(signature PRIVATE cuda_emulator::cuda_emulator)
target_compile_features(signature PRIVATE cxx_std_17)
target_compile_options(signature PRIVATE -Wall -Wextra -Werror -pedantic)
