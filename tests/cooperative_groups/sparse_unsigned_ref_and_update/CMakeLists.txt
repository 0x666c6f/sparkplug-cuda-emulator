# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.16)
project(sparse_unsigned_ref_and_update_acceptance LANGUAGES CXX)

find_package(cuda_emulator 0.2 CONFIG REQUIRED)
set(CUDA_EMULATOR_LIBCUDACXX "" CACHE PATH "libcu++ include directory, such as include/cccl of a CUDA toolkit")
if(NOT CUDA_EMULATOR_LIBCUDACXX)
  message(FATAL_ERROR "the fixture includes <cuda/atomic>: set CUDA_EMULATOR_LIBCUDACXX to a libcu++ include directory")
endif()
enable_testing()
include(replay.cmake)
