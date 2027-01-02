# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.16)
project(installed_cg_collectives_replays LANGUAGES CXX)

find_package(cuda_emulator 0.2 CONFIG REQUIRED)
include(CTest)
if(BUILD_TESTING)
  include(replay.cmake)
endif()
