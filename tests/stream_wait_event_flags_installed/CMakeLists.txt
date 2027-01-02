cmake_minimum_required(VERSION 3.18)
project(installed_stream_wait_event_flags LANGUAGES CXX)
find_package(cuda_emulator CONFIG REQUIRED PATHS "${cuda_emulator_ROOT}" NO_DEFAULT_PATH)

file(READ "${CMAKE_CURRENT_SOURCE_DIR}/replay.cpp" replay_source)
string(REPLACE "cudaStreamWaitEvent(stream, event, 99u)"
               "cudaStreamWaitEvent(stream, event, cudaEventWaitDefault)"
               control_source "${replay_source}")
if(control_source STREQUAL replay_source)
  message(FATAL_ERROR "Could not substitute default flags at the refusal site")
endif()
set(control "${CMAKE_CURRENT_BINARY_DIR}/control.cpp")
file(CONFIGURE OUTPUT "${control}" CONTENT "${control_source}" @ONLY)

foreach(mode IN ITEMS legacy per-thread)
  add_executable(${mode} replay.cpp)
  add_executable(control-${mode} "${control}")
  foreach(target IN ITEMS ${mode} control-${mode})
    target_compile_features(${target} PRIVATE cxx_std_17)
    target_link_libraries(${target} PRIVATE cuda_emulator::sim)
  endforeach()
endforeach()
target_compile_definitions(per-thread PRIVATE CUDA_API_PER_THREAD_DEFAULT_STREAM)
target_compile_definitions(control-per-thread PRIVATE CUDA_API_PER_THREAD_DEFAULT_STREAM)
