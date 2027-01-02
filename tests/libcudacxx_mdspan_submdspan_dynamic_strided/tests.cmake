fixture_tests(
  NAMES
    libcudacxx_mdspan_submdspan_dynamic_strided_replay
    libcudacxx_mdspan_submdspan_dynamic_strided_wrong_step
    libcudacxx_mdspan_submdspan_dynamic_strided_wrong_offset
    libcudacxx_mdspan_submdspan_dynamic_strided_wrong_signatures
    libcudacxx_mdspan_submdspan_dynamic_strided_installed
  NEEDS CUDA_EMULATOR_LIBCUDACXX)

set(_dir "${CMAKE_CURRENT_SOURCE_DIR}/tests/libcudacxx_mdspan_submdspan_dynamic_strided")
set(_check python3 -IB "${_dir}/check.py")

foreach(_target
    libcudacxx_mdspan_submdspan_dynamic_strided
    libcudacxx_mdspan_submdspan_dynamic_strided_wrong_step
    libcudacxx_mdspan_submdspan_dynamic_strided_wrong_offset)
  add_executable(${_target} "${_dir}/check.cpp")
  target_link_libraries(${_target} PRIVATE cuda_emulator::cuda_emulator)
  set_target_properties(${_target} PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
  target_compile_definitions(${_target} PRIVATE CCCL_DISABLE_FP16_SUPPORT CUDA_EMU_ENABLE_VECTORS)
  target_include_directories(${_target} SYSTEM PRIVATE "${CUDA_EMULATOR_LIBCUDACXX}")
endforeach()
target_compile_definitions(libcudacxx_mdspan_submdspan_dynamic_strided_wrong_step PRIVATE FAULT_WRONG_STEP)
target_compile_definitions(libcudacxx_mdspan_submdspan_dynamic_strided_wrong_offset PRIVATE FAULT_WRONG_OFFSET)

add_test(NAME libcudacxx_mdspan_submdspan_dynamic_strided_replay
  COMMAND ${_check} "$<TARGET_FILE:libcudacxx_mdspan_submdspan_dynamic_strided>")
add_test(NAME libcudacxx_mdspan_submdspan_dynamic_strided_wrong_step
  COMMAND ${_check} --wrong-step "$<TARGET_FILE:libcudacxx_mdspan_submdspan_dynamic_strided_wrong_step>")
add_test(NAME libcudacxx_mdspan_submdspan_dynamic_strided_wrong_offset
  COMMAND ${_check} --wrong-offset "$<TARGET_FILE:libcudacxx_mdspan_submdspan_dynamic_strided_wrong_offset>")
add_test(NAME libcudacxx_mdspan_submdspan_dynamic_strided_wrong_signatures
  COMMAND ${_check} --wrong-signatures "${CMAKE_CXX_COMPILER}" "${CUDA_EMULATOR_LIBCUDACXX}")
add_test(NAME libcudacxx_mdspan_submdspan_dynamic_strided_installed
  COMMAND ${_check} --installed "${CMAKE_BINARY_DIR}" "${CUDA_EMULATOR_LIBCUDACXX}" "${CMAKE_CXX_COMPILER}")
set_tests_properties(
  libcudacxx_mdspan_submdspan_dynamic_strided_replay
  libcudacxx_mdspan_submdspan_dynamic_strided_wrong_step
  libcudacxx_mdspan_submdspan_dynamic_strided_wrong_offset
  libcudacxx_mdspan_submdspan_dynamic_strided_wrong_signatures
  libcudacxx_mdspan_submdspan_dynamic_strided_installed
  PROPERTIES TIMEOUT 180)
