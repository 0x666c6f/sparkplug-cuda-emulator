fixture_tests(NAMES fp16_bf16_types_exist fp16_bf16_types_exist_installed)
add_executable(fp16_bf16_types_exist tests/fp16_bf16_types_exist/probe.cpp)
target_compile_options(fp16_bf16_types_exist PRIVATE -Wall -Wextra -Werror)
target_link_libraries(fp16_bf16_types_exist PRIVATE cuda_emulator::cuda_emulator)
add_test(NAME fp16_bf16_types_exist COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp16_bf16_types_exist/check.py" "$<TARGET_FILE:fp16_bf16_types_exist>")
add_test(NAME fp16_bf16_types_exist_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp16_bf16_types_exist/installed.py" "${CMAKE_CXX_COMPILER}"
  "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
set_tests_properties(fp16_bf16_types_exist PROPERTIES TIMEOUT 60)
set_tests_properties(fp16_bf16_types_exist_installed PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)
