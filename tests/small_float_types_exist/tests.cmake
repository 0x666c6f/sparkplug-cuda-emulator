fixture_tests(NAMES small_float_types_exist small_float_types_exist_installed)
add_executable(small_float_types_exist tests/small_float_types_exist/probe.cpp)
target_compile_options(small_float_types_exist PRIVATE -Wall -Wextra -Werror)
target_link_libraries(small_float_types_exist PRIVATE cuda_emulator::cuda_emulator)
add_test(NAME small_float_types_exist COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/small_float_types_exist/check.py" "$<TARGET_FILE:small_float_types_exist>")
add_test(NAME small_float_types_exist_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/small_float_types_exist/installed.py" "${CMAKE_CXX_COMPILER}"
  "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "${package_include}" "$<CONFIG>")
set_tests_properties(small_float_types_exist PROPERTIES TIMEOUT 60)
set_tests_properties(small_float_types_exist_installed PROPERTIES TIMEOUT 180 RUN_SERIAL TRUE)
