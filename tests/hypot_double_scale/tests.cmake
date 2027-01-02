fixture_tests(NAMES hypot_double_scale hypot_double_scale_installed NEEDS CUDA_EMULATOR_FIXTURES)
# It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
add_test(NAME hypot_double_scale COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/hypot_double_scale/check.py")
add_test(NAME hypot_double_scale_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/hypot_double_scale/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(hypot_double_scale hypot_double_scale_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180 PROCESSORS 4)
