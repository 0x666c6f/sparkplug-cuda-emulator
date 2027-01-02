fixture_tests(NAMES long_double_class long_double_class_installed NEEDS CUDA_EMULATOR_FIXTURES)
# It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
add_test(NAME long_double_class COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/long_double_class/check.py")
add_test(NAME long_double_class_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/long_double_class/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(long_double_class long_double_class_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180 PROCESSORS 4)
