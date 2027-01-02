fixture_tests(NAMES norm4d_fp64 norm4d_fp64_installed NEEDS CUDA_EMULATOR_FIXTURES)
# It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
add_test(NAME norm4d_fp64 COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/norm4d_fp64/check.py")
add_test(NAME norm4d_fp64_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/norm4d_fp64/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(norm4d_fp64 norm4d_fp64_installed PROPERTIES LABELS standalone_fixture TIMEOUT 300 PROCESSORS 4)
