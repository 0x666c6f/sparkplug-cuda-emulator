fixture_tests(NAMES nan_tags nan_tags_installed NEEDS CUDA_EMULATOR_FIXTURES)
# It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
add_test(NAME nan_tags COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/nan_tags/check.py")
add_test(NAME nan_tags_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/nan_tags/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(nan_tags nan_tags_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180 PROCESSORS 4)
