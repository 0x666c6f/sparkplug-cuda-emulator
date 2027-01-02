fixture_tests(NAMES nanf_tags nanf_tags_installed NEEDS CUDA_EMULATOR_FIXTURES)
# It builds its own programs with g++, as Debug and Release, four at a time, so CTest counts each of the two as four tests.
add_test(NAME nanf_tags COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/nanf_tags/check.py")
add_test(NAME nanf_tags_installed COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/nanf_tags/installed.sh" "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(nanf_tags nanf_tags_installed PROPERTIES LABELS standalone_fixture TIMEOUT 180 PROCESSORS 4)
