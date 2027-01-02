fixture_tests(NAMES installed_pitched_memset3d NEEDS CUDA_EMULATOR_FIXTURES)
# It builds and installs the library itself, in a new folder that must not be inside the source tree, where a build folder can be.
add_test(NAME installed_pitched_memset3d COMMAND bash -c
  "work=$(mktemp -d) && trap 'rm -rf \"$work\"' EXIT && python3 -IB \"$0\" \"$work/run\""
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/installed_pitched_memset3d/check.py")
set_tests_properties(installed_pitched_memset3d PROPERTIES LABELS standalone_fixture TIMEOUT 300 PROCESSORS 2)
