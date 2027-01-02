# The Driver's JIT options and the two functions that take them, against a record of CUDA 13.5, which is not needed here
fixture_tests(NAMES driver_jit_option_package driver_jit_option_faults)
add_test(NAME driver_jit_option_package COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/driver_jit_option_hosted/check.py" package gcc "${CMAKE_CXX_COMPILER}")
add_test(NAME driver_jit_option_faults COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/driver_jit_option_hosted/check.py" faults gcc "${CMAKE_CXX_COMPILER}")
set_tests_properties(driver_jit_option_package PROPERTIES TIMEOUT 300)
set_tests_properties(driver_jit_option_faults PROPERTIES TIMEOUT 120)
