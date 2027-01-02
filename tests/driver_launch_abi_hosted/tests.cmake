# The layout of the Driver's launch types against numbers recorded with CUDA 13.5, which is not needed here
fixture_tests(NAMES driver_launch_abi_package driver_launch_abi_faults)
add_test(NAME driver_launch_abi_package COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/driver_launch_abi_hosted/check.py" package gcc "${CMAKE_CXX_COMPILER}")
add_test(NAME driver_launch_abi_faults COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/driver_launch_abi_hosted/check.py" faults gcc "${CMAKE_CXX_COMPILER}")
set_tests_properties(driver_launch_abi_package PROPERTIES TIMEOUT 300)
set_tests_properties(driver_launch_abi_faults PROPERTIES TIMEOUT 120)
