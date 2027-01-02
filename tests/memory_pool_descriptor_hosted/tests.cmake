# The layout of the memory pool descriptors against numbers recorded with CUDA 13.5, which is not needed here.
fixture_tests(NAMES memory_pool_descriptor_package memory_pool_descriptor_faults NEEDS CUDA_EMULATOR_FIXTURES)
add_test(NAME memory_pool_descriptor_package COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/memory_pool_descriptor_hosted/check.py" package "${CMAKE_CXX_COMPILER}")
add_test(NAME memory_pool_descriptor_faults COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/memory_pool_descriptor_hosted/check.py" faults "${CMAKE_CXX_COMPILER}")
set_tests_properties(memory_pool_descriptor_package PROPERTIES LABELS standalone_fixture TIMEOUT 300 PROCESSORS 4)
set_tests_properties(memory_pool_descriptor_faults PROPERTIES LABELS standalone_fixture TIMEOUT 120)
