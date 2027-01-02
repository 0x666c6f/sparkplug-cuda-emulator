fixture_tests(NAMES dsmem_ptx_high_bits dsmem_ptx_high_bits_control dsmem_ptx_high_bits_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_executable(dsmem_ptx_high_bits tests/dsmem_ptx_high_bits/check.cpp)
target_link_libraries(dsmem_ptx_high_bits PRIVATE cuda_emulator::cuda_emulator)
add_test(NAME dsmem_ptx_high_bits COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/dsmem_ptx_high_bits/check.py" "$<TARGET_FILE:dsmem_ptx_high_bits>")
add_test(NAME dsmem_ptx_high_bits_control COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/dsmem_ptx_high_bits/check.py" --control "$<TARGET_FILE:dsmem_ptx_high_bits>")
add_test(NAME dsmem_ptx_high_bits_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/dsmem_ptx_high_bits/check.py" --installed "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(dsmem_ptx_high_bits dsmem_ptx_high_bits_control dsmem_ptx_high_bits_installed
  PROPERTIES LABELS standalone_fixture TIMEOUT 300)
set_tests_properties(dsmem_ptx_high_bits_installed PROPERTIES RUN_SERIAL TRUE)
