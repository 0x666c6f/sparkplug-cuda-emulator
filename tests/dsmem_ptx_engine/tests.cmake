fixture_tests(NAMES dsmem_ptx_engine dsmem_ptx_engine_control dsmem_ptx_engine_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_executable(dsmem_ptx_engine tests/dsmem_ptx_engine/check.cpp)
target_link_libraries(dsmem_ptx_engine PRIVATE cuda_emulator::cuda_emulator)
add_test(NAME dsmem_ptx_engine COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/dsmem_ptx_engine/check.py" "$<TARGET_FILE:dsmem_ptx_engine>")
add_test(NAME dsmem_ptx_engine_control COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/dsmem_ptx_engine/check.py" --control "$<TARGET_FILE:dsmem_ptx_engine>")
add_test(NAME dsmem_ptx_engine_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/dsmem_ptx_engine/check.py" --installed "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(dsmem_ptx_engine dsmem_ptx_engine_control dsmem_ptx_engine_installed
  PROPERTIES LABELS standalone_fixture TIMEOUT 300)
set_tests_properties(dsmem_ptx_engine_installed PROPERTIES RUN_SERIAL TRUE)
