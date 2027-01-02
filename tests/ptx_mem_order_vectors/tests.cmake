fixture_tests(NAMES inline_ptx_mem_order_vectors inline_ptx_mem_order_vectors_faults)
add_test(NAME inline_ptx_mem_order_vectors COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_mem_order_vectors/check.py" replay
  "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
add_test(NAME inline_ptx_mem_order_vectors_faults COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_mem_order_vectors/check.py" faults
  "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
set_tests_properties(inline_ptx_mem_order_vectors PROPERTIES TIMEOUT 600)
set_tests_properties(inline_ptx_mem_order_vectors_faults PROPERTIES TIMEOUT 900 PROCESSORS 2)
