fixture_tests(NAMES inline_ptx_prefetch_l1 inline_ptx_prefetch_l2 inline_ptx_prefetch_l2_evict_last inline_ptx_prefetch_l2_evict_normal inline_ptx_prefetch_l1_32b_valid_addr inline_ptx_prefetch_u_l1 inline_ptx_prefetch_local_l1 inline_ptx_prefetch_local_l2)
add_test(NAME inline_ptx_prefetch_l1 COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_prefetch_generic/check.py" 0
  "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
add_test(NAME inline_ptx_prefetch_l2 COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_prefetch_generic/check.py" 1
  "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
add_test(NAME inline_ptx_prefetch_l2_evict_last COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_prefetch_generic/check.py" 2
  "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
add_test(NAME inline_ptx_prefetch_l2_evict_normal COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_prefetch_generic/check.py" 3
  "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
add_test(NAME inline_ptx_prefetch_l1_32b_valid_addr COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_prefetch_generic/check.py" 4
  "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
add_test(NAME inline_ptx_prefetch_u_l1 COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_prefetch_generic/check.py" 5
  "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
add_test(NAME inline_ptx_prefetch_local_l1 COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_prefetch_generic/check.py" 6
  "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
add_test(NAME inline_ptx_prefetch_local_l2 COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_prefetch_generic/check.py" 7
  "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
set_tests_properties(inline_ptx_prefetch_l1 inline_ptx_prefetch_l2 inline_ptx_prefetch_l2_evict_last inline_ptx_prefetch_l2_evict_normal inline_ptx_prefetch_l1_32b_valid_addr inline_ptx_prefetch_u_l1 inline_ptx_prefetch_local_l1 inline_ptx_prefetch_local_l2 PROPERTIES TIMEOUT 600)
