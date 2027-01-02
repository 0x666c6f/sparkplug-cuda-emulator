fixture_tests(NAMES inline_ptx_atom_float_orders inline_ptx_atom_float_orders_faults)
add_test(NAME inline_ptx_atom_float_orders COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_atom_float_orders/check.py" replay
  "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
add_test(NAME inline_ptx_atom_float_orders_faults COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_atom_float_orders/check.py" faults
  "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
set_tests_properties(inline_ptx_atom_float_orders PROPERTIES TIMEOUT 600)
set_tests_properties(inline_ptx_atom_float_orders_faults PROPERTIES TIMEOUT 900 PROCESSORS 2)
