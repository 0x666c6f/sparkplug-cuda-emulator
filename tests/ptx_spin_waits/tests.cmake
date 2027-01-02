fixture_tests(NAMES inline_ptx_spin_waits inline_ptx_spin_waits_never inline_ptx_spin_waits_faults)
add_test(NAME inline_ptx_spin_waits COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_spin_waits/check.py" replay
  "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
add_test(NAME inline_ptx_spin_waits_never COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_spin_waits/check.py" never
  "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
add_test(NAME inline_ptx_spin_waits_faults COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_spin_waits/check.py" faults
  "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
set_tests_properties(inline_ptx_spin_waits inline_ptx_spin_waits_never PROPERTIES TIMEOUT 300)
# eight runs that do not end, each until it has had 5 s of a processor
set_tests_properties(inline_ptx_spin_waits_faults PROPERTIES TIMEOUT 600)
