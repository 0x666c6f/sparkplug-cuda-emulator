fixture_tests(NAMES cache_hint_loads cache_hint_loads_faults)
add_test(NAME cache_hint_loads COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/cache_hint_loads/check.py" replay
  "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
add_test(NAME cache_hint_loads_faults COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/cache_hint_loads/check.py" faults
  "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
set_tests_properties(cache_hint_loads PROPERTIES TIMEOUT 240)
set_tests_properties(cache_hint_loads_faults PROPERTIES TIMEOUT 600 PROCESSORS 2)
