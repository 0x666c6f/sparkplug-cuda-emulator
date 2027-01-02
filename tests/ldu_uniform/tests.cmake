fixture_tests(NAMES ldu_uniform ldu_uniform_stops ldu_uniform_faults)
add_test(NAME ldu_uniform COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ldu_uniform/check.py" replay
  "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
add_test(NAME ldu_uniform_stops COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ldu_uniform/check.py" stops
  "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
add_test(NAME ldu_uniform_faults COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ldu_uniform/check.py" faults
  "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
set_tests_properties(ldu_uniform ldu_uniform_stops PROPERTIES TIMEOUT 300)
set_tests_properties(ldu_uniform_faults PROPERTIES TIMEOUT 900 PROCESSORS 2)
