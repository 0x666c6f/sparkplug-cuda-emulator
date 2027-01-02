fixture_tests(NAMES inline_ptx_stack_properties inline_ptx_stack_stops inline_ptx_stack_faults inline_ptx_stack_statements)
foreach(part properties stops faults statements) # stacksave, stackrestore and alloca of inline PTX against a GB10
  add_test(NAME inline_ptx_stack_${part} COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_stack/check.py" ${part}
    "${CMAKE_CXX_COMPILER}" "$<TARGET_FILE:cuda_emulator_sim>")
  set_tests_properties(inline_ptx_stack_${part} PROPERTIES TIMEOUT 600)
endforeach()
