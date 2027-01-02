fixture_tests(NAMES inline_ptx_texture_forms_modes inline_ptx_texture_forms_forms inline_ptx_texture_forms_stops inline_ptx_texture_forms_faults inline_ptx_texture_forms_statements)
foreach(part modes forms stops faults statements) # offsets, whole coordinates and operand layouts of tex and tld4 against a GB10
  add_test(NAME inline_ptx_texture_forms_${part} COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_texture_forms/check.py" ${part}
    "${CMAKE_CXX_COMPILER}" "$<TARGET_FILE:cuda_emulator_sim>")
  set_tests_properties(inline_ptx_texture_forms_${part} PROPERTIES TIMEOUT 900)
endforeach()
