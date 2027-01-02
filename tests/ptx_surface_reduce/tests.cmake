fixture_tests(NAMES inline_ptx_surface_reduce_replay inline_ptx_surface_reduce_oracle inline_ptx_surface_reduce_faults inline_ptx_surface_reduce_stops)
foreach(part replay oracle faults stops) # sured.b, against the bytes of a GB10
  add_test(NAME inline_ptx_surface_reduce_${part} COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_surface_reduce/check.py" ${part}
    "${CMAKE_CXX_COMPILER}" 1 "$<TARGET_FILE:cuda_emulator_sim>")
  set_tests_properties(inline_ptx_surface_reduce_${part} PROPERTIES TIMEOUT 420)
endforeach()
