fixture_tests(NAMES inline_ptx_async_forms_global inline_ptx_async_forms_cluster inline_ptx_async_forms_faults inline_ptx_async_forms_defects)
foreach(part global cluster faults defects) # st.async and red.async to global memory, and with an mbarrier in the other spellings, against the digests of a GB10
  add_test(NAME inline_ptx_async_forms_${part} COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_async_forms/check.py" ${part}
    "${CMAKE_CXX_COMPILER}" 1 "$<TARGET_FILE:cuda_emulator_sim>")
  set_tests_properties(inline_ptx_async_forms_${part} PROPERTIES TIMEOUT 600)
endforeach()
