fixture_tests(NAMES fp16_bf16_div_allpairs fp16_bf16_div_allpairs_installed NEEDS CUDA_EMULATOR_FIXTURES)
# __hdiv and __h2div of __half and __nv_bfloat16 against GB10: 210 rows of all 65,536 second words and two controls; the twin runs the control
# rows and the controls from the moved package. The 4,333-row subset and all 4,294,967,296 pairs are opt-in (README.md). TIMEOUT: 3x the time on 4 cores.
add_test(NAME fp16_bf16_div_allpairs COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp16_bf16_div_allpairs/check.py" ctest "${CMAKE_CXX_COMPILER}")
add_test(NAME fp16_bf16_div_allpairs_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp16_bf16_div_allpairs/check.py" installed
  "${CMAKE_CXX_COMPILER}" "${CMAKE_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(fp16_bf16_div_allpairs PROPERTIES TIMEOUT 70 PROCESSORS 4)
set_tests_properties(fp16_bf16_div_allpairs_installed PROPERTIES TIMEOUT 65 PROCESSORS 4)
