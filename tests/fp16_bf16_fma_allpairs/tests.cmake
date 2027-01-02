fixture_tests(NAMES fp16_bf16_fma_allpairs fp16_bf16_fma_allpairs_installed NEEDS CUDA_EMULATOR_FIXTURES)
# __hfma, _sat, _relu, __hfma2, _sat, _relu and __hcmadd of __half and __nv_bfloat16 against GB10: 48 sampled first operands per type, each
# with all 65,536 b and 16 fixed c, and five controls; the twin runs the control rows and the controls from the moved package. All 65,536 rows
# are opt-in (README.md). TIMEOUT: 3x the time on 4 cores.
add_test(NAME fp16_bf16_fma_allpairs COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp16_bf16_fma_allpairs/check.py" ctest "${CMAKE_CXX_COMPILER}")
add_test(NAME fp16_bf16_fma_allpairs_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp16_bf16_fma_allpairs/check.py" installed
  "${CMAKE_CXX_COMPILER}" "${CMAKE_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(fp16_bf16_fma_allpairs PROPERTIES TIMEOUT 60 PROCESSORS 4)
set_tests_properties(fp16_bf16_fma_allpairs_installed PROPERTIES TIMEOUT 40 PROCESSORS 4)
