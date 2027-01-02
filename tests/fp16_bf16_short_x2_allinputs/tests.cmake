fixture_tests(NAMES fp16_bf16_short_x2_allinputs fp16_bf16_short_x2_allinputs_installed NEEDS CUDA_EMULATOR_FIXTURES)
# Every 16-bit input of __short2half_*, __ushort2half_* and the bf16 forms (held to tests/ptx_int16_to_short/gb10.json) and of 20 one-operand
# x2 functions per type (gb10.txt), with three controls; the twin runs the same from the moved package. TIMEOUT: 3x the time on 4 cores.
add_test(NAME fp16_bf16_short_x2_allinputs COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp16_bf16_short_x2_allinputs/check.py" ctest "${CMAKE_CXX_COMPILER}")
add_test(NAME fp16_bf16_short_x2_allinputs_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp16_bf16_short_x2_allinputs/check.py" installed
  "${CMAKE_CXX_COMPILER}" "${CMAKE_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(fp16_bf16_short_x2_allinputs PROPERTIES TIMEOUT 95 PROCESSORS 4)
set_tests_properties(fp16_bf16_short_x2_allinputs_installed PROPERTIES TIMEOUT 80 PROCESSORS 4)
