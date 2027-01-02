fixture_tests(NAMES inline_ptx_video_simd_accumulate)
add_test(NAME inline_ptx_video_simd_accumulate COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_video_simd_accumulate/check.py"
  "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
set_tests_properties(inline_ptx_video_simd_accumulate PROPERTIES TIMEOUT 300)
