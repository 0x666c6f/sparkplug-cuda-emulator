fixture_tests(NAMES inline_ptx_video_simd_add inline_ptx_video_simd_add_installed)
add_test(NAME inline_ptx_video_simd_add COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_video_simd_add/check.py"
  "${test_compiler}" "$<TARGET_FILE:cuda_emulator_sim>" "$<IF:$<CONFIG:Debug>,0,3>")
set_tests_properties(inline_ptx_video_simd_add PROPERTIES TIMEOUT 300)
# The same GB10 words from a relocated installed package: its headers and archive only.
add_test(NAME inline_ptx_video_simd_add_installed COMMAND python3 -IB "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_video_simd_add/installed.py"
  "${CMAKE_CXX_COMPILER}" "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "$<CONFIG>" "$<IF:$<CONFIG:Debug>,0,3>")
set_tests_properties(inline_ptx_video_simd_add_installed PROPERTIES TIMEOUT 300)
