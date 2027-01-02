fixture_tests(NAMES dsmem_ptx_ordered_fp dsmem_ptx_ordered_fp_wrong_rank dsmem_ptx_ordered_fp_wrong_order
  dsmem_ptx_ordered_fp_remote_pair dsmem_ptx_ordered_fp_v8_load dsmem_ptx_ordered_fp_v8_store
  dsmem_ptx_ordered_fp_installed NEEDS CUDA_EMULATOR_FIXTURES)
add_executable(dsmem_ptx_ordered_fp tests/dsmem_ptx_ordered_fp/check.cpp)
target_link_libraries(dsmem_ptx_ordered_fp PRIVATE cuda_emulator::cuda_emulator)
add_test(NAME dsmem_ptx_ordered_fp COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/dsmem_ptx_ordered_fp/check.py" "$<TARGET_FILE:dsmem_ptx_ordered_fp>")
add_test(NAME dsmem_ptx_ordered_fp_wrong_rank COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/dsmem_ptx_ordered_fp/check.py" --wrong-rank "$<TARGET_FILE:dsmem_ptx_ordered_fp>")
add_test(NAME dsmem_ptx_ordered_fp_wrong_order COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/dsmem_ptx_ordered_fp/check.py" --wrong-order "$<TARGET_FILE:dsmem_ptx_ordered_fp>")
add_test(NAME dsmem_ptx_ordered_fp_remote_pair COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/dsmem_ptx_ordered_fp/check.py" --refused --remote-pair "$<TARGET_FILE:dsmem_ptx_ordered_fp>")
add_test(NAME dsmem_ptx_ordered_fp_v8_load COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/dsmem_ptx_ordered_fp/check.py" --refused --v8-load "$<TARGET_FILE:dsmem_ptx_ordered_fp>")
add_test(NAME dsmem_ptx_ordered_fp_v8_store COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/dsmem_ptx_ordered_fp/check.py" --refused --v8-store "$<TARGET_FILE:dsmem_ptx_ordered_fp>")
add_test(NAME dsmem_ptx_ordered_fp_installed COMMAND python3 -IB
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/dsmem_ptx_ordered_fp/check.py" --installed "${CMAKE_CURRENT_BINARY_DIR}" "$<CONFIG>")
set_tests_properties(dsmem_ptx_ordered_fp dsmem_ptx_ordered_fp_wrong_rank dsmem_ptx_ordered_fp_wrong_order
  dsmem_ptx_ordered_fp_remote_pair dsmem_ptx_ordered_fp_v8_load dsmem_ptx_ordered_fp_v8_store
  dsmem_ptx_ordered_fp_installed PROPERTIES LABELS standalone_fixture TIMEOUT 300)
set_tests_properties(dsmem_ptx_ordered_fp_installed PROPERTIES RUN_SERIAL TRUE)
