# SPDX-License-Identifier: Apache-2.0
# Each GB10 replay is registered under a literal CTest name.
if(NOT BUILD_TESTING)
  message(FATAL_ERROR "The scan replay requires BUILD_TESTING")
endif()
set(cg_collectives_dir "${CMAKE_CURRENT_LIST_DIR}")

add_executable(cg_fp64_replay "${cg_collectives_dir}/fp64_values.cpp")
target_link_libraries(cg_fp64_replay PRIVATE cuda_emulator::cuda_emulator)
target_compile_options(cg_fp64_replay PRIVATE -Werror=return-local-addr)
add_test(NAME cg_fp64_replay COMMAND python3 -IB "${cg_collectives_dir}/check_fp64.py" "$<TARGET_FILE:cg_fp64_replay>"
         "${cg_collectives_dir}/fp64-gb10.bin")
set_tests_properties(cg_fp64_replay PROPERTIES TIMEOUT 120)

add_executable(cg_scan_replay "${cg_collectives_dir}/scans.cpp")
target_link_libraries(cg_scan_replay PRIVATE cuda_emulator::cuda_emulator)
target_compile_options(cg_scan_replay PRIVATE -Werror=return-local-addr)
add_test(NAME cg_scan_replay COMMAND python3 -IB "${cg_collectives_dir}/check_scans.py" "$<TARGET_FILE:cg_scan_replay>"
         "${cg_collectives_dir}/scan-gb10.bin")
set_tests_properties(cg_scan_replay PROPERTIES TIMEOUT 120)

add_executable(cg_reduce_probe11_replay "${cg_collectives_dir}/reduce_probe11.cpp")
target_link_libraries(cg_reduce_probe11_replay PRIVATE cuda_emulator::cuda_emulator)
target_compile_options(cg_reduce_probe11_replay PRIVATE -Werror=return-local-addr)
add_test(NAME cg_reduce_probe11_replay COMMAND python3 -IB "${cg_collectives_dir}/check_reduce_probe11.py"
         "$<TARGET_FILE:cg_reduce_probe11_replay>" "${cg_collectives_dir}/reduce_probe11-gb10.bin")
set_tests_properties(cg_reduce_probe11_replay PROPERTIES TIMEOUT 120)
